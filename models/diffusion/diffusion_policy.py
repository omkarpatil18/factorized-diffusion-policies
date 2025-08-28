from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from models.tools.normalizer import LinearNormalizer
from models.tools.module_attr_mixin import ModuleAttrMixin
from models.img_encoder.resnet import get_resnet, replace_bn_with_gn
from utils.misc import RLBENCH_CAMERA_NAMES


class DiffusionPolicy(ModuleAttrMixin):

    def __init__(
        self,
        model: nn.Module,
        noise_scheduler: DDPMScheduler,
        obs_dim,
        action_dim,
        n_action_steps,
        n_obs_steps,
        action_keys,
        rob_obs_keys,
        env_obs_keys,
        num_inference_steps=None,
        mm=False,
        vm=False,  # vision only
        visual=True,
        camera_names=RLBENCH_CAMERA_NAMES,
        **kwargs,
    ):
        super().__init__()
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.action_key = "action_" + "_".join(
            action_keys
        )  # inputs can be merged in the dataset
        self.env_obs_key = "env_obs_" + "_".join(env_obs_keys)
        self.rob_obs_key = "rob_obs_" + "_".join(rob_obs_keys)
        self.mm = mm  # motion model
        self.vm = vm  # vision model
        assert not (self.mm and self.vm), "mm and vm cannot be both True"
        self.visual = visual
        self.camera_names = camera_names
        print(f"=== camera names for dp-dit model: {camera_names}")
        self.kwargs = kwargs

        # resnet backbone
        self.backbones = {}
        # if not self.mm and self.visual:
        self.set_backbones()
        self.backbones = nn.ModuleDict(self.backbones)

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    def set_backbones(self):
        """creates the conditioning backbone"""
        for cam in self.camera_names:
            # IMPORTANT!
            # replace all BatchNorm with GroupNorm to work with EMA
            # performance will tank if you forget to do this!
            self.backbones[cam] = replace_bn_with_gn(get_resnet("resnet18"))

    def get_model_pred(self, trajectory, t, g_cond, mm_cond=None):
        """Return model's prediction"""
        return self.model(trajectory, t, cond=g_cond)

    # ========= inference  ============
    def conditional_sample(
        self, condition_data, g_cond=None, mm_cond=None, generator=None, **kwargs
    ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator,
        )

        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. predict model output
            model_output = self.get_model_pred(
                trajectory, t, g_cond=g_cond, mm_cond=mm_cond
            )

            # 2. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, generator=generator  # , **kwargs
            ).prev_sample

        return trajectory

    def predict_action(
        self, obs_dict: Dict[str, torch.Tensor], **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include obs key
        result: must include action key
        """
        # normalize
        nobs_dict = self.normalizer.normalize(obs_dict)

        # set cond
        agg_cond = None
        mm_cond = None
        if self.mm:  # motion model
            rob_obs = nobs_dict[self.rob_obs_key]  # B, O_H, O_RobDim
            mm_cond = rob_obs.flatten(start_dim=1)
            agg_cond = mm_cond

        else:  # get env conditioning
            if self.visual:
                env_obs = []
                for cam in self.camera_names:
                    cam_img = nobs_dict["cam_obs_" + cam]
                    B, O_H, C, H, W = cam_img.shape
                    cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
                    features = self.backbones[cam](cam_img)
                    env_obs.append(features)  # B*O_H, Hid_dim
                env_obs = torch.concatenate(env_obs, axis=-1)  # B*O_H, Hid_dim*NUM_CAM
                env_obs = env_obs.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
            else:
                env_obs = torch.tensor([], device=self.device)
                if self.env_obs_key in nobs_dict:
                    env_obs = nobs_dict[self.env_obs_key]  # B, O_H, O_EnvDim

            if self.vm:  # vision-only model
                agg_cond = env_obs

            else:  # jointly conditioned model
                rob_obs = nobs_dict[self.rob_obs_key]  # B, O_H, O_RobDim
                agg_cond = torch.concatenate(
                    [rob_obs, env_obs], axis=-1
                )  # B, O_H, O_Dim
        agg_cond = agg_cond.flatten(start_dim=1)

        # build input
        first_key = next(iter(nobs_dict))
        B = nobs_dict[first_key].shape[0]
        Da = self.action_dim
        Ta = self.n_action_steps
        self.roll_cfg = kwargs.get("roll_cfg", None)
        device = self.device
        dtype = self.dtype
        shape = (B, Ta, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)

        # run sampling
        nsample = self.conditional_sample(
            cond_data,
            g_cond=agg_cond,
            mm_cond=mm_cond,
            roll_cfg=self.roll_cfg,
            **self.kwargs,
        )

        # unnormalize prediction
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer[self.action_key].unnormalize(naction_pred)

        result = {self.action_key: action_pred, "action_pred": action_pred}
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch, mm_policy):
        # normalize input
        nbatch = self.normalizer.normalize(batch)
        trajectory = nbatch[self.action_key]

        agg_cond = None
        mm_cond = None
        if self.mm:  # motion model
            rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
            mm_cond = rob_obs.flatten(start_dim=1)
            agg_cond = mm_cond

        else:  # get env conditioning
            if self.visual:
                env_obs = []
                for cam in self.camera_names:
                    cam_img = nbatch["cam_obs_" + cam]
                    B, O_H, C, H, W = cam_img.shape
                    cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
                    features = self.backbones[cam](cam_img)
                    env_obs.append(features)  # B*O_H, Hid_dim
                env_obs = torch.concatenate(env_obs, axis=-1)  # B*O_H, Hid_dim*NUM_CAM
                env_obs = env_obs.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
            else:
                env_obs = torch.tensor([], device=self.device)
                if self.env_obs_key in nbatch:
                    env_obs = nbatch[self.env_obs_key]  # B, O_H, O_EnvDim

            if self.vm:  # vision-only model
                agg_cond = env_obs

            else:  # jointly conditioned model
                rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
                agg_cond = torch.concatenate(
                    [rob_obs, env_obs], axis=-1
                )  # B, O_H, O_Dim
        agg_cond = agg_cond.flatten(start_dim=1)
        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=trajectory.device,
        ).long()
        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        # Predict the noise residual
        pred = self.get_model_pred(
            noisy_trajectory, timesteps, g_cond=agg_cond, mm_cond=mm_cond
        )

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction="none")
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss

    # loss function for training output residual
    def compute_cond_loss(self, batch, mm_policy):
        """Loss function for learning guidance policy"""
        # normalize input
        nbatch = self.normalizer.normalize(batch)
        trajectory = nbatch[self.action_key]

        # cond for guidance model
        rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
        env_obs = torch.tensor([], device=rob_obs.device)
        if self.env_obs_key in nbatch:
            env_obs = nbatch[self.env_obs_key]  # B, O_H, O_EnvDim
        low_dim_cond = torch.concatenate([rob_obs, env_obs], axis=-1)  # B, O_H, O_Dim
        # low_dim_cond = torch.concatenate([env_obs], axis=-1)  # B, O_H, O_Dim

        if self.visual:
            # img cond
            img_cond = []
            for cam in self.camera_names:
                cam_img = nbatch["cam_obs_" + cam]
                B, O_H, C, H, W = cam_img.shape
                cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
                features = self.backbones[cam](cam_img)
                img_cond.append(features)  # B*O_H, Hid_dim
            img_cond = torch.concatenate(img_cond, axis=-1)  # B*O_H, Hid_dim*NUM_CAM
            img_cond = img_cond.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
            agg_cond = torch.concatenate([low_dim_cond, img_cond], axis=-1)
        else:
            agg_cond = low_dim_cond
        agg_cond = agg_cond.flatten(start_dim=1)

        # cond for motion model
        mm_cond = rob_obs.flatten(start_dim=1)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=trajectory.device,
        ).long()

        # Add noise to the clean images according to the noise magnitude at each timestep
        # (this is the forward diffusion process)
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        # Predict the noise residual
        if mm_policy is not None:  # motion model
            with torch.no_grad():
                mm_pred = mm_policy.model(
                    noisy_trajectory[..., : mm_policy.action_dim],
                    timesteps,
                    cond=mm_cond,
                )
                _, mm_a_h, _ = mm_pred.shape
                # pred[..., -1] = 0  # let cond policy control the gipper

        # agg_cond += (0.0001**0.5) * torch.randn(
        #     (agg_cond.shape), dtype=agg_cond.dtype
        # ).to(agg_cond.device)
        g_pred = self.get_model_pred(noisy_trajectory, timesteps, g_cond=agg_cond)
        # g_inp = torch.concatenate(
        #     (noisy_trajectory, mm_pred), dim=1
        # )  # cat along the time axis
        # g_pred = self.model(g_inp, timesteps, cond=agg_cond)[:, :-mm_a_h, :]
        g_pred[..., :mm_a_h] += mm_pred

        # calculate loss
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(g_pred, target, reduction="none")
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss


"""
Kitchen Experiments:
------------
With complete mm:
~vk1: w=0.1 var=1e-6
~vk2: w=0.1
~vk3: W=0.1 mm score inp to cond model
~vk4: var=1e-4
vk5: noisy mm score inp to cond model
vk6: no var, no inp

With partial mm:
vkp1: w=0.1 var=1e-6
vkp2: w=0.1
vkp3: mm score inp to cond model
vkp4: var=1e-4
"""
