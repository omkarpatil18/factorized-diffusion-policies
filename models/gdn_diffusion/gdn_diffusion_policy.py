"""Implements guided diffusion policy"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from models.tools.normalizer import LinearNormalizer
from models.tools.module_attr_mixin import ModuleAttrMixin
from models.img_encoder.resnet_backbone import build_resnet_backbone
from models.tools.module_attr_mixin import ModuleAttrMixin
from utils.misc import RLBENCH_CAMERA_NAMES


class GdnDiffusionPolicy(ModuleAttrMixin):
    """Internal composition of motion and guidance models"""

    def __init__(
        self,
        model: nn.Module,
        m_model: nn.Module,
        noise_scheduler: DDPMScheduler,
        obs_dim,
        action_dim,
        n_action_steps,
        n_obs_steps,
        action_keys,
        rob_obs_keys,
        env_obs_keys,
        num_inference_steps=None,
        visual=True,
        camera_names=RLBENCH_CAMERA_NAMES,
        **kwargs,
    ):
        super().__init__()
        # motion and gdn models
        self.model = model
        self.g_model = self.model
        self.m_model = m_model
        for param in self.m_model.parameters():
            param.requires_grad = False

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
        self.visual = visual
        self.camera_names = camera_names
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    def get_model_pred(self, trajectory, t, c_rob, c_env=None, im=None, mm_cond=None):
        """Return model's prediction"""

        gdn = self.g_model(
            c_rob=c_rob, t=t, a=trajectory.flatten(start_dim=1), c_env=c_env, im=im
        )
        return self.m_model(
            trajectory,
            t,
            cond=mm_cond,
            ctrl=gdn,
        )

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data,
        c_rob,
        c_env=None,
        im=None,
        mm_cond=None,
        generator=None,
        **kwargs,
    ):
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
                trajectory=trajectory,
                t=t,
                c_rob=c_rob,
                c_env=c_env,
                im=im,
                mm_cond=mm_cond,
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
        nobs_dict = self.normalizer.normalize(obs_dict)

        # x
        rob_obs = nobs_dict[self.rob_obs_key]  # B, O_H, O_RobDim
        env_obs, im = None, None
        if self.visual:
            im = {}
            for cam in self.camera_names:
                im["cam_obs_" + cam] = nobs_dict["cam_obs_" + cam]
        else:
            env_obs = nobs_dict[self.env_obs_key]  # B, O_H, O_EnvDim
        mm_cond = rob_obs.flatten(start_dim=1)

        # build input
        B, _, _ = nobs_dict[self.rob_obs_key].shape
        Da = self.action_dim
        Ta = self.n_action_steps
        self.roll_cfg = kwargs.get("roll_cfg", None)
        device = self.device
        dtype = self.dtype
        shape = (B, Ta, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)

        # run sampling
        nsample = self.conditional_sample(
            condition_data=cond_data,
            c_rob=rob_obs,
            c_env=env_obs,
            im=im,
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

        # x
        rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
        env_obs, im = None, None
        if self.visual:
            im = {}
            for cam in self.camera_names:
                im["cam_obs_" + cam] = nbatch["cam_obs_" + cam]
        else:
            env_obs = nbatch[self.env_obs_key]  # B, O_H, O_EnvDim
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
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        # Predict the noise residual
        pred = self.get_model_pred(
            trajectory=noisy_trajectory,
            t=timesteps,
            c_rob=rob_obs,
            c_env=env_obs,
            im=im,
            mm_cond=mm_cond,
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
