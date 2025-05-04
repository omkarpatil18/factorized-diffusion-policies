"""
implements double guided diffusion policy
this impl only supports a motion model as the base model currently
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from models.tools.normalizer import LinearNormalizer
from models.tools.module_attr_mixin import ModuleAttrMixin
from models.img_encoder.resnet import get_resnet, replace_bn_with_gn
from models.pcd_encoder.pointnet_extractor import DP3Encoder
from utils.misc import RLBENCH_CAMERA_NAMES, RLBENCH_PCD_NAMES

class DblGdnDiffusionPolicy(ModuleAttrMixin):
    """Internal composition of pcd, vision and motion models"""

    def __init__(
        self,
        model: nn.Module,
        gdn1_model: nn.Module,
        m_model: nn.Module,
        noise_scheduler: DDPMScheduler,
        obs_dim,
        action_dim,
        n_action_steps,
        n_obs_steps,
        action_keys,
        rob_obs_keys,
        env_obs_keys,
        pcd_only,
        rgb_pcd_only=False,
        num_inference_steps=None,
        visual=True,
        camera_names=RLBENCH_CAMERA_NAMES,
        pcd_names=RLBENCH_PCD_NAMES,
        **kwargs,
    ):
        super().__init__()
        # motion and gdn models
        self.model = model
        self.g_model = self.model

        self.gdn1_model = gdn1_model # 1st gdn model
        self.m_model = m_model # motion model

        # freeze the base and gdn1 models
        for param in self.m_model.parameters():
            param.requires_grad = False
        for param in self.gdn1_model.parameters():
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
        self.pcd_names = pcd_names
        # current pol
        self.pcd_only = pcd_only
        self.rgb_pcd_only = rgb_pcd_only
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        print(f"=D Training on cameras: {self.camera_names}")

    def get_model_pred(
        self, trajectory, t, c_rob, im=None, rgb=None, pcd=None
    ):
        """Return model's prediction"""
        gdn2 = self.g_model(
            c_rob=c_rob, t=t, a=trajectory.flatten(start_dim=1), im=im, rgb=rgb, pcd=pcd
        )
        gdn1 = self.gdn1_model(
            c_rob=c_rob, t=t, a=trajectory.flatten(start_dim=1), im=im, rgb=rgb, pcd=pcd
        )
        gdn = [g1+g2 for g1,g2 in zip(gdn1, gdn2)]

        # assume its a motion model
        return self.m_model(
            trajectory,
            t,
            cond=c_rob.flatten(start_dim=1),
            ctrl=gdn,
        )

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data,
        c_rob,
        im=None,
        rgb=None,
        pcd=None,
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
                im=im,
                rgb=rgb,
                pcd=pcd,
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

        # setup the cond modalities
        rob_obs = nobs_dict[self.rob_obs_key]  # B, O_H, O_RobDim
        im = {}
        if not self.rgb_pcd_only:
            for cam in self.camera_names:
                im["cam_obs_" + cam] = nobs_dict["cam_obs_" + cam]

        rgb = {}
        for cam in self.camera_names:
            if cam.replace("rgb", "point_cloud") in self.pcd_names:
                rgb["rgb_obs_" + cam] = nobs_dict["rgb_obs_" + cam]

        pcd = {}
        for pcd_name in self.pcd_names:
            pcd["pcd_obs_" + pcd_name] = nobs_dict["pcd_obs_" + pcd_name]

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
            im=im,  # whole img rgb
            rgb=rgb,  # rgb for pts sampled using fps
            pcd=pcd,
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

        # setup the cond modalities
        rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
        im = {}
        if not self.rgb_pcd_only:
            for cam in self.camera_names:
                im["cam_obs_" + cam] = nbatch["cam_obs_" + cam]

        rgb = {}
        for cam in self.camera_names:
            if cam.replace("rgb", "point_cloud") in self.pcd_names:
                rgb["rgb_obs_" + cam] = nbatch["rgb_obs_" + cam]

        pcd = {}
        for pcd_name in self.pcd_names:
            pcd["pcd_obs_" + pcd_name] = nbatch["pcd_obs_" + pcd_name]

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
            im=im,  # whole img rgb
            rgb=rgb,  # rgb for pts sampled using fps
            pcd=pcd,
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