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
from models.diffusion.diffusion_policy import DiffusionPolicy
from utils.misc import RLBENCH_CAMERA_NAMES, RLBENCH_PCD_NAMES

class PcdDiffusionPolicy(DiffusionPolicy):

    def __init__(self, model, noise_scheduler, obs_dim, action_dim, n_action_steps, n_obs_steps, action_keys, rob_obs_keys, env_obs_keys, pcd_only, rgb_pcd_only=True, num_inference_steps=None, mm=False, visual=True, camera_names=..., pcd_names=RLBENCH_PCD_NAMES, **kwargs):
        self.pcd_names = pcd_names
        self.pcd_only = pcd_only
        self.rgb_pcd_only = rgb_pcd_only
        super().__init__(model, noise_scheduler, obs_dim, action_dim, n_action_steps, n_obs_steps, action_keys, rob_obs_keys, env_obs_keys, num_inference_steps, mm, visual, camera_names, **kwargs)

    def set_backbones(self):
        """creates the conditioning backbone"""
        for pcd_name in self.pcd_names:
            self.backbones[pcd_name] = DP3Encoder(pcd_only=self.pcd_only)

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
        if not self.mm:
            # low dim cond
            rob_obs = nobs_dict[self.rob_obs_key]  # B, O_H, O_RobDim
            env_obs = torch.tensor([], device=rob_obs.device)
            if self.env_obs_key in nobs_dict:
                env_obs = nobs_dict[self.env_obs_key]  # B, O_H, O_EnvDim
            low_dim_cond = torch.concatenate(
                [rob_obs, env_obs], axis=-1
            )  # B, O_H, O_Dim

            if self.visual:
                pcd_cond = []
                for pcd_name in self.pcd_names:
                    pcd = nobs_dict["pcd_obs_" + pcd_name]
                    B, O_H, N, C = pcd.shape
                    if not self.pcd_only:
                        rgb = nobs_dict["rgb_obs_" + pcd_name.replace("point_cloud", "rgb")]
                        pcd = torch.concatenate((pcd, rgb), dim=-1) # cat along channel dim
                    pcd = pcd.flatten(end_dim=1)  # merge B and O_H
                    features = self.backbones[pcd_name](pcd)
                    pcd_cond.append(features)  # B*O_H, Hid_dim
                pcd_cond = torch.concatenate(
                    pcd_cond, axis=-1
                )  # B*O_H, Hid_dim*NUM_CAM
                pcd_cond = pcd_cond.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
                agg_cond = torch.concatenate([low_dim_cond, pcd_cond], axis=-1)
            else:
                agg_cond = low_dim_cond
            agg_cond = agg_cond.flatten(start_dim=1)
        else:
            rob_obs = nobs_dict[self.rob_obs_key]  # B, O_H, O_RobDim
            agg_cond = rob_obs.flatten(start_dim=1)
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


    def compute_loss(self, batch, mm_policy):
        # normalize input
        nbatch = self.normalizer.normalize(batch)
        trajectory = nbatch[self.action_key]

        agg_cond = None
        if not self.mm:
            # low dim cond
            rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
            env_obs = torch.tensor([], device=rob_obs.device)
            if self.env_obs_key in nbatch:
                env_obs = nbatch[self.env_obs_key]  # B, O_H, O_EnvDim
            low_dim_cond = torch.concatenate(
                [rob_obs, env_obs], axis=-1
            )  # B, O_H, O_Dim

            if self.visual:
                pcd_cond = []
                for pcd_name in self.pcd_names:
                    pcd = nbatch["pcd_obs_" + pcd_name]
                    B, O_H, N, C = pcd.shape
                    if not self.pcd_only:
                        rgb = nbatch["rgb_obs_" + pcd_name.replace("point_cloud", "rgb")]
                        pcd = torch.concatenate((pcd, rgb), dim=-1) # cat along channel dim
                    pcd = pcd.flatten(end_dim=1)  # merge B and O_H
                    features = self.backbones[pcd_name](pcd)
                    pcd_cond.append(features)  # B*O_H, Hid_dim
                pcd_cond = torch.concatenate(
                    pcd_cond, axis=-1
                )  # B*O_H, Hid_dim*NUM_CAM
                pcd_cond = pcd_cond.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
                agg_cond = torch.concatenate([low_dim_cond, pcd_cond], axis=-1)
            else:
                agg_cond = low_dim_cond
            agg_cond = agg_cond.flatten(start_dim=1)
        else:
            rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
            agg_cond = rob_obs.flatten(start_dim=1)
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
