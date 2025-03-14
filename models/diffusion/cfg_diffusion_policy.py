"""Implements ctrl diffusion policy"""

import random
import torch
from typing import Dict
from models.diffusion.diffusion_policy import DiffusionPolicy
import torch.nn.functional as F
from einops import rearrange, reduce
from utils.misc import CAMERA_NAMES


class CfgDiffusionPolicy(DiffusionPolicy):
    """Implements Cfg on obs modalities for diffusion"""

    def __init__(
        self,
        model,
        noise_scheduler,
        obs_dim,
        action_dim,
        n_action_steps,
        n_obs_steps,
        action_keys,
        rob_obs_keys,
        env_obs_keys,
        num_inference_steps=None,
        mm=False,
        mm_bb=None,
        visual=True,
        p_uncond=0.2,  # from the paper- 0.1 or 0.2
        cfg_w=0.1,  # from the paper- 0.1 or 0.3
        **kwargs,
    ):
        super().__init__(
            model,
            noise_scheduler,
            obs_dim,
            action_dim,
            n_action_steps,
            n_obs_steps,
            action_keys,
            rob_obs_keys,
            env_obs_keys,
            num_inference_steps,
            mm,
            mm_bb,
            visual,
            **kwargs,
        )
        # params for cfg
        self.p_uncond = p_uncond
        self.cfg_w = cfg_w

    def get_model_pred(self, trajectory, t, g_cond, mm_cond=None):
        """Return model's prediction"""
        return self.model(trajectory, t, cond=g_cond)

    # ========= inference  ============
    def conditional_sample(
        self, condition_data, g_cond=None, mm_cond=None, generator=None, **kwargs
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
            c_model_output = self.get_model_pred(
                trajectory, t, g_cond=g_cond, mm_cond=None
            )

            unc_model_output = self.get_model_pred(
                trajectory, t, g_cond=mm_cond, mm_cond=None
            )

            # cfg inf
            model_output = (
                self.cfg_w + 1
            ) * c_model_output - self.cfg_w * unc_model_output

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

        device = self.device
        dtype = self.dtype
        B, O_H, O_RobDim = nobs_dict[self.rob_obs_key].shape
        cond_shape = (B, self.obs_dim * O_H)
        agg_cond1 = torch.zeros(size=cond_shape, device=device, dtype=dtype)
        rob_obs = nobs_dict[self.rob_obs_key].reshape(B, -1)  # B, O_H*O_RobDim
        agg_cond1[:, : O_RobDim * O_H] = rob_obs

        agg_cond2 = torch.clone(agg_cond1)
        # turn off the conditioning with some probability
        if self.visual:
            # img cond
            img_cond = []
            for cam in CAMERA_NAMES:
                cam_img = nobs_dict["cam_obs_" + cam]
                B, O_H, C, H, W = cam_img.shape
                cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
                features = self.backbones[cam](cam_img)
                img_cond.append(features)  # B*O_H, Hid_dim
            img_cond = torch.concatenate(img_cond, axis=-1).reshape(
                B, -1
            )  # B, O_H*Hid_dim*NUM_CAM
            agg_cond2[:, O_RobDim * O_H :] = img_cond
        else:
            env_obs = nobs_dict[self.env_obs_key].reshape(B, -1)  # B, O_H*O_EnvDim
            agg_cond2[:, O_RobDim * O_H :] = env_obs
        # build input
        Da = self.action_dim
        Ta = self.n_action_steps
        self.roll_cfg = kwargs.get("roll_cfg", None)
        shape = (B, Ta, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)

        # run sampling
        nsample = self.conditional_sample(
            cond_data,
            g_cond=agg_cond2,
            mm_cond=agg_cond1,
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

        device = self.device
        dtype = self.dtype
        B, O_H, O_RobDim = nbatch[self.rob_obs_key].shape
        shape = (B, self.obs_dim * O_H)
        agg_cond = torch.zeros(size=shape, device=device, dtype=dtype)
        rob_obs = nbatch[self.rob_obs_key].reshape(B, -1)  # B, O_H*O_RobDim
        agg_cond[:, : O_RobDim * O_H] = rob_obs

        # turn off the conditioning with some probability
        if random.random() > self.p_uncond:
            if self.visual:
                # img cond
                img_cond = []
                for cam in CAMERA_NAMES:
                    cam_img = nbatch["cam_obs_" + cam]
                    cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
                    features = self.backbones[cam](cam_img)
                    img_cond.append(features)  # B*O_H, Hid_dim
                img_cond = torch.concatenate(img_cond, axis=-1).reshape(
                    B, -1
                )  # B, O_H*Hid_dim*NUM_CAM
                agg_cond[:, O_RobDim * O_H :] = img_cond
            else:
                env_obs = nbatch[self.env_obs_key].reshape(B, -1)  # B, O_H*O_EnvDim
                agg_cond[:, O_RobDim * O_H :] = env_obs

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
            noisy_trajectory, timesteps, g_cond=agg_cond, mm_cond=None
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

    def compute_cond_loss(self, batch, mm_policy):
        self.compute_loss(batch)
