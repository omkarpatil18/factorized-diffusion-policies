import os
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from model.tools.normalizer import LinearNormalizer
from model.tools.mask_generator import LowdimMaskGenerator
from model.diffusion_policy import DiffusionPolicy
from train_diffusion import TrainDiffusion
from utils.train_utils import obs_key, action_key
from utils.misc import HOME, DATA_DIR, get_model_ckpt

CKPT_DIR = os.path.join(HOME, "src/compositional_dance/training/results")


class ResidualDiffusionPolicy(DiffusionPolicy):
    def __init__(
        self,
        res_policy=None,
        traj=None,
        device="cuda:0",  # needed as the model device is set after calling init
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Learn the score residual
        self.res_policy = res_policy
        self.score_policies = []
        for bpt in traj.base_trajs:
            if bpt != res_policy:
                _, ckpt_path = get_model_ckpt(CKPT_DIR, bpt, ["latest"])
                print(f"Loading {bpt} policy from {ckpt_path}")
                trd_obj = TrainDiffusion.create_from_checkpoint(ckpt_path)
                if trd_obj.ema_model is not None:
                    sp = trd_obj.ema_model
                else:
                    sp = trd_obj.model
                sp.to(
                    device
                )  # Assumes that the rollout is on the same device as training
                self.score_policies.append(sp)
        num_score_policies = len(self.score_policies) + 1
        self.score_weights = nn.Parameter(
            torch.FloatTensor(
                [1 / num_score_policies for _ in range(num_score_policies)]
            ),
            requires_grad=True,
        )

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data,
        condition_mask,
        cond=None,
        generator=None,
        **kwargs,
        # keyword arguments to scheduler.step
    ):
        scheduler = self.noise_scheduler
        roll_cfg = kwargs.get("roll_cfg", None)
        if roll_cfg is None:
            is_training = True
        else:
            is_training = roll_cfg.is_training

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator,
        )

        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. predict model output
            if is_training:
                preds = [self.model(trajectory, t, cond=cond)]
                with torch.no_grad():
                    for sp in self.score_policies:
                        preds.append(sp.model(trajectory, t, cond=cond))
                model_output = torch.sum(
                    torch.stack(
                        [
                            p * w
                            for p, w in zip(
                                preds, torch.softmax(self.score_weights.data, dim=0)
                            )
                        ]
                    ),
                    dim=0,
                )
            else:
                model_output = self.model(trajectory, t, cond=cond)

            # 3. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, generator=generator  # , **kwargs
            ).prev_sample

        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]

        return trajectory

    def compute_loss(self, batch):
        # normalize input
        assert "valid_mask" not in batch
        nbatch = self.normalizer.normalize(batch)
        obs = nbatch[obs_key]
        action = nbatch[action_key]

        # handle different ways of passing observation
        cond = None
        if self.obs_as_cond:
            cond = obs.reshape(obs.shape[0], -1)
            trajectory = action
        else:
            trajectory = torch.cat([action, obs], dim=-1)

        # mask for loss
        condition_mask = self.mask_generator(trajectory.shape)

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

        # compute loss mask
        loss_mask = ~condition_mask

        # apply conditioning
        noisy_trajectory[condition_mask] = trajectory[condition_mask]

        # Predict the noise residual
        preds = [self.model(noisy_trajectory, timesteps, cond=cond)]
        with torch.no_grad():
            for sp in self.score_policies:
                preds.append(sp.model(noisy_trajectory, timesteps, cond=cond))
        pred = torch.sum(
            torch.stack(
                [
                    p * w
                    for p, w in zip(
                        preds, torch.softmax(self.score_weights.data, dim=0)
                    )
                ]
            ),
            dim=0,
        )

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction="none")
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss
