import hydra
import torch
import numpy as np
from typing import Dict
from omegaconf import OmegaConf
from utils.misc import CAMERA_NAMES


def predict_action(
    roll_cfg: OmegaConf,
    obs_dict: Dict[str, torch.Tensor],
    base_policies=None,
    comp_weights=None,
) -> Dict[str, torch.Tensor]:
    """
    obs_dict: must include obs keys
    result: must include action key
    base_policies: Policies to compose for prediction
    """
    fs_policy = base_policies[0]
    mm_policy = base_policies[1]
    noise_scheduler = hydra.utils.instantiate(roll_cfg.policy.noise_scheduler)
    env_obs_key = fs_policy.env_obs_key
    rob_obs_key = fs_policy.rob_obs_key
    action_key = fs_policy.action_key
    normalizer = fs_policy.normalizer
    nobs_dict = normalizer.normalize(obs_dict)

    # low dim cond
    rob_obs = nobs_dict[rob_obs_key]  # B, O_H, O_RobDim
    env_obs = torch.tensor([], device=rob_obs.device)
    if env_obs_key in nobs_dict:
        env_obs = nobs_dict[env_obs_key]  # B, O_H, O_EnvDim
    low_dim_cond = torch.concatenate([rob_obs, env_obs], axis=-1)  # B, O_H, O_Dim

    if roll_cfg.visual:
        # img cond
        img_cond = []
        for cam in CAMERA_NAMES:
            cam_img = nobs_dict["cam_obs_" + cam]
            B, O_H, C, H, W = cam_img.shape
            cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
            features = fs_policy.backbones[cam](cam_img)
            img_cond.append(features)  # B*O_H, Hid_dim
        img_cond = torch.concatenate(img_cond, axis=-1)  # B*O_H, Hid_dim*NUM_CAM
        img_cond = img_cond.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
        cond_fs = torch.concatenate([low_dim_cond, img_cond], axis=-1)
    else:
        cond_fs = low_dim_cond
    cond_fs = cond_fs.flatten(start_dim=1)
    cond_mm = None

    # build input
    B, _ = cond_fs.shape
    Da = roll_cfg.action_dim
    Ta = roll_cfg.n_action_steps
    shape = (B, Ta, Da)
    device = fs_policy.device
    dtype = fs_policy.dtype
    cond_data = torch.zeros(size=shape, device=device, dtype=dtype)

    # run sampling
    nsample = conditional_sample(
        roll_cfg,
        cond_data,
        conds=[cond_fs, cond_mm],
        base_policies=base_policies,
        scheduler=noise_scheduler,
        comp_weights=comp_weights,
    )

    # unnormalize prediction
    naction_pred = nsample[..., :Da]
    action_pred = normalizer[action_key].unnormalize(naction_pred)
    result = {action_key: action_pred, "action_pred": action_pred}
    return result


def composed_eps(base_policies, trajectory, t, conds=None, weights=None, **kwargs):
    """Adds eps predicted by each model"""
    # 2. predict model outputs
    if weights is None:
        weights = [1, 1]

    fs_policy = base_policies[0]
    mm_policy = base_policies[1]
    fs_cond = conds[0]
    mm_cond = conds[1]

    # Predict the noise residual
    mm_pred = mm_policy.model(trajectory[..., : mm_policy.action_dim], t, cond=mm_cond)

    fs_inp = torch.concatenate((trajectory, mm_pred), dim=1)  # cat along the time axis
    fs_pred = fs_policy.model(fs_inp, t, cond=fs_cond)[:, : mm_policy.n_action_steps, :]
    # fs_pred = fs_policy.model(trajectory, t, cond=fs_cond)[
    #     :, : mm_policy.n_action_steps, :
    # ]
    fs_pred[..., : mm_policy.action_dim] = (
        weights[0] * fs_pred[..., : mm_policy.action_dim] + weights[1] * mm_pred
    )
    return fs_pred


def grad_func(trajectory, scheduler, **kwargs):
    """Gets the composed gradient of the noisy data distribution"""
    t = kwargs["t"]
    comp_eps = composed_eps(trajectory=trajectory, **kwargs)
    scale = np.sqrt(1 / (1 - scheduler.alphas_cumprod))[t]
    return -1 * comp_eps * scale


def conditional_sample(
    roll_cfg: OmegaConf,
    condition_data,
    conds=None,  # cond_fs, cond_mm
    generator=None,
    base_policies=None,  # fs_policy, mm_policy
    scheduler=None,
    comp_weights=None,
    # keyword arguments to scheduler.step
    **kwargs,
):
    assert base_policies is not None
    assert scheduler is not None

    trajectory = torch.randn(
        size=condition_data.shape,
        dtype=condition_data.dtype,
        device=condition_data.device,
        generator=generator,
    )

    # set step values
    num_inference_steps = roll_cfg.num_inference_steps
    # num_inference_steps = scheduler.config.num_train_timesteps
    scheduler.set_timesteps(num_inference_steps)
    if roll_cfg.ula:
        ula_sampler = AnnealedULASampler(
            num_steps=scheduler.timesteps,
            num_samples_per_step=1,
            # step_sizes=torch.tensor([0.0002] * scheduler.config.num_train_timesteps),
            step_sizes=scheduler.betas * 0.005,
            gradient_function=grad_func,
        )

    for t in scheduler.timesteps:
        # Reverse diffusion sampling
        comp_eps = composed_eps(
            base_policies=base_policies,
            trajectory=trajectory,
            t=t,
            conds=conds,
            weights=comp_weights,
        )
        trajectory = scheduler.step(
            comp_eps, t, trajectory, generator=generator, **kwargs
        ).prev_sample

        if roll_cfg.ula:
            # ULA sampling
            trajectory = ula_sampler.sample_step(
                trajectory,
                t,
                scheduler,
                base_policies=base_policies,
                conds=conds,
            )
    return trajectory


def grad_func(trajectory, scheduler, **kwargs):
    """Gets the composed gradient of the noisy data distribution"""
    t = kwargs["t"]
    comp_eps = composed_eps(trajectory=trajectory, **kwargs)
    scale = np.sqrt(1 / (1 - scheduler.alphas_cumprod))[t]
    return -1 * comp_eps * scale


class AnnealedULASampler:
    """Implements AIS with ULA"""

    def __init__(
        self,
        num_steps,
        num_samples_per_step,
        step_sizes,
        gradient_function,
    ):
        # assert (
        #     len(step_sizes) == num_steps
        # ), "Must have as many stepsizes as intermediate distributions."
        self._step_sizes = step_sizes
        self._num_steps = num_steps
        self._num_samples_per_step = num_samples_per_step
        self._gradient_function = gradient_function

    def sample_step(self, x, t, scheduler, **kwargs):

        for _ in range(self._num_samples_per_step):
            ss = self._step_sizes[t]
            std = (2 * ss) ** 0.5
            grad = self._gradient_function(x, scheduler, t=t, **kwargs)
            noise = torch.randn_like(grad) * std
            x = x + grad * ss + noise
        return x
