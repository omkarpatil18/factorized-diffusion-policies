import hydra
import torch
import numpy as np
from typing import Dict
from omegaconf import OmegaConf


def predict_action(
    roll_cfg: OmegaConf,
    obs_dict: Dict[str, torch.Tensor],
    base_policies=None,
    horizon=105,
    comp_weights=None,
) -> Dict[str, torch.Tensor]:
    """
    obs_dict: must include obs key
    result: must include action key
    base_policies: Policies to compose for prediction
    """
    noise_scheduler = hydra.utils.instantiate(roll_cfg.policy.noise_scheduler)
    obs_key = base_policies[0].obs_key
    action_key = base_policies[0].action_key
    normalizer = base_policies[0].normalizer  # assuming js

    nobs = normalizer[obs_key].normalize(obs_dict[obs_key]).to(roll_cfg.device)
    B, _, Do = nobs.shape
    To = roll_cfg.n_obs_steps
    assert Do == roll_cfg.obs_dim
    Da = roll_cfg.action_dim
    Ta = roll_cfg.n_action_steps

    # build input
    device = base_policies[0].device
    dtype = base_policies[0].dtype

    # handle different ways of passing observation
    cond = None
    if roll_cfg.obs_as_cond:
        # condition throught global feature
        cond = nobs.reshape(nobs.shape[0], -1)
        shape = (B, Ta, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
    else:
        # condition through impainting
        shape = (B, horizon, Da + Do)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        cond_data[:, :To, Da:] = nobs[:, :To]
        cond_mask[:, :To, Da:] = True

    # run sampling
    nsample = conditional_sample(
        roll_cfg,
        cond_data,
        cond_mask,
        cond=cond,
        base_policies=base_policies,
        scheduler=noise_scheduler,
        comp_weights=comp_weights,
    )

    # unnormalize prediction
    naction_pred = nsample[..., :Da]
    action_pred = normalizer[action_key].unnormalize(naction_pred)

    result = {action_key: action_pred, "action_pred": action_pred}
    if not roll_cfg.obs_as_cond:
        nobs_pred = nsample[..., Da:]
        obs_pred = normalizer[obs_key].unnormalize(nobs_pred)
        result["obs_pred"] = obs_pred
    return result


def composed_eps(base_policies, trajectory, t, cond=None, weights=None, **kwargs):
    """Adds eps predicted by each model"""
    # 2. predict model outputs
    outputs = []
    if weights is None:
        weights = [1 / len(base_policies)] * len(base_policies)
    assert len(weights) == len(base_policies), "Incorrect weights provided! ..."
    for w, policy in zip(weights, base_policies):
        outputs.append(w * policy.model(trajectory, t, cond=cond))
    return sum(outputs) / sum(weights)


def grad_func(trajectory, scheduler, **kwargs):
    """Gets the composed gradient of the noisy data distribution"""
    t = kwargs["t"]
    comp_eps = composed_eps(trajectory=trajectory, **kwargs)
    scale = np.sqrt(1 / (1 - scheduler.alphas_cumprod))[t]
    return -1 * comp_eps * scale


def conditional_sample(
    roll_cfg: OmegaConf,
    condition_data,
    condition_mask,
    cond=None,
    generator=None,
    base_policies=None,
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
    # num_inference_steps = cfg.num_inference_steps
    num_inference_steps = scheduler.config.num_train_timesteps
    scheduler.set_timesteps(num_inference_steps)
    ula_sampler = AnnealedULASampler(
        num_steps=scheduler.timesteps,
        num_samples_per_step=50,
        # step_sizes=torch.tensor([0.0002] * scheduler.config.num_train_timesteps),
        step_sizes=scheduler.betas * 0.1,
        gradient_function=grad_func,
    )

    for t in scheduler.timesteps:
        # Apply conditioning
        trajectory[condition_mask] = condition_data[condition_mask]

        # Reverse diffusion sampling
        comp_eps = composed_eps(
            base_policies=base_policies,
            trajectory=trajectory,
            t=t,
            cond=cond,
            weights=comp_weights,
        )
        trajectory = scheduler.step(
            comp_eps, t, trajectory, generator=generator, **kwargs
        ).prev_sample

        if t > 50 and roll_cfg.ula:
            # Apply conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # ULA sampling
            trajectory = ula_sampler.sample_step(
                trajectory,
                t,
                scheduler,
                base_policies=base_policies,
                cond=cond,
            )

    # finally make sure conditioning is enforced
    trajectory[condition_mask] = condition_data[condition_mask]
    return trajectory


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
