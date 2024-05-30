import hydra
import torch
from typing import Dict
from omegaconf import OmegaConf
from utils.train_utils import obs_key, action_key
from model.tools.normalizer import LinearNormalizer
from dataset import data_keys


def predict_action(
    cfg: OmegaConf,
    obs_dict: Dict[str, torch.Tensor],
    base_policies=None,
    horizon=105,
) -> Dict[str, torch.Tensor]:
    """
    obs_dict: must include obs key
    result: must include action key
    base_policies: Policies to compose for prediction
    """
    noise_scheduler = hydra.utils.instantiate(cfg.policy.noise_scheduler)
    # normalizer = base_policies[0].normalizer
    normalizer = LinearNormalizer()
    normalizer.fit(data={key: {} for key in data_keys}, last_n_dims=1, mode="limits")

    assert obs_key in obs_dict
    nobs = normalizer[obs_key].normalize(obs_dict[obs_key])
    B, _, Do = nobs.shape
    To = cfg.n_obs_steps
    assert Do == cfg.obs_dim
    Da = cfg.action_dim
    Ta = cfg.n_action_steps

    # build input
    device = base_policies[0].device
    dtype = base_policies[0].dtype

    # handle different ways of passing observation
    global_cond = None
    if cfg.obs_as_global_cond:
        # condition throught global feature
        global_cond = nobs.reshape(nobs.shape[0], -1)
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
        cond_data,
        cond_mask,
        global_cond=global_cond,
        base_policies=base_policies,
        scheduler=noise_scheduler,
    )

    # unnormalize prediction
    naction_pred = nsample[..., :Da]
    action_pred = normalizer[action_key].unnormalize(naction_pred)

    result = {action_key: action_pred, "action_pred": action_pred}
    if not cfg.obs_as_global_cond:
        nobs_pred = nsample[..., Da:]
        obs_pred = normalizer[obs_key].unnormalize(nobs_pred)
        result["obs_pred"] = obs_pred
    return result


def conditional_sample(
    condition_data,
    condition_mask,
    global_cond=None,
    generator=None,
    base_policies=None,
    scheduler=None,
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
    scheduler.set_timesteps(scheduler.config.num_train_timesteps)

    for t in scheduler.timesteps:
        # 1. apply conditioning
        trajectory[condition_mask] = condition_data[condition_mask]

        # 2. predict model outputs
        outputs = []
        for policy in base_policies:
            outputs.append(policy.model(trajectory, t, global_cond=global_cond))
        # 3. compute previous image: x_t -> x_t-1
        trajectory = scheduler.step(
            sum(outputs) / len(outputs), t, trajectory, generator=generator, **kwargs
        ).prev_sample

    # finally make sure conditioning is enforced
    trajectory[condition_mask] = condition_data[condition_mask]

    return trajectory
