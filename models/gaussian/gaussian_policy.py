from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from models.tools.normalizer import LinearNormalizer
from models.tools.mask_generator import LowdimMaskGenerator
from models.tools.module_attr_mixin import ModuleAttrMixin


class GaussianPolicy(ModuleAttrMixin):
    def __init__(
        self,
        model: nn.Module,
        obs_dim,
        action_dim,
        n_action_steps,
        n_obs_steps,
        action_keys,
        obs_keys,
        # parameters passed to step
        **kwargs,
    ):
        super().__init__()
        self.model = model
        self.normalizer = LinearNormalizer()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.action_key = "action_" + "_".join(
            action_keys
        )  # inputs can be merged in the dataset
        self.obs_key = "obs_" + "_".join(obs_keys)
        self.n_obs_steps = n_obs_steps
        self.kwargs = kwargs

    # ========= inference  ============
    def predict_action(
        self, obs_dict: Dict[str, torch.Tensor], horizon=105, **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include obs key
        result: must include action key
        """

        assert self.obs_key in obs_dict
        nobs = torch.transpose(
            self.normalizer[self.obs_key].normalize(obs_dict[self.obs_key]), 1, 2
        )  # converts np to torch

        # handle different ways of passing observation
        naction_pred = sample_gaussian(torch.transpose(self.model(cond=nobs), 1, 2))
        action_pred = self.normalizer[self.action_key].unnormalize(naction_pred)

        result = {self.action_key: action_pred, "action_pred": action_pred}
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        # normalize input
        nbatch = self.normalizer.normalize(batch)
        obs = torch.transpose(nbatch[self.obs_key], 1, 2)
        action = nbatch[self.action_key]

        # handle different ways of passing observation
        pred = sample_gaussian(torch.transpose(self.model(cond=obs), 1, 2))
        loss = F.mse_loss(pred, action, reduction="none")
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss


def sample_gaussian(x):
    """Samples from the Gaussian resulting from the predicted mean and var"""
    N, action_steps_mean_std, action_dim = x.shape
    split = action_steps_mean_std // 2
    return torch.normal(mean=x[:, :split, :], std=x[:, split:, :])
