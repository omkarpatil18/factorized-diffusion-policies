from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.multivariate_normal import MultivariateNormal
from einops import reduce

from models.tools.normalizer import LinearNormalizer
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
        naction_pred = torch.transpose(self.model(cond=nobs), 1, 2)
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
        pred = torch.transpose(self.model(cond=obs), 1, 2)
        loss = F.mse_loss(pred, action, reduction="none")
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss
