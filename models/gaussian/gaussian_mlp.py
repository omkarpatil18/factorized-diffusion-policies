import torch
import numpy as np
import torch.nn as nn
from models.diffusion.dit_model import FeedForwardMLP as MLP


class GaussianMLP(nn.Module):
    """
    Gaussian model with an MLP backbone.
    """

    def __init__(
        self,
        n_action_steps,
        n_obs_steps,
        hidden_dim=12,
    ):
        super().__init__()
        self.start_block = MLP(in_features=n_obs_steps, out_features=128)
        self.hidden_blocks = nn.ModuleList(
            [
                *[MLP(in_features=128) for _ in range(hidden_dim//2)],
                MLP(in_features=128, out_features=256),
                *[MLP(in_features=256) for _ in range(hidden_dim//2)],
            ]
        )
        self.end_block = MLP(in_features=256, out_features=n_action_steps * 2)
        self.soft_plus = nn.Softplus()
        self._min = 0.01
        self._max = 10.0
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        for block in [self.start_block, *self.hidden_blocks, self.end_block]:
            nn.init.normal_(block.fc1.weight, std=0)
            nn.init.normal_(block.fc1.bias, std=0)
            nn.init.normal_(block.fc2.weight, std=0)
            nn.init.normal_(block.fc2.bias, std=0)

    def forward(self, cond):
        """
        Forward pass of Gaussian MLP.
        cond: (N, n_obs_steps, obs_dim) tensor of observations
        """
        x = cond
        for block in [self.start_block, *self.hidden_blocks, self.end_block]:
            x = block(x)
        return self.sample_gaussian(x)

    def sample_gaussian(self, dist_inputs):
        """Samples from the Gaussian resulting from the predicted mean and var"""
        N, action_dim, action_steps_mean_std = dist_inputs.shape
        split = action_steps_mean_std // 2

        inputs_mean = dist_inputs[..., :split]
        inputs_std = dist_inputs[..., split:]
        inputs_std = torch.clamp(
            self.soft_plus(inputs_std), min=self._min, max=self._max
        )

        return (
            inputs_mean
            + torch.normal(torch.zeros((N, action_dim, split)), std=1).to(
                device=inputs_std.device
            )
            * inputs_std
        )
