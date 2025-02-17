"""Custom implementation of control_net for composing motion and guidance models"""

import torch
from models.diffusion.dit_model import DiT


class GuidedDiT(DiT):
    """Guide-able motion model"""

    def forward(self, x, t, cond, guidance):
        """
        Forward pass of Guided DiT.
        x: (N, n_action_steps, action_dim) tensor of actions
        t: (N,) tensor of diffusion timesteps
        cond: (N, n_obs_steps, obs_dim) tensor of observations
        guidance: (N, n_action_steps, action_dim) tensor from GuidanceModel
        """
        x = self.x_embedder(x) + self.pos_embed
        if cond is not None:
            cond = self.y_embedder(cond)

        # time
        timesteps = t
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=x.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(x.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(x.shape[0])
        c = self.t_embedder(timesteps)
        if cond is not None:
            c += cond
        assert len(guidance) == len(self.blocks)
        for block, g in zip(self.blocks, guidance):
            x = block(x, c) + g
        x = self.final_layer(x, c)
        return x


class GuidanceModel(DiT):
    """
    Implements learnable control/guidance for the motion model
    TODO: Try zero conv/weights
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x, t, cond):
        """
        Forward pass of GuidanceModel to return output of intermediate layers.
        x: (N, n_action_steps, action_dim) tensor of actions
        t: (N,) tensor of diffusion timesteps
        cond: (N, n_obs_steps, obs_dim) tensor of observations
        """
        x = self.x_embedder(x) + self.pos_embed
        if cond is not None:
            cond = self.y_embedder(cond)

        # time
        timesteps = t
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=x.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(x.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(x.shape[0])
        c = self.t_embedder(timesteps)
        if cond is not None:
            c += cond
        guidance = []
        for block in self.blocks:
            x = block(x, c)
            guidance.append(x)
        return guidance
