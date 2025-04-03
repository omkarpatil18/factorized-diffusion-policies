"""Custom implementation of control_net for composing motion and guidance models"""

import numpy as np
import torch
import torch.nn as nn
from models.diffusion.dit_model import (
    DiT,
    TimestepEmbedder,
    DiffusionTransformerEncoderBlock,
    get_1d_sincos_pos_embed_from_grid,
)
from timm.models.vision_transformer import PatchEmbed
from utils.misc import RLBENCH_CAMERA_NAMES
from models.unet.conv1d_components import make_zero_conv


class GdnDiT(nn.Module):
    """
    Implements learnable guidance for the motion model
    """

    def __init__(
        self,
        action_dim,
        n_action_steps,
        obs_dim,  # rob_obs + env_obs
        n_obs_steps,
        rob_obs_dim,  # rob_obs
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        visual=True,
        # patch embed params
        input_size=96,
        patch_size=96,
        in_channels=3,
        camera_names=RLBENCH_CAMERA_NAMES,
        **kwargs
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.visual = visual
        self.camera_names = camera_names
        if visual:
            """
            >> stacking temporal dim and different obs modalities horizontally
            >> separate patch embedders for different cameras
            """
            self.x_img_embedders = nn.ModuleDict({})
            for cam in camera_names:
                self.x_img_embedders[cam] = PatchEmbed(
                    input_size,
                    patch_size,
                    in_channels,
                    hidden_size,
                    bias=True,
                )
            self.x_rob_obs_embedder = nn.Linear(
                in_features=rob_obs_dim, out_features=hidden_size
            )
            num_patches = self.x_img_embedders[camera_names[0]].num_patches * len(
                camera_names
            )
            self.context_len = num_patches * n_obs_steps + n_obs_steps
            # zero conv
            self.zero_wrap = nn.ModuleList(
                [
                    make_zero_conv(
                        in_channels=self.context_len, out_channels=n_action_steps
                    )
                    for _ in range(depth)
                ]
            )
        else:
            self.x_rob_obs_embedder = nn.Linear(
                in_features=rob_obs_dim, out_features=hidden_size
            )
            self.x_env_obs_embedder = nn.Linear(
                in_features=obs_dim - rob_obs_dim, out_features=hidden_size
            )
            self.context_len = n_obs_steps * 2
            # zero linear layer
            self.zero_wrap = LinearWrapper(
                hidden_size, self.context_len, n_action_steps, depth
            )

        # Will use learnable embeddings:
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.context_len, hidden_size) * 0.02,
            requires_grad=True,
        )

        # # Will use fixed sin-cos embedding:
        # self.pos_embed = nn.Parameter(
        #     torch.zeros(1, self.context_len, hidden_size),
        #     requires_grad=False,
        # )

        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = nn.Linear(
            in_features=action_dim * n_action_steps, out_features=hidden_size
        )
        self.blocks = nn.ModuleList(
            [
                DiffusionTransformerEncoderBlock(
                    hidden_size, num_heads, mlp_ratio=mlp_ratio
                )
                for _ in range(depth)
            ]
        )

        self.hidden_size = hidden_size
        self.n_action_steps = n_action_steps
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # # Initialize (and freeze) pos_embed by sin-cos embedding:
        # pos_embed = get_2d_sincos_pos_embed(
        #     self.pos_embed.shape[-1], int(self.context_len**0.5)
        # )
        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        if self.visual:
            for cam in self.camera_names:
                w = self.x_img_embedders[cam].proj.weight.data
                nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
                nn.init.constant_(self.x_img_embedders[cam].proj.bias, 0)
        else:
            nn.init.normal_(self.x_env_obs_embedder.weight, std=0.02)
            # init the linear wrapper to zero
            for layer in self.zero_wrap.layers:
                nn.init.constant_(layer.weight, 0)  # Set all weights to zero
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)  # Set all biases to zero

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        nn.init.normal_(self.x_rob_obs_embedder.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

    def forward(self, c_rob, t, a, c_env=None, im=None):
        """
        Forward pass of GdnDiT to return output of intermediate layers.
        c_rob: (N, n_obs_steps, rob_obs_dim) tensor of robot proprioception
        c_env: (N, n_obs_steps, env_obs_dim) tensor of lowdim env observations
        a: (N, action_dim*n_action_steps) tensor of actions
        t: (N,) tensor of diffusion timesteps
        im: {cam: (N, n_obs_steps, c, h, w)} dict of visual obs
        """
        x_rob_obs = self.x_rob_obs_embedder(c_rob)  # N, n_obs_steps, hidden_dim
        if self.visual:
            x_im = []
            for cam in self.camera_names:
                cam_img = im["cam_obs_" + cam]
                B, O_H, C, H, W = cam_img.shape
                cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
                features = self.x_img_embedders[cam](cam_img)
                x_im.append(
                    features.reshape(B, -1, self.hidden_size)
                )  # B, O_H, Hid_dim
            x_im = torch.concatenate(x_im, axis=1)  # B, O_H*NUM_CAM, Hid_dim
            x = torch.concatenate((x_im, x_rob_obs), dim=1)
        else:
            x_env_obs = self.x_env_obs_embedder(c_env)  # N, n_obs_steps, hidden_dim
            x = torch.concatenate((x_env_obs, x_rob_obs), dim=1)
        x += self.pos_embed
        cond = self.y_embedder(a)  # N, action_dim*O_H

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
        c += cond

        gdn = []
        for block, zero_w in zip(self.blocks, self.zero_wrap):
            x = block(x, c)
            gdn.append(zero_w(x))
        return gdn


class LinearWrapper(nn.Module):
    """Zero linear wrapper over the guidance model blocks"""

    def __init__(self, hidden_size, context_len, n_action_steps, depth):
        super(LinearWrapper, self).__init__()

        self.hidden_size = hidden_size
        self.context_len = context_len
        self.n_action_steps = n_action_steps

        # Create the module list for the linear layers
        self.layers = nn.ModuleList(
            [
                nn.Linear(
                    hidden_size * context_len, hidden_size * n_action_steps, bias=True
                )
                for _ in range(depth)
            ]
        )

    # Define the iterable functionality
    def __iter__(self):
        # Return an iterator over the layers with flatten and reshape logic included
        for layer in self.layers:
            yield self._wrap_layer(layer)

    def _wrap_layer(self, layer):
        # Return a function that flattens, applies the layer, and reshapes
        def wrapped_layer(x):
            # Flatten input starting from dimension 1
            B = x.shape[0]
            x = x.flatten(start_dim=1)

            # Pass through the current linear layer
            x = layer(x)

            # Reshape after passing through the layer
            return x.reshape(B, self.n_action_steps, self.hidden_size)

        return wrapped_layer


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate(
            [np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0
        )
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb
