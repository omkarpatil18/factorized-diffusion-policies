"""Custom implementation of control_net for composing pcd and vision models"""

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
from utils.misc import RLBENCH_CAMERA_NAMES, RLBENCH_PCD_NAMES
from models.unet.conv1d_components import make_zero_conv
from models.gdn_diffusion.gdn_dit import GdnDiT
from models.pcd_encoder.pointnet_extractor import DP3Encoder


class VisionGdnDiTLinear(nn.Module):
    """
    Implements learnable pcd/vision guidance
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
    # patch embed params (can be int or list/tuple per camera)
    input_size=[32, 32, 64],
    patch_size=[32, 32, 64],
    in_channels=3,
    camera_names=RLBENCH_CAMERA_NAMES,
    **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.visual = visual
        self.camera_names = camera_names
        """
        >> stacking temporal dim and different obs modalities horizontally
        >> separate patch embedders for different cameras/pcds
        """
        print(f">>>>> Camera names for gdn model: {self.camera_names}")
        if camera_names and len(camera_names) > 0:
            self.x_img_embedders = nn.ModuleDict({})
            num_patches = 0
            for i, cam in enumerate(camera_names):
                sz = input_size[i] if isinstance(input_size, (list, tuple)) else input_size
                ps = patch_size[i] if isinstance(patch_size, (list, tuple)) else patch_size
                self.x_img_embedders[cam] = PatchEmbed(sz, ps, in_channels, hidden_size, bias=True)
                num_patches += self.x_img_embedders[cam].num_patches
        else:
            num_patches = 0

        self.rob_obs_dim = rob_obs_dim
        if rob_obs_dim > 0:
            self.x_rob_obs_embedder = nn.Linear(
                in_features=rob_obs_dim, out_features=hidden_size
            )
            self.context_len = num_patches * n_obs_steps + n_obs_steps
        else:
            self.x_rob_obs_embedder = None
            self.context_len = num_patches * n_obs_steps
        # zero conv
        self.zero_wrap = nn.ModuleList(
            [
                make_zero_conv(
                    in_channels=self.context_len, out_channels=n_action_steps
                )
                for _ in range(depth)
            ]
        )

        # Will use learnable embeddings:
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.context_len, hidden_size) * 0.02,
            requires_grad=True,
        )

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
        self.block_wrappers = nn.ModuleList(
            [
                nn.Linear(
                    hidden_size * self.context_len,
                    hidden_size * n_action_steps,
                    bias=True,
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

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        if self.visual:
            for cam in self.camera_names:
                w = self.x_img_embedders[cam].proj.weight.data
                nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
                nn.init.constant_(self.x_img_embedders[cam].proj.bias, 0)
        else:
            nn.init.normal_(self.x_env_obs_embedder.weight, std=0.02)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.weight, std=0.02)
        if self.rob_obs_dim > 0:
            nn.init.normal_(self.x_rob_obs_embedder.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        for wrapper in self.block_wrappers:
            nn.init.constant_(wrapper.weight, 0)
            nn.init.constant_(wrapper.bias, 0)

    def forward(self, c_rob, t, a, im=None, **kwargs):
        """
        Forward pass of GdnDiT to return output of intermediate layers.
        c_rob: (B, n_obs_steps, rob_obs_dim) tensor of robot proprioception
        c_env: (B, n_obs_steps, env_obs_dim) tensor of lowdim env observations
        a: (B, action_dim*n_action_steps) tensor of actions
        t: (B,) tensor of diffusion timesteps
        im: {cam: (B, n_obs_steps, c, h, w)} dict of img obs
        pcd: {pcd_name: (B, n_obs_steps, N, c)} dict of pcd obs
        """
        if self.rob_obs_dim > 0:
            x_rob_obs = self.x_rob_obs_embedder(c_rob)  # N, n_obs_steps, hidden_dim
        else:
            x_rob_obs = None

        # img obs
        x_im = []
        for cam in self.camera_names:
            cam_img = im["cam_obs_" + cam]
            B, O_H, C, H, W = cam_img.shape
            cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
            features = self.x_img_embedders[cam](cam_img)
            x_im.append(features.reshape(B, -1, self.hidden_size))  # B, O_H, Hid_dim
        if len(x_im) > 0:
            x_im = torch.concatenate(x_im, axis=1)  # B, O_H*NUM_CAM, Hid_dim
            if x_rob_obs is not None:
                x = torch.concatenate((x_im, x_rob_obs), dim=1)
            else:
                x = x_im
        else:
            assert x_rob_obs is not None, "No input obs to the model"
            x = x_rob_obs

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
        batch_size = x.shape[0]
        for block, block_wrapper in zip(self.blocks, self.block_wrappers):
            x = block(x, c)
            gdn.append(
                block_wrapper(x.flatten(start_dim=1)).reshape(
                    batch_size,
                    self.n_action_steps,
                    self.hidden_size,  # assumes the same hidden size as the motion model
                )
            )
        return gdn
