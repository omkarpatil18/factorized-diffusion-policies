"""Custom implementation of control_net for composing motion and ctrl models"""

from typing import Union
import logging
import einops
import torch
import torch.nn as nn
from models.diffusion.dit_model import DiT
from models.unet.conditional_unet1d import (
    ConditionalUnet1D,
    ConditionalResidualBlock1D,
    Upsample1d,
    get_down_modules,
    get_mid_modules,
    make_zero_conv,
)
from models.unet.conv1d_components import SinusoidalPosEmb, zero_module, conv_nd

logger = logging.getLogger(__name__)


class BaseUnet(ConditionalUnet1D):
    """Controllable/Guidable motion model"""

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        cond,
        ctrl,
        **kwargs
    ):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        cond: (B,cond_dim)
        output: (B,T,input_dim)
        ctrl: (B,T,input_dim)
        """
        sample = einops.rearrange(sample, "b h t -> b t h")``

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor(
                [timesteps], dtype=torch.long, device=sample.device
            )
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        global_feature = self.diffusion_step_encoder(timesteps)

        if cond is not None:
            global_feature = torch.cat([global_feature, cond], axis=-1)

        x = sample
        h = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            h.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        # add ctrl mid block onwards
        x += ctrl.pop()

        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, h.pop() + ctrl.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)
        x = einops.rearrange(x, "b t h -> b h t")
        return x


class CtrlUnet(nn.Module):
    def __init__(
        self,
        input_dim,
        cond_dim=None,
        diffusion_step_embed_dim=256,
        down_dims=[256, 512, 1024],
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=False,
        **kwargs
    ):
        super().__init__()
        all_dims = [input_dim] + list(down_dims)

        dsed = diffusion_step_embed_dim
        diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        global_cond_dim = dsed
        if cond_dim is not None:
            global_cond_dim += cond_dim

        in_out = list(zip(all_dims[:-1], all_dims[1:]))
        mid_dim = all_dims[-1]
        self.mid_modules = get_mid_modules(
            mid_dim, global_cond_dim, kernel_size, n_groups, cond_predict_scale
        )
        down_modules = get_down_modules(
            in_out, global_cond_dim, kernel_size, n_groups, cond_predict_scale
        )
        self.diffusion_step_encoder = diffusion_step_encoder
        self.down_modules = down_modules

        # init zero convs
        self.zero_convs = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            self.zero_convs.append(dim_out)
        self.zero_convs.append([make_zero_conv(mid_dim)])

        logger.info(
            "number of parameters: %e", sum(p.numel() for p in self.parameters())
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        cond=None,
        **kwargs
    ):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        cond: (B,cond_dim)
        output: (B,T,input_dim)
        """
        sample = einops.rearrange(sample, "b h t -> b t h")

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor(
                [timesteps], dtype=torch.long, device=sample.device
            )
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        global_feature = self.diffusion_step_encoder(timesteps)

        if cond is not None:
            global_feature = torch.cat([global_feature, cond], axis=-1)

        x = sample
        ctrl = []
        h = []
        for zero_conv, (resnet, resnet2, downsample) in zip(
            self.zero_convs[:-1], self.down_modules
        ):
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            h.append(x)
            ctrl.append(zero_conv(x))
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)
        ctrl.append(self.zero_conv[-1](x))
        return ctrl
