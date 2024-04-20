import torch
import torch.nn as nn
import torch.nn.functional as F
from base_models import (
    DiffusionTransformerEncoderBlock,
    TimestepEmbedding,
    FinalLayer,
    PositionEmbedding,
)
from diffusers import DDPMScheduler, DDIMScheduler
from common.rotation_torch import rot6d_to_rotmat


class SinglestepDiffusionModel(nn.Module):
    def __init__(self, config):
        super(SinglestepDiffusionModel, self).__init__()
        self.hidden_dim = config["hidden_dim"]
        self.num_transformer_heads = config["num_heads"]

        self.ref_pose_proj = nn.Linear(9, self.hidden_dim)
        self.noisy_pose_proj = nn.Linear(9, self.hidden_dim)

        self.max_dof = config["max_dof"]
        self.num_tokens = (
            self.max_dof + 1
        ) * 2 + 1  # (DOF+base) reference and current + target
        self.pos_embed = PositionEmbedding(
            dim=self.hidden_dim, max_seq_len=self.num_tokens, learned=False
        )
        self.t_embed = TimestepEmbedding(hidden_size=self.hidden_dim)
        self.encoder_blocks = nn.ModuleList(
            [
                DiffusionTransformerEncoderBlock(
                    hidden_size=self.hidden_dim, num_heads=self.num_transformer_heads
                )
                for _ in range(config["num_layers"])
            ]
        )
        self.final_layer = FinalLayer(hidden_size=self.hidden_dim, out_channels=9)

        self.causal_mask = torch.triu(
            torch.ones(self.num_tokens, self.num_tokens), diagonal=1
        ).to("cuda")
        self.causal_mask = self.causal_mask.masked_fill(
            self.causal_mask == 1, float("-inf")
        )
        self.causal_mask[:, self.max_dof + 1 :] = 0

        self.initialize_weights()

    def forward(self, ref_link_poses, noisy_poses, target_pose, mask, t):
        ref_link_feat = self.ref_pose_proj(ref_link_poses)
        noisy_feat = self.noisy_pose_proj(noisy_poses)
        target_feat = self.ref_pose_proj(target_pose).unsqueeze(1)

        # sequence is important here for masking
        x = torch.cat((noisy_feat, ref_link_feat, target_feat), dim=1)

        x = self.pos_embed(x)
        c = self.t_embed(t)
        for block in self.encoder_blocks:
            x = block(x, c, x_mask=mask)
        x = self.final_layer(x, c)
        return x

    def fixed_forward(self, ref_link_poses, target_pose):
        ref_link_feat = self.ref_pose_proj(ref_link_poses)
        target_feat = self.ref_pose_proj(target_pose).unsqueeze(1)
        return ref_link_feat, target_feat

    def denoising_forward(self, fixed_feats, noisy_poses, mask, t):
        ref_link_feat, target_feat = fixed_feats
        noisy_feat = self.noisy_pose_proj(noisy_poses)

        # sequence is important here for masking
        x = torch.cat((noisy_feat, ref_link_feat, target_feat), dim=1)

        x = self.pos_embed(x)
        c = self.t_embed(t)
        for block in self.encoder_blocks:
            x = block(x, c, x_mask=mask)
        x = self.final_layer(x, c)
        return x

    def initialize_weights(self):
        # Initialize linear layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        self.apply(_basic_init)

        # Initialize token pos embedding
        if self.pos_embed.learned:
            torch.nn.init.normal_(self.pos_embed.pos_enc, mean=0.0, std=0.02)
        # Initialize timestep embedding
        nn.init.normal_(self.t_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embed.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.encoder_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)


class SinglestepPosePlanningPolicy(SinglestepDiffusionModel):
    def __init__(self, config):
        super(SinglestepPosePlanningPolicy, self).__init__(config["noise_model"])
        if config["noise_schedule_type"] == "ddpm":
            self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=config["train_steps"],
                beta_schedule=config["beta_schedule"],
            )
        elif config["noise_schedule_type"] == "ddim":
            self.noise_scheduler = DDIMScheduler(
                num_train_timesteps=config["train_steps"],
                beta_schedule=config["beta_schedule"],
            )
        else:
            raise Exception("Invalid Noise Schedule")

    def get_mask(self, dof_mask):
        B = dof_mask.shape[0]
        dof_mask = dof_mask.float()
        dof_mask = dof_mask.masked_fill(dof_mask == 1, float("-inf"))
        # first max_dof+1 positions are generative
        assert dof_mask.shape[1] == self.max_dof + 1
        extended_dof_mask = (
            dof_mask.unsqueeze(-1).repeat(1, 1, self.num_tokens).transpose(-2, -1)
        )

        mask = self.causal_mask.detach().clone().unsqueeze(0).repeat(B, 1, 1)
        mask[:, :, : self.max_dof + 1] += extended_dof_mask
        mask[:, :, self.max_dof + 1 : 2 * (self.max_dof + 1)] += extended_dof_mask

        mask = mask.unsqueeze(1).repeat(1, self.num_transformer_heads, 1, 1)
        return mask

    def conditional_samples(self, data_dict, inference_steps=10):
        self.noise_scheduler.set_timesteps(inference_steps)
        ref_link_poses = data_dict["PA_9d"]
        B = ref_link_poses.shape[0]
        rel_poses_p = torch.randn(
            (B, self.max_dof + 1, 9), device=ref_link_poses.device
        )
        mask = self.get_mask(data_dict["dof_mask"])
        fixed_feats = self.fixed_forward(ref_link_poses, data_dict["goal_pose_9d"])
        for t in self.noise_scheduler.timesteps:
            t = t.to(ref_link_poses.device)
            with torch.no_grad():
                noisy_residual = self.denoising_forward(
                    fixed_feats, rel_poses_p, mask, t.unsqueeze(0)
                )
            rel_poses_p = self.noise_scheduler.step(
                noisy_residual[:, : self.max_dof + 1], t, rel_poses_p
            ).prev_sample
        return rel_poses_p

    def forward(self, data_dict):
        rel_poses = data_dict["TAB_9d_h"]
        B = rel_poses.shape[0]
        assert rel_poses.shape[1] == 1
        rel_poses = rel_poses.squeeze(1)

        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (B,),
            device=rel_poses.device,
        ).long()
        noise = torch.randn(rel_poses.shape, device=rel_poses.device)
        noisy_rel_poses = self.noise_scheduler.add_noise(rel_poses, noise, timesteps)

        mask = self.get_mask(data_dict["dof_mask"])
        noisy_residual = super().forward(
            data_dict["PA_9d"],
            noisy_rel_poses,
            data_dict["goal_pose_9d"],
            mask,
            timesteps,
        )

        loss = F.mse_loss(
            noisy_residual[:, : self.max_dof + 1], noise, reduction="none"
        )
        loss = loss[~data_dict["dof_mask"]]

        data_dict["loss"] = loss.mean()
        return data_dict
