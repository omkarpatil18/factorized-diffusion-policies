import os
import sys
import torch
import torch.nn as nn
from torch.nn import functional as F
from models.tools.normalizer import LinearNormalizer
from types import SimpleNamespace

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from act.detr_vae import build_ACT


class ACTPolicy(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        cfg = SimpleNamespace(**kwargs)
        model, optimizer = build_ACT_model_and_optimizer(cfg)
        self.model = model  # CVAE decoder
        self.optimizer = optimizer
        self.kl_weight = cfg.kl_weight
        print(f"KL Weight {self.kl_weight}")

        self.normalizer = LinearNormalizer()
        self.obs_dim = cfg.obs_dim
        self.action_dim = cfg.action_dim
        self.n_obs_steps = cfg.n_obs_steps
        self.num_queries = cfg.n_action_steps
        self.action_key = "action_" + "_".join(
            cfg.action_keys
        )  # inputs can be merged in the dataset
        self.env_obs_key = "env_obs_" + "_".join(cfg.env_obs_keys)
        self.rob_obs_key = "rob_obs_" + "_".join(cfg.rob_obs_keys)
        self.camera_names = cfg.camera_names

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def __call__(self, batch):  # qpos, image, actions=None, is_pad=None):
        # normalize input
        nbatch = self.normalizer.normalize(batch)
        qpos = nbatch[self.rob_obs_key]
        actions = nbatch[self.action_key]
        images = torch.stack([nbatch["cam_obs_" + cam] for cam in self.camera_names], 1)
        env_state = nbatch.get(self.env_obs_key, None)
        is_pad = nbatch.get("pad_mask", None)

        if actions is not None:  # training time
            actions = actions[:, : self.num_queries]
            is_pad = is_pad[:, : self.num_queries]
            a_hat, is_pad_hat, (mu, logvar) = self.model(
                qpos, images, env_state, actions, is_pad
            )
            total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)

            # form loss dict
            loss_dict = dict()
            all_l1 = F.l1_loss(actions, a_hat, reduction="none")
            l1 = (all_l1 * ~is_pad.unsqueeze(-1)).mean()
            loss_dict["l1"] = l1
            loss_dict["kl"] = total_kld[0]
            loss_dict["loss"] = loss_dict["l1"] + loss_dict["kl"] * self.kl_weight
            return loss_dict
        else:  # inference time
            a_hat, _, (_, _) = self.model(
                qpos, images, env_state
            )  # no action, sample from prior
            na_hat = self.normalizer[self.action_key].unnormalize(a_hat)
            result = {"action_pred": na_hat}
            return result

    def configure_optimizers(self):
        return self.optimizer


def kl_divergence(mu, logvar):
    batch_size = mu.size(0)
    assert batch_size != 0
    if mu.data.ndimension() == 4:
        mu = mu.view(mu.size(0), mu.size(1))
    if logvar.data.ndimension() == 4:
        logvar = logvar.view(logvar.size(0), logvar.size(1))

    klds = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    total_kld = klds.sum(1).mean(0, True)
    dimension_wise_kld = klds.mean(0)
    mean_kld = klds.mean(1).mean(0, True)
    return total_kld, dimension_wise_kld, mean_kld


def build_ACT_model_and_optimizer(cfg):
    model = build_ACT(cfg)
    model.cuda()

    param_dicts = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if "backbone" not in n and p.requires_grad
            ]
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if "backbone" in n and p.requires_grad
            ],
            "lr": cfg.optimizer.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(
        param_dicts, lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay
    )

    return model, optimizer
