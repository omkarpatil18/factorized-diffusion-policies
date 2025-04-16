"""Training file for Guided Diffusion"""

import os
import copy
import hydra
from omegaconf import OmegaConf
import torch
import pathlib
import wandb
from models.diffusion.diffusion_policy import DiffusionPolicy
from train_diffusion import TrainDiffusion
from utils.misc import get_env_obs_dim, get_model_ckpt, CKPT_DIR


class TrainDblGuidedDiffusion(TrainDiffusion):
    """Train a Guided Diffusion Model"""

    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir)
        assert (
            cfg.mm_bb is not None or cfg.gdn1_bb is not None or cfg.load_from is not None
        ), "Guided diffusion needs a MM backbone, or load an existing ckpt"

    def configure_optimizer(self):
        """Overriden from TrainDiffusion"""
        pytorch_train_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"=== Total trainable parameters: {pytorch_train_params} ===")

        pytorch_frozen_params = sum(
            p.numel() for p in self.model.parameters() if not p.requires_grad
        )
        print(f"*** Total frozen parameters: {pytorch_frozen_params} ***")

        self.optimizer = hydra.utils.instantiate(
            self.cfg.optimizer,
            params=filter(lambda p: p.requires_grad, self.model.parameters()),
        )

    def configure_training_type(self):
        """Overriden from TrainDiffusion"""
        cfg = copy.deepcopy(self.cfg)
        if "mm_bb" in cfg and cfg.mm_bb is not None:
            assert not self.mm, "Cannot have a motion model backbone for an mm"
            _, ckpt_path = get_model_ckpt(
                directory=CKPT_DIR,
                ckpt_name=cfg.mm_bb,
                # ckpt_tag=["latest.ckpt"]
                ckpt_tag=["min-val-loss", ".ckpt"],
                # ckpt_tag=["min-test-action-mse-error", ".ckpt"],
            )

            print(f"->->-> Initializing motion model weights from {ckpt_path}")
            self.model_to_load = "m_model"
            self.load_checkpoint(
                path=ckpt_path,
                exclude_keys=["optimizer"],
                include_keys=[],
                strict=False,
                mm_bb=True,
            )

        if "gdn1_bb" in cfg and cfg.gdn1_bb is not None:
            _, ckpt_path = get_model_ckpt(
                directory=CKPT_DIR,
                ckpt_name=cfg.gdn1_bb,
                ckpt_tag=["latest.ckpt"]
                # ckpt_tag=["min-val-loss", ".ckpt"],
                # ckpt_tag=["min-test-action-mse-error", ".ckpt"],
            )

            print(f"=>=>=> Initializing gdn1 model weights from {ckpt_path}")
            self.model_to_load = "gdn1_model"
            self.load_checkpoint(
                path=ckpt_path,
                exclude_keys=["optimizer"],
                include_keys=[],
                strict=False,
                mm_bb=True,
            )
        self.model_to_load = None
        self.loss_func = self.model.compute_loss

    def filter_value(self, k, key, value, exclude_keys):
        """Overriden from BaseTrainer"""

        def reject(k, key, prt=True):
            if prt:
                print(f" @@!! {key}.{k} not transferred from mm", end=" !!@@")
            return self.__dict__[key].state_dict()[k]

        for exk in exclude_keys:
            if exk in k:
                return reject(k, key, prt=False)

        if self.model_to_load in k:
            # print(f">>>{k}", end="")
            return value[k.replace(self.model_to_load, "model")]  # accept
        else:
            return reject(k, key, prt=False)


OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("get_env_obs_dim", get_env_obs_dim, replace=True)

# datasets=pcd_rl_bench ++max_demos=10 models@_global_=dbl_gdn_dit ++datasets.filepath=pc_turn_oven_on ++mm_bb=mma1_pc_turn_oven_on_50 ++gdn1_bb=dit_50_gmodpcd1 ++logging.mode="disabled" 
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath("config")),
    config_name="train_diffusion",
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)
    train_guided_diff = TrainDblGuidedDiffusion(cfg)
    train_guided_diff.run()
    wandb.finish()


if __name__ == "__main__":
    main()

