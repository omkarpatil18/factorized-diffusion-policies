"""Training file for Guided Diffusion"""

import os
import copy
import hydra
from omegaconf import OmegaConf
import torch
import pathlib
import wandb
from models.diffusion.diffusion_policy import DiffusionPolicy
from train_rr_diffusion import TrainDiffusion
from utils.misc import get_env_obs_dim, get_model_ckpt, CKPT_DIR


class TrainGuidedDiffusion(TrainDiffusion):
    """Train a Guided Diffusion Model"""

    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir)
        assert (
            cfg.mm_bb is not None or cfg.load_from is not None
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
            if cfg.mm_cond_mod == "pcd" or cfg.mm_cond_mod == "vision":
                _, ckpt_path = get_model_ckpt(
                    directory=os.path.join(
                        CKPT_DIR, "results", cfg.datasets.folder, cfg.datasets.filepath
                    ),
                    ckpt_name=cfg.mm_bb,
                    # ckpt_tag=["latest.ckpt"],
                    ckpt_tag=["min-val-loss", ".ckpt"],
                    # ckpt_tag=["min-test-action-mse-error", ".ckpt"],
                )
            else:
                _, ckpt_path = get_model_ckpt(
                    directory=CKPT_DIR,
                    ckpt_name=cfg.mm_bb,
                    ckpt_tag=[self.cfg.mm_ckpt_tag],
                    # ckpt_tag=["min-val-loss", ".ckpt"],
                    # ckpt_tag=["min-test-action-mse-error", ".ckpt"],
                )

            print(f"->->-> Initializing motion model weights from {ckpt_path}")
            self.load_checkpoint(
                path=ckpt_path,
                exclude_keys=["optimizer"],
                include_keys=[],
                strict=False,
                mm_bb=True,
            )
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

        if "m_model" in k:
            # print(f">>>{k}", end="")
            return value[k.replace("m_model", "model")]  # accept
        elif "mm_backbones" in k:
            return value[k.replace("mm_backbones", "backbones")]  # accept
        else:
            return reject(k, key, prt=False)


OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("get_env_obs_dim", get_env_obs_dim, replace=True)


# datasets=rl_bench ++logging.mode="disabled" ++max_demos=5 models@_global_=guided_dit ++datasets.filepath=open_box ++mm_bb=mm6_open_box_50
# CUDA_VISIBLE_DEVICES=0 python train_guided_diffusion.py datasets=rl_bench ++max_demos=50 models@_global_=guided_dit ++datasets.filepath=close_box ++mm_bb=mm6_close_box_50
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath("config")),
    config_name="train_rr_diffusion",
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)
    train_guided_diff = TrainGuidedDiffusion(cfg)
    train_guided_diff.run()
    wandb.finish()


if __name__ == "__main__":
    main()

"""
Adroit runs
-----------
>> o4h64r48 is worse
vgna1: o2h16r16
vgna4: o2h16r16 lr 1e-3 weigth decay 0
vgna5: o2h16r16 lr 1e-5 weigth decay 0
vgna6: o2h16r16 min val ckpt
vgna7: o2h16r16 min val ckpt lr 1e-4 weight decay 1e-8
vgna8: disconnected transformer blocks o2h16r16 min val ckpt lr 1e-4 weight decay 0
vgna9: no wrapper, zero init adaln o2h16r16 min val ckpt lr 1e-4 weight decay 1e-3
vgnb1: no wrapper, zero init adaln o2h16r16 min val ckpt lr 1e-4 weight decay 0
vgnb2: zero x-emb layer, zero init adaln o2h16r16 min val ckpt lr 1e-4 weight decay 1e-3
vgnb3: final layer out o2h16r16 min val ckpt lr 1e-4 weight decay 1e-3
vgnb4: repeating vgna7 with wd=0
vgnb5: disconnected transformer blocks o2h16r16 min val ckpt lr 1e-4 weight decay 1e-6
vgnb6: disconnected transformer blocks o2h16r16 min val ckpt lr 1e-4 weight decay 1e-8
vgnb7: o2h16r16 min val ckpt lr 1e-4 weight decay 1e-6
vgnb8: o2h16r16 min val ckpt lr 1e-4 weight decay 1e-8

vx1: lr 1e-4 wd 1e-3
vxa1: lr 1e-4 wd 1e-8
vxb1: weights zero init lr 1e-4 wd 1e-3
"""
