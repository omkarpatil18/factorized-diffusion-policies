import os
import sys
import hydra
import numpy as np
from omegaconf import OmegaConf

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils import set_seed, HOME
from diffik import DiffIK

OmegaConf.register_new_resolver("eval", eval, replace=True)


@hydra.main(
    version_base=None, config_path=os.path.join(HOME, "src/compositional_dance/config")
)
def gen_data(cfg: OmegaConf):
    print(os.path.join(os.path.dirname(__file__), ".."))
    OmegaConf.resolve(cfg)
    print(OmegaConf.to_yaml(cfg))
    tg = hydra.utils.instantiate(cfg.traj.generator)
    planner = DiffIK(tg, sample_ori=cfg.traj.generator.sample_ori, gui=cfg.gui)
    idx = 0
    while idx < cfg.traj.generator.demos:
        print("Generating demo idx: ", idx)

        if planner.gen_demo():
            idx += 1
    planner.save_data(tg.key)


if __name__ == "__main__":
    set_seed(42)
    gen_data()
