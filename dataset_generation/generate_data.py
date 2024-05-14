import os
import hydra
import numpy as np
from omegaconf import OmegaConf
from utils.misc import set_seed, HOME
from dataset_generation.diffik import DiffIK

OmegaConf.register_new_resolver("eval", eval, replace=True)


@hydra.main(version_base=None, config_path=os.path.join(HOME, "config"))
def gen_data(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    print(OmegaConf.to_yaml(cfg))
    tg = hydra.utils.instantiate(cfg.traj.generator)
    planner = DiffIK(tg, sample_ori=False, gui=True)
    idx = 0
    while idx < cfg.traj.generator.demos:
        print("Generating demo idx: ", idx)

        if planner.gen_demo():
            idx += 1
    planner.save_data(tg.key)


if __name__ == "__main__":
    set_seed(42)
    gen_data()
