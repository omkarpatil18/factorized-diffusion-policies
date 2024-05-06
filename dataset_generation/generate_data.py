import os
import sys
import hydra
import numpy as np
from omegaconf import OmegaConf

HOME = "/home/omkar/src/compositional_dance"
# HOME = "/home/local/ASUAD/opatil3/src/compositional_dance"
sys.path.append(HOME)

from dataset_generation.utils import set_seed
from diff_ik.diffik import GenerateDemosFromDiffIK

OmegaConf.register_new_resolver("eval", eval, replace=True)


@hydra.main(version_base=None, config_path=os.path.join(HOME, "config"))
def gen_data(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    print(OmegaConf.to_yaml(cfg))
    tg = hydra.utils.instantiate(cfg.traj.generator)
    planner = GenerateDemosFromDiffIK(tg, sample_ori=False, gui=True)
    NUM_DEMOS = 10
    idx = 0
    while idx < NUM_DEMOS:
        print("Generating demo idx: ", idx)

        if planner.gen_demo():
            idx += 1
    planner.save_data(tg.key)


if __name__ == "__main__":
    set_seed(42)
    gen_data()
