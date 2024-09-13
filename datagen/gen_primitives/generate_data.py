import os
import sys
import hydra
import pathlib
from omegaconf import OmegaConf

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from utils import set_seed, HOME
from diffik import DiffIK

OmegaConf.register_new_resolver("eval", eval, replace=True)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def gen_data(cfg: OmegaConf):
    print(os.path.join(os.path.dirname(__file__), ".."))
    OmegaConf.resolve(cfg)
    tg = hydra.utils.instantiate(cfg.traj.generator)
    planner = DiffIK(tg, sample_ori=cfg.sample_ori, gui=cfg.gui)
    idx = 0
    while idx < cfg.demos:
        print("Generating demo idx: ", idx)

        if planner.gen_demo():
            idx += 1
    planner.save_data(tg.key)


if __name__ == "__main__":
    set_seed(42)
    gen_data()
