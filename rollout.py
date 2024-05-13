"""Code modified from Diffusion policy: https://github.com/real-stanford/diffusion_policy"""

import os
import sys
import copy
import torch
import argparse
import time
import mujoco
import mujoco.viewer
import hydra
import numpy as np
from omegaconf import OmegaConf


HOME = "/home/omkar/src/compositional_dance"
# HOME = "/home/local/ASUAD/opatil3/src/compositional_dance"
sys.path.append(HOME)

from utils.train_utils import obs_key, action_key
from dataset_generation.diffik import DiffIK
from model.diffusion_unet_policy import DiffusionUnetPolicy
from train_diffusion import TrainDiffusion
from diffusers.training_utils import EMAModel

OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyRollout:

    def __init__(self, cfg: OmegaConf):
        OmegaConf.resolve(cfg)
        print(OmegaConf.to_yaml(cfg))
        self.tg = hydra.utils.instantiate(cfg.traj.generator)
        self.diffik = DiffIK(
            self.tg, sample_ori=cfg.traj.generator.sample_ori, gui=False
        )
        self.trd = TrainDiffusion.create_from_checkpoint(cfg.path)
        self.num_rollouts = cfg.rollout.num

    def run(self):
        trainer = self.trd
        cfg = copy.deepcopy(trainer.cfg)
        diffik = self.diffik
        model = diffik.model
        data = diffik.data

        device = torch.device(cfg.training.device)
        policy = self.trd.model
        if trainer.ema_model is not None:
            policy = self.trd.ema_model
        policy.to(device)

        with mujoco.viewer.launch_passive(
            model=model,
            data=data,
            show_left_ui=False,
            show_right_ui=False,
        ) as viewer:
            for _ in range(self.num_rollouts):
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mjv_defaultFreeCamera(model, viewer.cam)
                viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE

                diffik.set_initial_state(viewer)
                while data.time < self.tg.traj_time:
                    step_start = time.time()

                    # Check for OOB termination
                    pos = self.tg.pos_step(t=data.time)
                    if pos is None:
                        break

                    # Control the js to the desired end-effector position and orientation.
                    with torch.no_grad():
                        obs_dict = {
                            obs_key: np.expand_dims(
                                np.tile(data.qpos.copy(), (policy.n_obs_steps, 1)), 0
                            )
                        }
                        result = policy.predict_action(obs_dict)
                        pred_action = result["action_pred"]

                    data.ctrl[diffik.actuator_ids] = pred_action.cpu().numpy()[0]
                    mujoco.mj_step(model, data)
                    viewer.sync()
                    if viewer:
                        viewer.sync()

                    time_until_next_step = diffik.dt - (time.time() - step_start)
                    if time_until_next_step > 0:
                        time.sleep(time_until_next_step)


# --config-dir=config/line --config-name=line_x +path=/home/local/ASUAD/opatil3/src/compositional_dance/data/outputs/2024.05.12/08.15.57_train_diffusion_unet_line_x/checkpoints/latest.ckpt
# --config-dir=config/line --config-name=line_x +path=/home/omkar/src/compositional_dance/data/outputs/2024.05.12/08.15.57_train_diffusion_unet_line_x/checkpoints/latest.ckpt


@hydra.main(version_base=None, config_path=os.path.join(HOME, "config"))
def main(cfg: OmegaConf):
    rollout = PolicyRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
