"""Code modified from Diffusion policy: https://github.com/real-stanford/diffusion_policy"""

import os
import copy
import torch
import time
import mujoco
import mujoco.viewer
import hydra
import numpy as np
from omegaconf import OmegaConf
from utils.train_utils import obs_key
from dataset_generation.diffik import DiffIK
from dataset_generation.traj_generator import Trajectory
from train_diffusion import TrainDiffusion
from utils.misc import HOME, get_model_ckpt
from composer.sampler import compositional_sample

CKPT_DIR = os.path.join(HOME, "src/compositional_dance/data/outputs")
OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyRollout:

    def __init__(self, cfg: OmegaConf):
        OmegaConf.resolve(cfg)
        print(OmegaConf.to_yaml(cfg))
        self.tg: Trajectory = hydra.utils.instantiate(cfg.traj.generator)
        self.diffik = DiffIK(
            self.tg, sample_ori=cfg.traj.generator.sample_ori, gui=False
        )
        ckpt_path = get_model_ckpt(
            CKPT_DIR, cfg.traj.generator.key, ["global", "latest"]
        )
        if ckpt_path:
            self.trd = TrainDiffusion.create_from_checkpoint(ckpt_path)
        else:
            print("Initializing a new TrainDiffusion object.")
            self.trd = TrainDiffusion(cfg)
        self.cfg = cfg

    def run(self):
        trainer = self.trd
        diffik = self.diffik
        model = diffik.model
        data = diffik.data
        cfg = self.cfg

        # Check if it is a composition and load the base policies
        num_rollouts = cfg.rollout.num
        device = torch.device(cfg.training.device)
        compose = cfg.rollout.compose
        trd_objs = []
        if compose:
            base_policy_tags = cfg.base_policies
            for bpt in base_policy_tags:
                trd_objs.append(
                    TrainDiffusion.create_from_checkpoint(
                        get_model_ckpt(CKPT_DIR, bpt, ["global", "latest"])
                    )
                )
        else:
            trd_objs.append(trainer)
        base_policies = []
        for trd_obj in trd_objs:
            if trd_obj.ema_model is not None:
                bp = trd_obj.ema_model
            else:
                bp = trd_obj.model
            bp.to(device)
            base_policies.append(bp)

        # diffusion is slow
        if self.tg.traj_time < 10:
            self.tg.traj_time = 10

        with mujoco.viewer.launch_passive(
            model=model,
            data=data,
            show_left_ui=False,
            show_right_ui=False,
        ) as viewer:
            for _ in range(num_rollouts):
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mjv_defaultFreeCamera(model, viewer.cam)
                viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE

                diffik.set_initial_state(viewer)
                while data.time < self.tg.traj_time:
                    step_start = time.time()

                    # Control the js to the desired end-effector position and orientation.
                    with torch.no_grad():
                        obs_dict = {
                            obs_key: np.expand_dims(
                                np.tile(data.qpos.copy(), (bp.n_obs_steps, 1)), 0
                            )
                        }
                        if compose:
                            result = bp.predict_action(
                                obs_dict,
                                sampler=compositional_sample,
                                base_policies=base_policies,
                            )
                        else:
                            result = bp.predict_action(obs_dict)
                        pred_action = result["action_pred"]

                    data.ctrl[diffik.actuator_ids] = pred_action.cpu().numpy()[0]
                    mujoco.mj_step(model, data)
                    viewer.sync()

                    # Check for OOB termination
                    if not self.tg.oo_box_check(*data.site(diffik.site_id).xpos.copy()):
                        print("-- OOB termination --")
                        break

                    time_until_next_step = diffik.dt - (time.time() - step_start)
                    if time_until_next_step > 0:
                        time.sleep(time_until_next_step)


# --config-dir=config/line --config-name=line_x
# --config-dir=config/line --config-name=line_y
@hydra.main(
    version_base=None, config_path=os.path.join(HOME, "src/compositional_dance/config")
)
def main(cfg: OmegaConf):
    rollout = PolicyRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
