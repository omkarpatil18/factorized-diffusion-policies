import os
import sys
import pathlib
import torch
import time
import h5py
import mujoco
import mujoco.viewer
import hydra
import numpy as np
from omegaconf import OmegaConf


sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from datagen.gen_primitives.diffik import DiffIK, InvalidIKException
from datagen.gen_primitives.traj_generator import Trajectory
from train_diffusion import TrainDiffusion
from utils.misc import HOME, DATA_DIR, get_model_ckpt, add_visual_capsule
import policy_rollout.comp_inference as comp_inference
from policy_rollout.rollout import PolicyRollout
from mmd_fk import MMD_FK


CKPT_DIR = os.path.join(HOME, "src/compositional_robotics/training/results")
OmegaConf.register_new_resolver("eval", eval, replace=True)


class MujocoRollout(PolicyRollout):

    def __init__(self, roll_cfg: OmegaConf):
        super().__init__(roll_cfg)
        self.tg: Trajectory = hydra.utils.instantiate(roll_cfg.traj.generator)
        self.diffik = DiffIK(self.tg, sample_ori=roll_cfg.sample_ori, gui=False)
        # Structures for storing the rollout history
        self.pred_actions = []
        self.control_points = []

    def rollout_traj(self, pred_action, mj_viewer):
        diffik = self.diffik
        model = diffik.model
        data = diffik.data
        roll_cfg = self.roll_cfg
        og_xpos = data.site(diffik.site_id).xpos.copy()

        for js_idx in range(pred_action.shape[0]):
            self.rollout_steps += 1
            js = pred_action[js_idx, : roll_cfg.action_dim].cpu().numpy()
            step_start = time.time()
            # Control the robot
            data.ctrl[diffik.actuator_ids] = js[diffik.actuator_ids]
            mujoco.mj_step(model, data)

            # Visualize the trajectory
            xpos = data.site(diffik.site_id).xpos.copy()
            if mj_viewer:
                add_visual_capsule(
                    mj_viewer.user_scn,
                    og_xpos,
                    xpos,
                    0.002,
                    np.array([0.0, 1.0, 0.0, 1.0]),
                )
                mj_viewer.user_scn.ngeom += 1
                og_xpos = xpos
                mj_viewer.sync()

            # Run the simulation in real time
            time_until_next_step = diffik.dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

            # Check for OOB termination
            if not self.tg.oo_box_check(*data.site(diffik.site_id).xpos.copy()):
                # print("-- OOB termination --")
                return True
        return False

    def run(self):
        diffik = self.diffik
        model = diffik.model
        data = diffik.data
        roll_cfg = self.roll_cfg
        num_rollouts = roll_cfg.num_rollouts

        # Initialize the viewer
        if roll_cfg.gui:
            mj_viewer = mujoco.viewer.launch_passive(
                model=model,
                data=data,
                show_left_ui=False,
                show_right_ui=False,
            )
        else:
            mj_viewer = None

        # Rollout loop
        for _ in range(num_rollouts):
            mujoco.mj_resetDataKeyframe(model, data, 0)
            if mj_viewer:
                mujoco.mjv_defaultFreeCamera(model, mj_viewer.cam)
                mj_viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            self.rollout_steps = 0
            try:
                diffik.set_initial_state(mj_viewer)
            except InvalidIKException:
                continue
            if roll_cfg.obs_as_cond:
                self.obs_history = np.zeros((1, roll_cfg.n_obs_steps, roll_cfg.obs_dim))
                self.obs_history[:, :, :] = np.expand_dims(data.qpos.copy(), 0)
                while self.rollout_steps < roll_cfg.max_traj_len:
                    pred_action = self.get_model_pred(self.obs_history).squeeze(0)
                    oob = self.rollout_traj(pred_action, mj_viewer)
                    if oob:
                        break
                    self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
                    self.obs_history[:, -1, :] = np.expand_dims(data.qpos.copy(), 0)

            else:  # predicts the whole traj in one-go
                self.obs_history = np.tile(
                    data.qpos.copy(), (self.roll_cfg.n_obs_steps, 1)
                )
                self.obs_history = np.expand_dims(self.obs_history, 0)
                pred_action = self.get_model_pred(self.obs_history).squeeze(0)
                self.rollout_traj(pred_action, mj_viewer)
            self.pred_actions.append(pred_action)


# traj, obs_as_cond, compose, num_rollouts, ckpt_tag, gui
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    rollout = MujocoRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
