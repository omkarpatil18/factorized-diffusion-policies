"""Code modified from Diffusion policy: https://github.com/real-stanford/diffusion_policy"""

import os
import pathlib
import torch
import time
import h5py
import mujoco
import mujoco.viewer
import hydra
from hydra import compose as config_compose
import numpy as np
from omegaconf import OmegaConf
from utils.train_utils import obs_key
from datagen.gen_primitives.diffik import DiffIK, InvalidIKException
from datagen.gen_primitives.traj_generator import Trajectory
from train_diffusion import TrainDiffusion
from utils.misc import HOME, DATA_DIR, get_model_ckpt, add_visual_capsule
import comp_inference
from mmd_fk import MMD_FK


CKPT_DIR = os.path.join(HOME, "src/compositional_robotics/training/results")
OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyRollout:

    def __init__(self, roll_cfg: OmegaConf):
        OmegaConf.resolve(roll_cfg)
        self.tg: Trajectory = hydra.utils.instantiate(roll_cfg.traj.generator)
        self.compose = roll_cfg.compose
        self.diffik = DiffIK(self.tg, sample_ori=roll_cfg.sample_ori, gui=False)
        ckpt_root, ckpt_path = get_model_ckpt(
            CKPT_DIR, roll_cfg.traj.generator.key, [roll_cfg.ckpt_tag, "latest"]
        )
        if ckpt_path and not self.compose:
            # Override the rollout config with that of the training one
            cfg_path = os.path.join(
                os.path.abspath(os.path.join(ckpt_root, os.pardir)),
                ".hydra/config.yaml",
            )
            ori_cfg = OmegaConf.load(cfg_path)
            override_keys = [
                "obs_dim",
                "action_dim",
                "max_traj_len",
                "n_obs_steps",
                "n_action_steps",
                "obs_as_cond",
                "policy",
            ]
            for key in override_keys:  # override with the original config
                if key in roll_cfg.keys():
                    roll_cfg[key] = ori_cfg[key]

            self.trd = TrainDiffusion.create_from_checkpoint(ckpt_path)
            print(f">>>>>>>>>>>> Initializing model from: {ckpt_path}")
        elif self.compose:
            self.trd = None
        else:
            raise ValueError("No checkpoint found for the given key")
        self.roll_cfg = roll_cfg
        # Structures for storing the rollout history
        self.pred_actions = []
        self.control_points = []

    def get_model_pred(self, base_policies):
        """Get the model prediction for the current state."""
        policy = base_policies[0]  # for normalizer
        with torch.no_grad():
            obs_dict = {obs_key: self.obs_history}
            if self.compose:
                result = comp_inference.predict_action(
                    roll_cfg=self.roll_cfg,
                    obs_dict=obs_dict,
                    base_policies=base_policies,
                    horizon=self.roll_cfg.max_traj_len,
                )
            else:
                result = policy.predict_action(
                    obs_dict=obs_dict,
                    horizon=self.roll_cfg.max_traj_len,
                    roll_cfg=self.roll_cfg,
                )
            pred_action = result["action_pred"]
        return pred_action

    def rollout_traj(self, pred_action, viewer):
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
            if viewer:
                add_visual_capsule(
                    viewer.user_scn,
                    og_xpos,
                    xpos,
                    0.002,
                    np.array([0.0, 1.0, 0.0, 1.0]),
                )
                viewer.user_scn.ngeom += 1
                og_xpos = xpos
                viewer.sync()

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

        # Check if it is a composition and load the base policies
        num_rollouts = roll_cfg.num_rollouts
        device = torch.device(roll_cfg.device)
        trd_objs = []
        if self.compose:
            base_policy_tags = roll_cfg.traj.base_trajs
            for bpt in base_policy_tags:
                _, ckpt_path = get_model_ckpt(
                    CKPT_DIR, bpt, [roll_cfg.ckpt_tag, "latest"]
                )
                print(f"Loading base policy from {ckpt_path}")
                trd_objs.append(TrainDiffusion.create_from_checkpoint(ckpt_path))
        elif self.trd is not None:
            trd_objs.append(self.trd)
        base_policies = []
        for trd_obj in trd_objs:
            if trd_obj.ema_model is not None:
                bp = trd_obj.ema_model
            else:
                bp = trd_obj.model
            bp.to(device)
            base_policies.append(bp)

        # Initialize the viewer
        if roll_cfg.gui:
            viewer = mujoco.viewer.launch_passive(
                model=model,
                data=data,
                show_left_ui=False,
                show_right_ui=False,
            )
        else:
            viewer = None

        # Rollout loop
        for _ in range(num_rollouts):
            mujoco.mj_resetDataKeyframe(model, data, 0)
            if viewer:
                mujoco.mjv_defaultFreeCamera(model, viewer.cam)
                viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            self.rollout_steps = 0
            try:
                diffik.set_initial_state(viewer)
            except InvalidIKException:
                print("InvalidIKException")
                continue
            if roll_cfg.obs_as_cond:
                self.obs_history = np.zeros((1, roll_cfg.n_obs_steps, roll_cfg.obs_dim))
                self.obs_history[:, -1, :] = np.expand_dims(data.qpos.copy(), 0)
                while self.rollout_steps < roll_cfg.max_traj_len:
                    pred_action = self.get_model_pred(base_policies).squeeze(0)
                    oob = self.rollout_traj(pred_action, viewer)
                    if oob:
                        break
                    self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
                    self.obs_history[:, -1, :] = np.expand_dims(data.qpos.copy(), 0)

            else:  # predicts the whole traj in one-go
                self.obs_history = np.tile(
                    data.qpos.copy(), (self.roll_cfg.n_obs_steps, 1)
                )
                self.obs_history = np.expand_dims(self.obs_history, 0)
                pred_action = self.get_model_pred(base_policies).squeeze(0)
                self.rollout_traj(pred_action, viewer)
            self.pred_actions.append(pred_action)

        # Calculate MMD-FK between predictions and the original distribution
        self.eval_preds()

    def eval_preds(self):
        """Calculate the MMD-FK between the predicted actions and the original distribution"""

        def eval_mmd_fk(traj_key):
            with h5py.File(os.path.join(DATA_DIR, "primitives", f"{traj_key}.h5"), "r") as f:
                js_grp = f["js"]
                demo_js = []
                for idx in np.random.choice(range(len(js_grp)), len(self.pred_actions)):
                    js = torch.as_tensor(
                        js_grp[str(idx)][()][: self.roll_cfg.max_traj_len]
                    )
                    if js.shape[0] == self.roll_cfg.max_traj_len:
                        demo_js.append(js)

                demo_js = torch.stack(demo_js).to(self.roll_cfg.device)
                pred_actions = torch.stack(self.pred_actions)
                mmd_fk = MMD_FK(self.roll_cfg, fk=True)
                dist = mmd_fk.dist(pred_actions, demo_js)
                print(f"MMD-FK for {traj_key}: {dist.item()}")

        if self.roll_cfg.compose:
            for traj_key in self.roll_cfg.traj.base_trajs:
                eval_mmd_fk(traj_key)
        else:
            traj_key = self.roll_cfg.traj.generator.key
            eval_mmd_fk(traj_key)


# traj, obs_as_cond, compose, num_rollouts, ckpt_tag, gui
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    rollout = PolicyRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
