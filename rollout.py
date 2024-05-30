"""Code modified from Diffusion policy: https://github.com/real-stanford/diffusion_policy"""

import os
import copy
import torch
import time
import mujoco
import mujoco.viewer
import hydra
from hydra import compose as config_compose
import numpy as np
from omegaconf import OmegaConf
from utils.train_utils import obs_key
from dataset_generation.diffik import DiffIK
from dataset_generation.traj_generator import Trajectory
from train_diffusion import TrainDiffusion
from utils.misc import HOME, get_model_ckpt
from composer import comp_inference

CKPT_DIR = os.path.join(HOME, "src/compositional_dance/data/outputs")
OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyRollout:

    def __init__(self, cfg: OmegaConf):
        OmegaConf.resolve(cfg)
        self.tg: Trajectory = hydra.utils.instantiate(cfg.traj.generator)
        self.compose = cfg.rollout.compose
        self.diffik = DiffIK(
            self.tg, sample_ori=cfg.traj.generator.sample_ori, gui=False
        )
        ckpt_root, ckpt_path = get_model_ckpt(
            CKPT_DIR, cfg.traj.generator.key, [cfg.rollout.tags, "latest"]
        )
        if ckpt_path and not self.compose:
            cfg_path = os.path.join(
                os.path.abspath(os.path.join(ckpt_root, os.pardir)),
                ".hydra/config.yaml",
            )
            ori_cfg = OmegaConf.load(cfg_path)
            for key in ori_cfg.keys():  # override with the original config
                cfg[key] = ori_cfg[key]
            self.trd = TrainDiffusion.create_from_checkpoint(ckpt_path)
            print(f"############ Initializing model from: {ckpt_path}")
        elif self.compose:
            self.trd = TrainDiffusion(cfg)
            print(">>>>>>>>>>>> Initializing a new TrainDiffusion object. <<<<<<<<<<<<")
        else:
            raise ValueError("No checkpoint found for the given key")
        self.cfg = cfg

    def get_model_pred(self, base_policies):
        """Get the model prediction for the current state."""
        policy = base_policies[0]  # for normalizer
        with torch.no_grad():
            obs_dict = {obs_key: self.obs_history}
            if self.compose:
                result = comp_inference.predict_action(
                    cfg=self.cfg,
                    obs_dict=obs_dict,
                    base_policies=base_policies,
                    horizon=self.cfg.max_traj_len,
                )
            else:
                result = policy.predict_action(obs_dict)
            pred_action = result["action_pred"]
        return pred_action

    def run(self):
        trainer = self.trd
        diffik = self.diffik
        model = diffik.model
        data = diffik.data
        cfg = self.cfg

        # Check if it is a composition and load the base policies
        num_rollouts = cfg.rollout.num
        device = torch.device(cfg.training.device)
        trd_objs = []
        if self.compose:
            base_policy_tags = cfg.base_policies
            for bpt in base_policy_tags:
                _, ckpt_path = get_model_ckpt(
                    CKPT_DIR, bpt, [cfg.rollout.tags, "latest"]
                )
                print(f"Loading base policy from {ckpt_path}")
                trd_objs.append(TrainDiffusion.create_from_checkpoint(ckpt_path))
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
                if cfg.obs_as_global_cond:
                    self.obs_history = np.zeros((1, cfg.n_obs_steps, cfg.obs_dim))
                    self.obs_history[:, -1, :] = np.expand_dims(data.qpos.copy(), 0)

                    while data.time < self.tg.traj_time:
                        step_start = time.time()
                        pred_action = self.get_model_pred(base_policies)
                        data.ctrl[diffik.actuator_ids] = pred_action.cpu().numpy()[0]
                        mujoco.mj_step(model, data)
                        viewer.sync()
                        # Check for OOB termination
                        if not self.tg.oo_box_check(
                            *data.site(diffik.site_id).xpos.copy()
                        ):
                            print("-- OOB termination --")
                            break
                        time_until_next_step = diffik.dt - (time.time() - step_start)
                        if time_until_next_step > 0:
                            time.sleep(time_until_next_step)
                        self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
                        self.obs_history[:, -1, :] = np.expand_dims(data.qpos.copy(), 0)

                else:  # predicts the whole traj in one-go
                    self.obs_history = np.tile(
                        data.qpos.copy(), (self.cfg.n_obs_steps, 1)
                    )
                    self.obs_history = np.expand_dims(self.obs_history, 0)
                    pred_action = self.get_model_pred(base_policies).squeeze(0)

                    for js_idx in range(pred_action.shape[0]):
                        js = (
                            pred_action[js_idx, : trainer.model.action_dim]
                            .cpu()
                            .numpy()
                        )
                        step_start = time.time()
                        # Control the robot
                        data.ctrl[diffik.actuator_ids] = js[diffik.actuator_ids]
                        mujoco.mj_step(model, data)
                        viewer.sync()
                        # Run the simulation in real time
                        time_until_next_step = diffik.dt - (time.time() - step_start)
                        if time_until_next_step > 0:
                            time.sleep(time_until_next_step)


# task, obs_as_global_cond, rollout.compose, rollout.num, rollout.tags, demos, gui
@hydra.main(
    version_base=None, config_path=os.path.join(HOME, "src/compositional_dance/config")
)
def main(cfg: OmegaConf):
    rollout = PolicyRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
