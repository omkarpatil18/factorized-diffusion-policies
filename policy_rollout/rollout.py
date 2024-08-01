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


CKPT_DIR = os.path.join(HOME, "src/compositional_robotics/training/results")
OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyRollout:

    def __init__(self, roll_cfg: OmegaConf):
        OmegaConf.resolve(roll_cfg)
        self.compose = roll_cfg.compose
        ckpt_root, ckpt_path = get_model_ckpt(
            CKPT_DIR, roll_cfg.datasets.filepath, [roll_cfg.ckpt_tag, "latest"]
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
                "n_obs_steps",
                "n_action_steps",
                "obs_as_cond",
                "max_traj_len",
                "policy",
                "obs_keys",
                "action_keys"
            ]
            for key in override_keys:  # override with the original config
                if key in ori_cfg.keys():
                    roll_cfg[key] = ori_cfg[key]

            self.trd = TrainDiffusion.create_from_checkpoint(ckpt_path)
            print(f">>>>>>>>>>>> Initializing model from: {ckpt_path}")
        elif self.compose:
            self.trd = None
        else:
            raise ValueError("No checkpoint found for the given key")
        self.roll_cfg = roll_cfg

    def get_model_pred(self, obs_history):
        """Get the model prediction for the current state."""
        roll_cfg = self.roll_cfg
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

        policy = base_policies[0]  # for normalizer
        with torch.no_grad():
            obs_dict = {policy.obs_key: obs_history}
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

    