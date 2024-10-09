import os
import sys
import torch
from omegaconf import OmegaConf


sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from train_diffusion import TrainDiffusion
from train_gaussian import TrainGaussian
from utils.misc import HOME, get_model_ckpt
import policy_rollout.comp_inference as comp_inference


CKPT_DIR = os.path.join(HOME, "src/compositional_robotics/training/results")
OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyRollout:

    def __init__(self, roll_cfg: OmegaConf):
        OmegaConf.resolve(roll_cfg)
        self.compose = roll_cfg.compose
        model_type = roll_cfg.model_type
        if model_type == "dit":
            self.train_class = TrainDiffusion
        elif model_type == "gaussian":
            self.train_class = TrainGaussian
        else:
            raise NotImplementedError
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
                "action_keys",
            ]
            for key in override_keys:  # override with the original config
                if key in ori_cfg.keys():
                    roll_cfg[key] = ori_cfg[key]

            self.trd = self.train_class.create_from_checkpoint(ckpt_path)
            print(f">>>>>>>>>>>> Initializing model from: {ckpt_path}")
        elif self.compose:
            self.trd = None
        else:
            raise ValueError("No checkpoint found for the given key")
        self.roll_cfg = roll_cfg
        device = torch.device(roll_cfg.device)

        tr_objs = []
        if self.compose:
            base_policy_tags = roll_cfg.traj.base_trajs
            for bpt in base_policy_tags:
                _, ckpt_path = get_model_ckpt(
                    CKPT_DIR, bpt, [roll_cfg.ckpt_tag, "latest"]
                )
                print(f"Loading base policy from {ckpt_path}")
                tr_objs.append(self.train_class.create_from_checkpoint(ckpt_path))
        elif self.trd is not None:
            tr_objs.append(self.trd)
        self.base_policies = []
        for tr_obj in tr_objs:
            try:
                bp = tr_obj.ema_model
            except:
                bp = tr_obj.model
            bp.to(device)
            self.base_policies.append(bp)

    def get_model_pred(self, obs_history):
        """Get the model prediction for the current state."""
        policy = self.base_policies[0]  # for normalizer
        with torch.no_grad():
            obs_dict = {policy.obs_key: obs_history}
            if self.compose:
                result = comp_inference.predict_action(
                    roll_cfg=self.roll_cfg,
                    obs_dict=obs_dict,
                    base_policies=self.base_policies,
                    horizon=self.roll_cfg.max_traj_len,
                    comp_weights=self.roll_cfg.comp_weights,
                )
            else:
                result = policy.predict_action(
                    obs_dict=obs_dict,
                    horizon=self.roll_cfg.max_traj_len,
                    roll_cfg=self.roll_cfg,
                )
            pred_action = result["action_pred"]
        return pred_action
