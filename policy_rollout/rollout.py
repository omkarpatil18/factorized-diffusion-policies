import os
import sys
import torch
from omegaconf import OmegaConf


sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from train_diffusion import TrainDiffusion
from train_guided_diffusion import TrainGuidedDiffusion
from utils.misc import CKPT_DIR, get_model_ckpt
import policy_rollout.comp_inference as comp_inference


OmegaConf.register_new_resolver("eval", eval, replace=True)


class PolicyRollout:

    def __init__(self, roll_cfg: OmegaConf):
        OmegaConf.resolve(roll_cfg)
        self.compose = roll_cfg.compose
        if "gdn" in roll_cfg.train_class or "ctrl" in roll_cfg.train_class:
            self.train_class = TrainGuidedDiffusion
        else:
            self.train_class = TrainDiffusion
        ckpt_root, ckpt_path = get_model_ckpt(
            CKPT_DIR,
            roll_cfg.datasets.filepath,
            [roll_cfg.ckpt_tag, "latest", ".ckpt"],
            # "min-val-loss",
            # ".ckpt",
            # ],
        )
        if ckpt_path and not self.compose:
            # Override the rollout config with that of the training one
            cfg_path = os.path.join(
                os.path.abspath(os.path.join(ckpt_root, os.pardir)),
                ".hydra/config.yaml",
            )
            ori_cfg = OmegaConf.load(cfg_path)
            override_keys = [
                # "obs_dim",
                "action_dim",
                "n_obs_steps",
                "n_action_steps",
                "max_traj_len",
                "policy",
                "env_obs_keys",
                "rob_obs_keys",
                "action_keys",
            ]
            for key in override_keys:  # override with the original config
                if key in ori_cfg.keys():
                    roll_cfg[key] = ori_cfg[key]

            self.trd = self.train_class.create_from_checkpoint(ckpt_path, strict=False)
            print(f">>>>>>>>>>>> Initializing model from: {ckpt_path}")
        elif self.compose:
            self.trd = None
        else:
            raise ValueError("No checkpoint found for the given key")
        self.roll_cfg = roll_cfg
        device = torch.device(roll_cfg.device)

        tr_objs = []
        if self.compose:
            # Few-shot policy
            _, ckpt_path = get_model_ckpt(
                directory=CKPT_DIR,
                ckpt_name=roll_cfg.ckpt_tag,
                ckpt_tag=[roll_cfg.task_name, "latest.ckpt"],
            )
            print(f" =>> Loading few-shot policy from {ckpt_path}")
            tr_objs.append(
                self.train_class.create_from_checkpoint(ckpt_path, strict=False)
            )

            # Motion model policy
            ckpt_tag_name = "min-val-loss"
            if (
                self.roll_cfg.compose == True
            ):  # simple addition of scores: use latest ckpt
                ckpt_tag_name = "latest"
            _, ckpt_path = get_model_ckpt(
                directory=CKPT_DIR,
                ckpt_name=roll_cfg.mm_bb,
                ckpt_tag=[ckpt_tag_name, ".ckpt"],
            )
            print(f" =>> Loading motion model from {ckpt_path}")
            tr_objs.append(
                self.train_class.create_from_checkpoint(ckpt_path, strict=False)
            )

        elif self.trd is not None:
            tr_objs.append(self.trd)
        self.base_policies = []
        for tr_obj in tr_objs:
            try:
                bp = tr_obj.ema_model
                assert bp is not None
            except:
                bp = tr_obj.model
            bp.to(device)
            self.base_policies.append(bp)
        self.camera_names = self.base_policies[0].camera_names

    def get_model_pred(self, rob_obs_history, **kwargs):
        """Get the model prediction for the current state."""
        g_policy = self.base_policies[0]  # for normalizer
        with torch.no_grad():
            if self.roll_cfg.mm:
                obs_dict = {
                    g_policy.rob_obs_key: rob_obs_history,
                }
            else:
                obs_dict = {
                    g_policy.rob_obs_key: rob_obs_history,
                    **kwargs,  # env_obs_history and visual inputs
                }
            if "env_obs_history" in kwargs:
                obs_dict[g_policy.env_obs_key] = kwargs["env_obs_history"]
                del obs_dict["env_obs_history"]

            if self.compose:
                result = comp_inference.predict_action(
                    roll_cfg=self.roll_cfg,
                    obs_dict=obs_dict,
                    base_policies=self.base_policies,
                    comp_weights=self.roll_cfg.comp_weights,
                )
            else:
                result = g_policy.predict_action(
                    obs_dict=obs_dict,
                    roll_cfg=self.roll_cfg,
                )
            pred_action = result["action_pred"]
        return pred_action
