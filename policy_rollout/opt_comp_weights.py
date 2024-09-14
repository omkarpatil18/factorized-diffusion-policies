"""Module to infer the compositional weights using non-gradient based optimization"""

import os
import sys
import h5py
import hydra
import pathlib
import numpy as np
import torch
import mujoco
from omegaconf import OmegaConf
from scipy.optimize import minimize


sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import HOME, DATA_DIR, softmax
import policy_rollout.comp_inference as comp_inference
from policy_rollout.rollout import PolicyRollout
from mujoco_rollout import eval_mmd_fk as _eval_mmd_fk
from datagen.gen_primitives.diffik import DiffIK, InvalidIKException
from datagen.gen_primitives.traj_generator import Trajectory

NUM_SAMPLES = 5
EPS = 1e-6


def _gen_comp_samples(comp_weights, roll_cfg, obs_hist_list, base_policies):
    """
    Generate compositional samples. Args:
    comp_weights: input comp weights for diffusion sampling
    roll_cfg: rollout omegaconf
    obs_hist_dict: dict of obs history indexed by iteration number
    base_policies: set of base policies to compose
    """
    policy = base_policies[0]  # for normalizer
    with torch.no_grad():
        obs_dict = {policy.obs_key: torch.concatenate(obs_hist_list, dim=0)}
        result = comp_inference.predict_action(
            roll_cfg=roll_cfg,
            obs_dict=obs_dict,
            base_policies=base_policies,
            horizon=roll_cfg.max_traj_len,
            comp_weights=comp_weights,
        )
        pred = result["action_pred"]
    return pred


def _get_score(comp_weights, roll_cfg, diffik, base_policies, demo_js):
    """Generate compositional samples with the weights and eval mmd-fk"""
    samples = _gen_comp_samples(comp_weights, roll_cfg, diffik, base_policies)
    traj_key = roll_cfg.traj.generator.key
    mmd_fk_val = _eval_mmd_fk(roll_cfg, traj_key, samples, demo_js=demo_js)
    return mmd_fk_val


class OptCompWeights(PolicyRollout):
    def __init__(self, roll_cfg: OmegaConf):
        super().__init__(roll_cfg)
        self.tg: Trajectory = hydra.utils.instantiate(roll_cfg.traj.generator)
        self.diffik = DiffIK(self.tg, sample_ori=roll_cfg.sample_ori, gui=False)

    def optimize_weights(self):
        """Method to optimize the composition weights"""
        diffik = self.diffik
        roll_cfg = self.roll_cfg
        base_policies = self.base_policies

        # set the sampling conditionals
        itr = 0
        obs_hist_list = []
        while itr < NUM_SAMPLES:
            mujoco.mj_resetDataKeyframe(diffik.model, diffik.data, 0)
            try:
                diffik.set_initial_state(None)
            except InvalidIKException:
                continue
            itr += 1
            obs_history = np.zeros((1, roll_cfg.n_obs_steps, roll_cfg.obs_dim))
            obs_history[:, :, :] = np.expand_dims(diffik.data.qpos.copy(), 0)
            obs_hist_list.append(torch.as_tensor(obs_history))

        # get the reference data
        traj_key = roll_cfg.traj.generator.key
        ds_path = os.path.join(DATA_DIR, roll_cfg.datasets.folder, f"{traj_key}.h5")
        target_demo_js = []
        with h5py.File(
            ds_path,
            "r",
        ) as f:
            print(f"+++ Using DS path: {ds_path}")
            js_grp = f["js"]
            np.random.seed(seed=42)  # deterministic randomness for opt
            for idx in np.random.choice(range(len(js_grp)), NUM_SAMPLES):
                js = torch.as_tensor(js_grp[str(idx)][()][: roll_cfg.max_traj_len])
                if js.shape[0] == roll_cfg.max_traj_len:
                    target_demo_js.append(js)

        # init values from mmd-fk between datasets
        # x0 = [1 / len(base_policies)] * len(base_policies)
        base_trajs = roll_cfg.traj.base_trajs
        traj_data = {}
        for traj in base_trajs:
            ds_path = os.path.join(
                DATA_DIR,
                roll_cfg.datasets.folder,
                f"{traj.replace('_5_', '').replace('_15_', '').replace('_40_', '')}.h5",
            )
            demo_js = []
            with h5py.File(
                ds_path,
                "r",
            ) as f:
                # print(f"+++ Using DS path: {ds_path}")
                js_grp = f["js"]
                np.random.seed(seed=42)  # deterministic randomness for opt
                for idx in np.random.choice(range(len(js_grp)), NUM_SAMPLES):
                    js = torch.as_tensor(
                        js_grp[str(idx)][()][: roll_cfg.max_traj_len],
                        device=roll_cfg.device,
                    )
                    if js.shape[0] == roll_cfg.max_traj_len:
                        demo_js.append(js)
            traj_data[traj] = demo_js

        x0 = []
        for traj_key, traj_demos in traj_data.items():
            x0.append(
                _eval_mmd_fk(roll_cfg, traj_key, traj_demos, demo_js=target_demo_js)
                + EPS
            )
        # x0 = softmax(np.reciprocal(x0))
        x0 = np.reciprocal(x0)
        x0 = x0 / sum(x0)  # less extreme than softmax
        l1_norm = lambda x: x / sum(x)
        init_values = [x0]
        init_values.extend([l1_norm(np.random.sample(x0.shape)) for _ in range(3)])

        # minimize: weights must sum to 1
        eq_cons = {
            "type": "eq",
            "fun": lambda x: np.sum(x) - 1,
            "jac": lambda x: np.ones(len(x)),
        }
        for init_v in init_values:
            res = minimize(
                _get_score,
                init_v,
                method="SLSQP",
                constraints=[eq_cons],
                jac="2-point",
                args=(roll_cfg, obs_hist_list, base_policies, target_demo_js),
                options={
                    "finite_diff_rel_step": 1,
                    "disp": True,
                },  # , "maxiter": OPT_STEPS},
                bounds=[(0, 1) for _ in range(len(base_policies))],
            )
            print(res)


# +traj=spiral_x models@_global_=gaussian_mlp ++ckpt_tag=gaussian ++model_type=gaussian
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    ocw = OptCompWeights(cfg)
    print(ocw.optimize_weights())


if __name__ == "__main__":
    main()
