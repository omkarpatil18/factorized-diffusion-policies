import os
import sys
import h5py
import torch
import pathlib
import time
import mujoco
import mujoco.viewer
import hydra
import numpy as np
from omegaconf import OmegaConf


sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from datagen.gen_primitives.diffik import DiffIK, InvalidIKException
from datagen.gen_primitives.traj_generator import Trajectory
from utils.misc import HOME, DATA_DIR, add_visual_capsule, set_seed
from policy_rollout.rollout import PolicyRollout
from mmd_fk import MMD_FK


CKPT_DIR = os.path.join(HOME, "src/compositional_robotics/training/results")
OmegaConf.register_new_resolver("eval", eval, replace=True)
mse_loss = torch.nn.MSELoss(reduction="mean")


class MujocoRollout(PolicyRollout):

    def __init__(self, roll_cfg: OmegaConf):
        super().__init__(roll_cfg)
        self.tg: Trajectory = hydra.utils.instantiate(roll_cfg.traj.generator)
        self.diffik = DiffIK(self.tg, sample_ori=roll_cfg.sample_ori, gui=False)
        # Structures for storing the rollout history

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
            if mj_viewer and self.rollout_itr > 1:
                add_visual_capsule(
                    mj_viewer.user_scn,
                    og_xpos,
                    xpos,
                    0.007,
                    np.array([0.0, 1.0, self.rollout_itr, 1.0]),
                )
                og_xpos = xpos
                mj_viewer.sync()

            self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
            self.obs_history[:, -1, :] = np.expand_dims(data.qpos.copy(), 0)

            # Run the simulation in real time
            time_until_next_step = diffik.dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

            # # Check for OOB termination
            # if not self.tg.oo_box_check(*data.site(diffik.site_id).xpos.copy()):
            #     # print("-- OOB termination --")
            #     return True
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

        # get the dataset for similar starting state
        ds_path = os.path.join(
            DATA_DIR,
            roll_cfg.datasets.folder,
            f"{roll_cfg.traj.generator.key.replace('_5_', '').replace('_15_', '').replace('_40_', '')}.h5",
        )
        demo_js = []
        with h5py.File(
            ds_path,
            "r",
        ) as f:
            print(f"+++ Using DS path: {ds_path}")
            js_grp = f["js"]
            np.random.seed(seed=42)  # deterministic randomness for opt
            for idx in range(len(js_grp)):
                js = torch.as_tensor(js_grp[str(idx)][()][: roll_cfg.max_traj_len])

                if js.shape[0] == roll_cfg.max_traj_len:
                    demo_js.append(js)

        # Rollout loop
        pred_actions = []
        for rollout_itr in range(num_rollouts):
            self.rollout_itr = rollout_itr
            mujoco.mj_resetDataKeyframe(model, data, 0)
            if mj_viewer:
                mujoco.mjv_defaultFreeCamera(model, mj_viewer.cam)
                mj_viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
            self.rollout_steps = 0
            try:
                data.qpos[diffik.actuator_ids] = demo_js[rollout_itr][0][
                    diffik.actuator_ids
                ]
                mujoco.mj_forward(model, data)
            except InvalidIKException:
                continue
            if rollout_itr == 3:
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mjv_defaultFreeCamera(model, mj_viewer.cam)
                mj_viewer.sync()
                pass
            if roll_cfg.obs_as_cond:
                self.obs_history = np.zeros((1, roll_cfg.n_obs_steps, roll_cfg.obs_dim))
                self.obs_history[:, :, :] = np.expand_dims(data.qpos.copy(), 0)
                while self.rollout_steps < roll_cfg.max_traj_len:
                    pred_action = self.get_model_pred(self.obs_history).squeeze(0)
                    oob = self.rollout_traj(pred_action, mj_viewer)
                    if oob:
                        break

            else:  # predicts the whole traj in one-go
                self.obs_history = np.tile(
                    data.qpos.copy(), (self.roll_cfg.n_obs_steps, 1)
                )
                self.obs_history = np.expand_dims(self.obs_history, 0)
                pred_action = self.get_model_pred(self.obs_history).squeeze(0)
                self.rollout_traj(pred_action, mj_viewer)
            pred_actions.append(pred_action)
            if rollout_itr == 0:
                pass

        # Calculate MMD-FK between predictions and the original distribution
        # self.eval_preds(pred_actions)
        mse_fk = MSE_FK(cfg=roll_cfg)
        print(
            mse_fk.dist(
                X=torch.stack(pred_actions).to(roll_cfg.device),
                Y=torch.stack(demo_js[:num_rollouts]).to(roll_cfg.device),
            )
        )

    def eval_preds(self, pred_actions):
        """Calculate the MMD-FK between the predicted actions and the original distribution"""
        roll_cfg = self.roll_cfg
        if roll_cfg.compose:
            for traj_key in roll_cfg.traj.base_trajs:
                mmd = eval_mmd_fk(roll_cfg, traj_key, pred_actions)
                print(f"MMD-FK for {traj_key}: {mmd}")
        else:
            traj_key = roll_cfg.traj.generator.key
            mmd = eval_mmd_fk(roll_cfg, traj_key, pred_actions)
            print(f"MMD-FK for {traj_key}: {mmd}")


def eval_mmd_fk(roll_cfg, traj_key, pred_actions, demo_js=None):
    if demo_js is None:
        ds_path = os.path.join(
            DATA_DIR,
            roll_cfg.datasets.folder,
            f"{traj_key.replace('_5_', '').replace('_15_', '').replace('_40_', '')}.h5",
        )
        demo_js = []
        with h5py.File(
            ds_path,
            "r",
        ) as f:
            print(f"+++ Using DS path: {ds_path}")
            js_grp = f["js"]
            np.random.seed(seed=42)  # deterministic randomness for opt
            for idx in np.random.choice(range(len(js_grp)), len(pred_actions)):
                js = torch.as_tensor(js_grp[str(idx)][()][: roll_cfg.max_traj_len])
                if js.shape[0] == roll_cfg.max_traj_len:
                    demo_js.append(js)
                else:
                    pass
    if isinstance(demo_js, list):
        demo_js = torch.stack(demo_js).to(roll_cfg.device)
    if isinstance(pred_actions, list):
        pred_actions = torch.stack(pred_actions)
    mmd_fk = MMD_FK(roll_cfg, fk=True)
    dist = mmd_fk.dist(pred_actions, demo_js)
    return dist.item()


class MSE_FK:
    """MSE-FK distance metric. fk=True calculates the distance in task space, fk=False in joint space."""

    def __init__(self, cfg, fk=True):
        super().__init__()
        self.fk = fk
        self.cfg = cfg

    def dist(self, X, Y):
        D = torch.vstack([X, Y])
        X_size = X.shape[0]

        if self.fk:
            diffik = DiffIK(None, sample_ori=True, gui=False)
            model = diffik.model
            data = diffik.data

            num_samples = D.shape[0]
            traj_len = D[0].shape[0]
            D_fk = torch.zeros(
                num_samples, traj_len, model.nbody, 3, device=self.cfg.device
            )
            for i in range(num_samples):
                Di = D[i]
                for j in range(traj_len):
                    data.qpos[:] = Di[j].cpu().numpy()
                    mujoco.mj_forward(model, data)
                    D_fk[i, j] = torch.as_tensor(
                        data.xpos.copy(), device=self.cfg.device
                    )
            D = D_fk

        X_fk = D[:X_size]
        Y_fk = D[X_size:]
        dist = mse_loss(X_fk, Y_fk)
        return dist.item()


# +traj=line_x models@_global_=gaussian_mlp ++ckpt_tag=gaussian ++model_type=gaussian
# +traj=spiral_x ++compose=true ++ckpt_tag=x ++comp_weights='[6.229e-02, 7.150e-02, 8.662e-01]'
# +traj=step_x ++compose=true ++comp_weights='[5.434e-01 , 7.981e-02 , 2.804e-02 , 5.644e-02 , 3.969e-02, 8.114e-02,  4.792e-02 , 8.181e-02 , 4.172e-02]'
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name="mujoco_rollout",
)
def main(cfg: OmegaConf):
    set_seed(seed=4566)
    OmegaConf.resolve(cfg)
    rollout = MujocoRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
