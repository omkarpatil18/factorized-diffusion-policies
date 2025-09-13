import os
import sys
import time
import h5py
import numpy as np
import pathlib
import hydra
import numpy as np
from omegaconf import OmegaConf
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from envs.real_robot.bullet_robot_env import BulletRobotEnv
from utils.misc import HOME, set_seed
from policy_rollout.rollout import PolicyRollout

# Handle external imports
sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
sys.path.append(os.path.join(HOME, "src/robosuite"))  # for robomimic


class RRMMRollout(PolicyRollout):
    """Deterministic rollout for MM trained on real robot data"""

    def __init__(self, roll_cfg):
        super().__init__(roll_cfg)
        self.roll_cfg = roll_cfg
        set_seed(roll_cfg.seed)

        self.sim_handle = BulletRobotEnv(gui=True)
        urdf_path = "/home/local/ASUAD/opatil3/src/compositional_robotics/envs/real_robot/franka_panda/panda.urdf"
        self.rid = self.sim_handle.load_robot(urdf_path)

    def run(self):
        roll_cfg = self.roll_cfg

        h5_path = Path(
            f"{HOME}datasets/compositional_robotics/real_robot/{self.roll_cfg.datasets.filepath}.h5"
        )
        with h5py.File(h5_path, "r") as f:
            for ep_key in f["data"].keys():  # e.g. data_0, data_1, ...
                ep_group = f["data"][ep_key]

                if "joint_states" in ep_group:
                    joint_seq = ep_group["joint_states"][()]  # shape [T, num_joints]
                    self.rollout(roll_cfg, start_js=joint_seq[0, 0, :])
                    print(f"rollout {ep_key} done! ...")

    # modified from robomimic
    def rollout(self, roll_cfg, start_js):
        """
        Helper function to carry out rollouts. Supports on-screen rendering only
        """
        # set the observation
        self.obs_history = np.zeros((1, roll_cfg.n_obs_steps, 9))
        self.obs_history[:, :, :] = np.expand_dims(start_js, 0)
        self.sim_handle.marionette_robot(rid=self.rid, joint_state=start_js)
        rollout_steps = roll_cfg.rollout_steps
        try:
            steps = 0  # count the num of action steps
            while steps < roll_cfg.max_traj_len:
                # get action from policy
                obs = {"rob_obs_history": self.obs_history}
                act_h = self.get_model_pred(**obs).squeeze(0)

                # action_horizon = act_h.shape[0]
                for h in range(rollout_steps):
                    steps += 1
                    act = act_h[h].cpu().numpy()
                    # play action
                    self.sim_handle.marionette_robot(rid=self.rid, joint_state=act)
                    time.sleep(0.01)

                    self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
                    self.obs_history[:, -1, :] = np.expand_dims(act, 0)

        except self.env.rollout_exceptions as e:
            print("WARNING: got rollout exception {}".format(e))


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    rollout = RRMMRollout(cfg)
    rollout.run()


# ++ckpt_tag=mma1_block_pick ++mm=true ++datasets.filepath=block_pick
if __name__ == "__main__":
    main()
