import os
import sys
import numpy as np
import imageio
import pathlib
from copy import deepcopy
import torch
import time
import json
import h5py
import mujoco
import mujoco.viewer
import hydra
import numpy as np
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME
from policy_rollout.rollout import PolicyRollout

# handle external dependencies
sys.path.append(
    os.path.join(HOME, "src/relay-policy-learning/adept_envs")
)  # for adept_envs
import adept_envs
import gym
import d4rl  # Import required to register environments, you may need to also import the submodule

sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
import robomimic.utils.tensor_utils as TensorUtils


class KitchenRollout(PolicyRollout):
    def __init__(self, roll_cfg):
        super().__init__(roll_cfg)
        self.roll_cfg = roll_cfg

        # space for storing results
        self.OUTPUT_DIR = HydraConfig.get().runtime.output_dir

        # define the environment
        self.env = gym.make("kitchen_relax-v1")

        # maybe create video writer
        self.video_writer = None
        if not roll_cfg.gui:
            self.video_writer = imageio.get_writer(
                os.path.join(self.OUTPUT_DIR, "rollout_video"), fps=30
            )

    def run(self):
        roll_cfg = self.roll_cfg
        OUTPUT_DIR = self.OUTPUT_DIR

        # maybe open hdf5 to write rollouts
        write_dataset = not roll_cfg.gui  # don't collect data when viz
        if write_dataset:
            data_writer = h5py.File(os.path.join(OUTPUT_DIR, "results_ds.hdf5"), "w")
            data_grp = data_writer.create_group("data")
            total_samples = 0

        # collect stats
        rollout_stats = []
        for i in range(roll_cfg.num_rollouts):
            traj = self.rollout(roll_cfg)
            success_rate = evaluate_success(traj["env_infos"])
            rollout_stats.append(success_rate)

            if write_dataset:
                # store transitions
                ep_data_grp = data_grp.create_group("demo_{}".format(i))
                ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
                ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
                ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
                ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))
                ep_data_grp.create_dataset(
                    "env_infos", data=np.array(traj["env_infos"])
                )
                ep_data_grp.attrs["num_samples"] = traj["actions"].shape[
                    0
                ]  # number of transitions in this episode
                ep_data_grp.attrs["success_rate"] = success_rate
                total_samples += traj["actions"].shape[0]

        print(f"Average success rate: {np.mean(rollout_stats)}")
        if not roll_cfg.gui:
            self.video_writer.close()

        if write_dataset:
            # global metadata
            data_grp.attrs["total"] = total_samples
            data_grp.attrs["env_args"] = json.dumps(
                self.env.serialize(), indent=4
            )  # environment info
            data_writer.close()
            print("Wrote dataset trajectories to {}".format(OUTPUT_DIR))

    # modified from robomimic
    def rollout(self, roll_cfg):
        """
        Helper function to carry out rollouts. Supports on-screen rendering, off-screen rendering to a video,
        and returns the rollout trajectory.

        Returns:
            stats (dict): some statistics for the rollout - such as return, horizon, and task success
            traj (dict): dictionary that corresponds to the rollout trajectory
        """

        obs = self.env.reset()
        state_vect = self.env.sim.get_state()

        video_count = 0  # video frame counter
        total_reward = 0.0
        traj = dict(
            actions=[],
            rewards=[],
            dones=[],
            states=[],
            env_infos=[],
            initial_state_vect=state_vect,
        )
        traj.update(dict(obs=[], next_obs=[]))
        self.roll_success = False  # to control the rollout flow

        # set the observation
        self.obs_history = np.zeros((1, roll_cfg.n_obs_steps, roll_cfg.obs_dim))
        self.obs_history[:, :, :] = np.expand_dims(np.expand_dims(obs, 0), 0)
        steps = 0  # count the num of action steps
        while steps < roll_cfg.max_traj_len and not self.roll_success:
            # get action from policy
            act_h = self.get_model_pred(self.obs_history).squeeze(0)
            action_horizon = act_h.shape[0]
            for h in range(action_horizon):
                act = act_h[h].cpu().numpy()
                # play action
                next_obs, r, done, env_info = self.env.step(act)
                total_reward += r

                # visualization
                if roll_cfg.gui:
                    self.env.render(mode="human")
                    if self.video_writer is not None:
                        if video_count % roll_cfg.video_skip == 0:
                            video_img = []
                            for cam_name in self.render_image_names:
                                video_img.append(
                                    self.env.render(
                                        mode="rgb_array",
                                        height=512,
                                        width=512,
                                        camera_name=cam_name,
                                    )
                                )
                            video_img = np.concatenate(
                                video_img, axis=1
                            )  # concatenate horizontally
                            self.video_writer.append_data(video_img)
                        video_count += 1

                # collect transition
                traj["actions"].append(act)
                traj["rewards"].append(r)
                traj["dones"].append(done)
                traj["states"].append(state_vect)
                traj["env_infos"].append(env_info)

                # break if done or if success
                steps += 1
                if done:
                    self.roll_success = True
                    break

            # update for next iter
            obs = deepcopy(next_obs)
            state_vect = self.env.sim.get_state()
            self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
            self.obs_history[:, -1, :] = np.expand_dims(np.expand_dims(obs, 0), 0)

        # list to numpy array
        for k in traj:
            if k == "initial_state_vect":
                continue
            if isinstance(traj[k], dict):
                for kp in traj[k]:
                    traj[k][kp] = np.array(traj[k][kp])
            else:
                traj[k] = np.array(traj[k])

        return traj


def evaluate_success(env_infos):
    # score
    mean_score_per_rollout = np.zeros(shape=len(env_infos))
    for idx, path in enumerate(env_infos):
        mean_score_per_rollout[idx] = np.mean(path["score"])
    mean_score = np.mean(mean_score_per_rollout)

    # success percentage
    num_success = 0
    num_paths = len(env_infos)
    for path in env_infos:
        num_success += bool(path["rewards"]["bonus"][-1])
    success_percentage = num_success * 100.0 / num_paths

    # fuse results
    return np.sign(mean_score) * (1e6 * round(success_percentage, 2) + abs(mean_score))


# traj, obs_as_cond, compose, num_rollouts, ckpt_tag, gui
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    rollout = KitchenRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
