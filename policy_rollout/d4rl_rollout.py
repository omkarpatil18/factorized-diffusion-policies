import os
import sys
import re
import time
import numpy as np
import imageio
import pathlib
from copy import deepcopy
import json
import h5py
import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import (
    DATA_DIR,
    HOME,
    get_env_obs_dim,
    set_seed,
    get_rob_obs_dim,
    get_max_traj_len,
    stack_tensor_dict_list,
    get_rob_obs_mask,
)
from policy_rollout.rollout import PolicyRollout

# import required to register environments
import envs.d4rl.kitchen.kitchen_env
import envs.d4rl.adroit.adroit_env
import envs.d4rl.antmaze.antmaze_env
import gym


class D4RLRollout(PolicyRollout):
    def __init__(self, roll_cfg):
        super().__init__(roll_cfg)
        self.roll_cfg = roll_cfg
        set_seed(roll_cfg.seed)

        # space for storing results
        self.OUTPUT_DIR = HydraConfig.get().runtime.output_dir

        # define the environment
        env_name = roll_cfg.datasets.filepath
        if re.match(r"kitchen_(complete|partial|mixed)_", env_name):
            env_name = env_name.replace("v0", "v1").replace("_", "-")
        elif re.fullmatch(
            r"(door|pen|hammer|relocate)_(human|cloned|expert)", env_name
        ):
            env_name = env_name.replace("_", "-") + "-v1"
        elif re.match(r"antmaze", env_name):
            env_name = env_name.replace("_", "-")
        self.env_name = env_name
        self.env = gym.make(env_name)

        # maybe create video writer
        self.video_writer = None
        if roll_cfg.save_video:
            self.video_writer = imageio.get_writer(
                os.path.join(self.OUTPUT_DIR, "rollout_video.mp4"), fps=30
            )

    def run(self):
        roll_cfg = self.roll_cfg
        OUTPUT_DIR = self.OUTPUT_DIR

        # maybe open hdf5 to write rollouts
        write_dataset = not roll_cfg.gui  # don't collect data when viz
        if write_dataset:
            data_writer = h5py.File(os.path.join(OUTPUT_DIR, "results_ds.hdf5"), "w")
            data_grp = data_writer.create_group("data")

        # collect stats
        paths = []
        for i in range(roll_cfg.num_rollouts):
            traj_i = self.rollout(roll_cfg, roll_idx=i)
            print(f"rollout {i} done ...")
            paths.append(traj_i)

            if write_dataset:
                # store transitions
                ep_data_grp = data_grp.create_group("demo_{}".format(i))
                ep_data_grp.create_dataset("actions", data=np.array(traj_i["actions"]))
                ep_data_grp.create_dataset("rewards", data=np.array(traj_i["rewards"]))
                ep_data_grp.create_dataset("done", data=np.array(traj_i["done"]))
                ep_data_grp.attrs["num_samples"] = traj_i["actions"].shape[
                    0
                ]  # number of transitions in this episode

        if re.match(r"antmaze", self.env_name):
            success = eval_ant_success(paths)
        else:
            success = self.env.evaluate_success(paths)
        print(f"Success %: {success}")

        if self.video_writer:
            self.video_writer.close()

        if write_dataset:
            data_writer.create_dataset("success", data=str(success))
            data_writer.close()
            print("Wrote dataset trajectories to {}".format(OUTPUT_DIR))

    # modified from robomimic
    def rollout(self, roll_cfg, roll_idx):
        """
        Helper function to carry out rollouts. Supports on-screen rendering, off-screen rendering to a video,
        and returns the rollout trajectory.

        Returns:
            stats (dict): some statistics for the rollout - such as return, horizon, and task success
            traj (dict): dictionary that corresponds to the rollout trajectory
        """

        obs = self.env.reset()
        video_count = 0  # video frame counter
        total_reward = 0.0

        # keep track
        observations = []
        actions = []
        rewards = []
        env_infos = []

        self.roll_success = False  # to control the rollout flow

        # set the observation
        self.obs_history = np.zeros(
            (
                1,
                roll_cfg.n_obs_steps,
                get_rob_obs_dim(roll_cfg.task_name)
                + get_env_obs_dim(roll_cfg.task_name),
            )
        )
        self.obs_history[:, :, :] = np.expand_dims(np.expand_dims(obs, 0), 0)
        rollout_steps = roll_cfg.rollout_steps
        steps = 0  # count the num of action steps
        while steps < roll_cfg.max_traj_len and not self.roll_success:
            # get action from policy
            if re.match(r"antmaze", roll_cfg.task_name):
                if roll_cfg.mm:
                    obs = {
                        "rob_obs_history": self.obs_history[
                            :, :, get_rob_obs_mask(roll_cfg.task_name)
                        ]
                    }
                else:
                    obs = {
                        "rob_obs_history": self.obs_history[
                            :, :, get_rob_obs_mask(roll_cfg.task_name)
                        ],
                        "env_obs_history": self.obs_history[
                            :, :, ~get_rob_obs_mask(roll_cfg.task_name)
                        ],
                    }
            else:
                if roll_cfg.mm:
                    obs = {
                        "rob_obs_history": self.obs_history[
                            :, :, : get_rob_obs_dim(roll_cfg.task_name)
                        ]
                    }
                else:
                    obs = {
                        "rob_obs_history": self.obs_history[
                            :, :, : get_rob_obs_dim(roll_cfg.task_name)
                        ],
                        "env_obs_history": self.obs_history[
                            :, :, get_rob_obs_dim(roll_cfg.task_name) :
                        ],
                    }
            act_h = self.get_model_pred(**obs).squeeze(0)

            for h in range(rollout_steps):
                act = act_h[h].cpu().numpy()
                # play action
                next_obs, r, done, env_info = self.env.step(act)
                total_reward += r

                # update for next iter
                obs = deepcopy(next_obs)
                self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
                self.obs_history[:, -1, :] = np.expand_dims(np.expand_dims(obs, 0), 0)

                # visualization
                if roll_cfg.gui:
                    self.env.render_human()
                if self.video_writer is not None and roll_idx % 10 == 0:
                    if video_count % roll_cfg.video_skip == 0:
                        video_img = self.env.render_rgb()
                        self.video_writer.append_data(video_img)
                    video_count += 1

                # collect transition
                observations.append(next_obs)
                actions.append(act)
                rewards.append(r)
                env_infos.append(env_info)

                # break if done or if success
                steps += 1
                # if done:
                #     self.roll_success = True
                #     break

        return dict(
            observations=np.array(observations),
            actions=np.array(actions),
            rewards=np.array(rewards),
            env_infos=stack_tensor_dict_list(env_infos),
            done=done,
        )


def eval_ant_success(paths, levels: list = [1, 25]):
    num_levels = len(levels)
    num_success_at_levels = [0] * num_levels
    num_paths = len(paths)
    for path in paths:
        for i in range(num_levels):
            if np.sum(path["rewards"]) > levels[i]:
                num_success_at_levels[i] += 1

    success_percentage_levels = [
        num_success * 100.0 / num_paths for num_success in num_success_at_levels
    ]
    return {
        f"success_percentage_{levels[i]}": success_percentage_levels[i]
        for i in range(num_levels)
    }


OmegaConf.register_new_resolver("get_max_traj_len", get_max_traj_len, replace=True)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    rollout = D4RLRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()

# ++ckpt_tag=vgna1 ++datasets.filepath='door_human' ++models@_global_=guided_dit
# ++ckpt_tag=vx1 ++datasets.filepath='door_human'
