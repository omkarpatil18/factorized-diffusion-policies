"""RLBench rollout code only works for obs history=1"""

import cv2
import os
import sys
import copy
import pathlib
import torch
import hydra
import numpy as np
from einops import rearrange
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity, JointPosition
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.backend.utils import task_file_to_task_class

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME, CAMERA_NAMES, set_seed, save_videos
from policy_rollout.rollout import PolicyRollout


class RLBenchRollout(PolicyRollout):
    def __init__(self, roll_cfg):
        super().__init__(roll_cfg)
        self.roll_cfg = roll_cfg

        # space for storing results
        self.OUTPUT_DIR = HydraConfig.get().runtime.output_dir

    def run(self):
        roll_cfg = self.roll_cfg
        OUTPUT_DIR = self.OUTPUT_DIR
        env = Environment(
            action_mode=MoveArmThenGripper(
                arm_action_mode=JointPosition(), gripper_action_mode=Discrete()
            ),
            obs_config=ObservationConfig(),
            robot_setup="panda",
            headless=not roll_cfg.gui,
        )
        env.launch()

        task = env.get_task(task_file_to_task_class(roll_cfg.datasets.filepath))
        env_max_reward = 1  # Hardcoded as we don't do reward shaping
        episode_returns = []
        highest_rewards = []
        num_rollouts = roll_cfg.num_rollouts

        for rollout_id in range(num_rollouts):
            # reset env
            _, obs = task.reset()

            video_frames = []  # for visualization
            rewards = []
            terminate = False
            with torch.inference_mode():
                steps = 0  # count the num of action steps
                while steps < roll_cfg.max_traj_len and not terminate:
                    # form input to the model
                    rob_obs = []
                    for key in roll_cfg.datasets.rob_obs_keys:
                        robs = np.expand_dims(obs.__dict__[key], 0)
                        if len(robs.shape) < 2:  # for gripper open
                            robs = np.expand_dims(robs, axis=0)
                        rob_obs.append(robs)

                    cam_obs = get_cam_obs(obs=obs, camera_names=CAMERA_NAMES)
                    video_frames.append(copy.deepcopy(cam_obs))

                    # add batch dim
                    low_dim_obs = np.expand_dims(np.concatenate(rob_obs, axis=1), 0)
                    for cam, im in cam_obs.items():
                        cam_obs[cam] = np.expand_dims(np.expand_dims(im, 0), 0)

                    # get action from policy
                    act_h = self.get_model_pred(
                        rob_obs_history=low_dim_obs, **cam_obs
                    ).squeeze(0)
                    # action_horizon = act_h.shape[0]
                    for h in range(roll_cfg.rollout_steps):
                        steps += 1
                        act = act_h[h].cpu().numpy()
                        # step the environment
                        obs, reward, terminate = task.step(act)

                        # for visualization
                        rewards.append(reward)

            rewards = np.array(rewards)
            episode_return = np.sum(rewards[rewards != None])
            episode_returns.append(episode_return)
            episode_highest_reward = np.max(rewards)
            highest_rewards.append(episode_highest_reward)
            print(
                f"Rollout for {roll_cfg.datasets.filepath}: {rollout_id}\n{episode_return=}, {episode_highest_reward=}, {env_max_reward=}, Success: {episode_highest_reward==env_max_reward}"
            )
            if roll_cfg.rec_video:
                save_videos(
                    video=video_frames,
                    video_path=os.path.join(OUTPUT_DIR, f"rollout_{rollout_id}.mp4"),
                )

        success_rate = np.mean(np.array(highest_rewards) == env_max_reward)
        avg_return = np.mean(episode_returns)
        summary_str = f"Task: {roll_cfg.datasets.filepath}\nSuccess rate: {success_rate}\nAverage return: {avg_return}\n\n"
        for r in range(env_max_reward + 1):
            more_or_equal_r = (np.array(highest_rewards) >= r).sum()
            more_or_equal_r_rate = more_or_equal_r / num_rollouts
            summary_str += f"Reward >= {r}: {more_or_equal_r}/{num_rollouts} = {more_or_equal_r_rate*100}%\n"

        print(summary_str)

        # save success rate to txt
        with open(os.path.join(OUTPUT_DIR, "results.txt"), "w") as f:
            f.write(str(roll_cfg))
            f.write(summary_str)
            f.write(repr(episode_returns))
            f.write("\n\n")
            f.write(repr(highest_rewards))
        env.shutdown()


def get_cam_obs(obs, camera_names):
    cam_obs = {}
    for cam_name in camera_names:
        cam_im = getattr(obs, cam_name)
        cam_im = cv2.cvtColor(cam_im, cv2.COLOR_RGB2BGR)
        cam_im = rearrange(cam_im, "h w c -> c h w")
        cam_obs["cam_obs_" + cam_name] = cam_im
    return cam_obs


# ++ckpt_tag=dit ++datasets.filepath=open_box
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    set_seed(100042)
    OmegaConf.resolve(cfg)
    rollout = RLBenchRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
