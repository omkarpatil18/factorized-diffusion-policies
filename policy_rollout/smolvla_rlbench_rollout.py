"""RLBench rollout code only works for obs history=1"""

import os
import sys
import copy
import pathlib
import torch
import hydra
import pickle
import cv2
import numpy as np
from os import listdir
from os.path import join, isfile
from einops import rearrange
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity, JointPosition
from rlbench.action_modes.gripper_action_modes import Discrete, GripperJointPosition
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.backend.utils import task_file_to_task_class

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import (
    DATA_DIR,
    HOME,
    set_seed,
    save_videos,
    get_max_traj_len,
    RLBENCH_CAMERA_NAMES,
    TASK_PROMPTS,
)

sys.path.append(f"{HOME}/src/lerobot/")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from models.vla.smol_vla import SmolVLAPolicy2 as SmolVlaPolicy

img_size = [96, 96]


class SmolVLARLBenchRollout:
    def __init__(self, roll_cfg):
        self.roll_cfg = roll_cfg
        self.cam_obs = {}  # stores camera obs
        self.rgb_obs = {}  # stores rgb obs

        # space for storing results
        self.OUTPUT_DIR = HydraConfig.get().runtime.output_dir
        set_seed(roll_cfg.seed)
        self.vla_policy = SmolVlaPolicy.from_pretrained(roll_cfg.model_path)
        self.vla_policy.eval()
        self.vla_policy.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.camera_names = roll_cfg.camera_names
        print(f">>> Rolling out with seed: {roll_cfg.seed}")

    def run(self):
        roll_cfg = self.roll_cfg
        OUTPUT_DIR = self.OUTPUT_DIR

        # setup the environment and rollout params
        obs_config = ObservationConfig()
        obs_config.set_all(True)
        obs_config.right_shoulder_camera.image_size = img_size
        obs_config.left_shoulder_camera.image_size = img_size
        obs_config.overhead_camera.image_size = img_size
        obs_config.wrist_camera.image_size = img_size
        obs_config.front_camera.image_size = img_size
        env = Environment(
            action_mode=MoveArmThenGripper(
                arm_action_mode=JointPosition(),
                # gripper_action_mode=GripperJointPosition(),
                gripper_action_mode=Discrete(),
            ),
            obs_config=obs_config,
            robot_setup="panda",
            headless=not roll_cfg.gui,
        )
        env.launch()
        task = env.get_task(task_file_to_task_class(roll_cfg.task_name))
        print(f"[.] Using cameras {self.camera_names}")
        env_max_reward = 1  # hardcoded as we don't do reward shaping
        episode_returns = []
        highest_rewards = []
        num_rollouts = roll_cfg.num_rollouts
        rollout_steps = roll_cfg.rollout_steps
        if roll_cfg.replay_ds > 0:
            demo_list, action_data = get_demos(roll_cfg)

        for rollout_id in range(num_rollouts):
            # reset env
            demo_obj = None
            if roll_cfg.replay_ds > 0:
                print(f"""Replaying scene {rollout_id} from collected demos >>>>>""")
                demo_obj = demo_list[rollout_id]
                _, obs = task.reset_to_demo(demo_obj)
            else:
                _, obs = task.reset(demo_obj)

            video_frames = []  # for visualization
            rewards = []
            terminate = False
            with torch.inference_mode():
                steps = 0
                # form input to the model: low_dim and cam
                rob_obs = []
                for key in roll_cfg.rob_obs_keys:
                    robs = np.expand_dims(obs.__dict__[key], 0)
                    if len(robs.shape) < 2:  # for gripper open
                        robs = np.expand_dims(robs, axis=0)
                    rob_obs.append(robs)

                cam_viz = self.init_visual_obs(obs=obs)
                video_frames.append(copy.deepcopy(cam_viz))

                # repeat for obs horizon and add batch dim
                low_dim_obs = np.expand_dims(np.concatenate(rob_obs, axis=1), 0)
                low_dim_obs = np.repeat(low_dim_obs, roll_cfg.n_obs_steps, axis=1)
                # loop over the environment
                self.vla_policy.reset()  # clears internal queues
                while steps < roll_cfg.max_traj_len and not terminate:
                    # get action from policy or demos
                    if roll_cfg.replay_ds > 1:
                        act_h = []
                        action_keys = action_data.keys()
                        for r in range(rollout_steps):
                            act_h.append([])
                            for key in action_keys:
                                act_h[-1].append(
                                    action_data[key][rollout_id][steps + r]
                                )
                            act_h[-1] = np.concatenate(act_h[-1], axis=0)
                    else:
                        act_h = (
                            self.get_model_pred(
                                rob_obs_history=low_dim_obs,
                                **self.cam_obs,
                                **self.rgb_obs,
                            )
                            .squeeze(0)
                            .cpu()
                            .numpy()
                        )

                    # rollout the action
                    for h in range(rollout_steps):
                        steps += 1
                        act = act_h[h]
                        # step the environment
                        obs, reward, terminate = task.step(act)

                        # for visualization
                        rewards.append(reward)

                        # update low dim obs input to the model
                        new_rob_obs = []
                        for key in roll_cfg.rob_obs_keys:
                            robs = np.expand_dims(obs.__dict__[key], 0)
                            if len(robs.shape) < 2:  # for gripper open
                                robs = np.expand_dims(robs, axis=0)
                            new_rob_obs.append(robs)
                        low_dim_obs = np.roll(low_dim_obs, shift=-1, axis=1)
                        low_dim_obs[:, -1, :] = np.concatenate(new_rob_obs, axis=1)

                        # update cam obs input to the model
                        cam_viz = self.update_visual_obs(obs=obs, rollout_step=h)
                        video_frames.append(copy.deepcopy(cam_viz))

            rewards = np.array(rewards)
            episode_return = np.sum(rewards[rewards != None])
            episode_returns.append(episode_return)
            episode_highest_reward = np.max(rewards)
            highest_rewards.append(episode_highest_reward)
            print(
                f"Rollout for {roll_cfg.task_name}: {rollout_id}\n{episode_return=}, {episode_highest_reward=}, {env_max_reward=}, Success: {episode_highest_reward==env_max_reward}"
            )
            if rollout_id % int(roll_cfg.rec_every) == 0:
                save_videos(
                    video=video_frames,
                    video_path=os.path.join(OUTPUT_DIR, f"rollout_{rollout_id}.mp4"),
                )

        success_rate = np.mean(np.array(highest_rewards) == env_max_reward)
        avg_return = np.mean(episode_returns)
        summary_str = f"Task: {roll_cfg.task_name}\nSuccess rate: {success_rate}\nAverage return: {avg_return}\n\n"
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

    def init_visual_obs(self, obs):
        """
        processes the obs object from rlbench to init cam_obs
        returns cam_viz for saving the rollout videos
        """
        cam_viz = {}
        for cam_name in RLBENCH_CAMERA_NAMES:
            cam_im = getattr(obs, cam_name)
            cam_im = cv2.cvtColor(cam_im, cv2.COLOR_RGB2BGR)
            cam_im = rearrange(cam_im, "h w c -> c h w")
            cam_viz["observation.images." + cam_name] = cam_im

        for cam in self.camera_names:
            cam_name = "observation.images." + cam
            im = cam_viz[cam_name]
            self.cam_obs[cam_name] = np.expand_dims(np.expand_dims(im / 255, 0), 0)
            self.cam_obs[cam_name] = np.repeat(
                self.cam_obs[cam_name], self.roll_cfg.n_obs_steps, axis=1
            )
        return cam_viz

    def update_visual_obs(self, obs, rollout_step):
        """
        processes the obs object from rlbench to update cam_obs
        returns cam_viz for saving the rollout videos
        """
        cam_viz = {}
        for cam_name in RLBENCH_CAMERA_NAMES:
            cam_im = getattr(obs, cam_name)
            cam_im = cv2.cvtColor(cam_im, cv2.COLOR_RGB2BGR)
            cam_im = rearrange(cam_im, "h w c -> c h w")
            cam_viz["observation.images." + cam_name] = cam_im

        if self.roll_cfg.rollout_steps - rollout_step <= self.roll_cfg.n_obs_steps:
            for cam in self.camera_names:
                cam_name = "observation.images." + cam
                im = cam_viz[cam_name]
                self.cam_obs[cam_name] = np.roll(
                    self.cam_obs[cam_name], shift=-1, axis=1
                )
                self.cam_obs[cam_name][0, -1, ...] = im / 255
        return cam_viz

    def get_model_pred(self, rob_obs_history, **kwargs):
        """Get the model prediction for the current state."""
        vla_policy = self.vla_policy
        with torch.no_grad():
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # Build observation dict and convert all numpy arrays to torch tensors on the target device
            # Use human-readable language prompt for the task
            raw_task = self.roll_cfg.task_name.replace("pc_", "")
            task_prompt = TASK_PROMPTS.get(
                raw_task, raw_task.replace("_", " ")
            )
            obs_dict = {
                "observation.state": rob_obs_history,
                "task": task_prompt,
                **kwargs,
            }
            for k, v in list(obs_dict.items()):
                if isinstance(v, np.ndarray):
                    # Force float32 (camera obs may become float64 after division by 255)
                    obs_dict[k] = torch.from_numpy(v).to(
                        device=device, dtype=torch.float32
                    )
                elif torch.is_tensor(v):
                    obs_dict[k] = v.to(device)
                else:
                    # Skip unsupported types silently (not expected here)
                    pass

            trajectory = torch.randn(
                size=(1, self.roll_cfg.n_action_steps, 32),  # latent dim assumed 32
                dtype=obs_dict["observation.state"].dtype,
                device=device,
            )
            result = vla_policy.predict_action_chunk(batch=obs_dict, noise=trajectory)
            pred_action = result[0]
        return pred_action


def get_demos(cfg) -> list:
    """Get the saved demos"""
    demo_list = []
    action_keys = list(cfg.action_keys)
    action_data = {key: [] for key in action_keys}  # store all data here

    task_folder = join(DATA_DIR, cfg.task_name)
    for dir in listdir(task_folder):  # variations
        eps_path = join(task_folder, dir, "episodes")
        for ep in listdir(eps_path):  # episodes
            ep_path = join(eps_path, ep)

            # read pkl file for low dim info
            with open(join(ep_path, "low_dim_obs.pkl"), "rb") as f:
                low_dim_obs = pickle.load(f)
                demo_list.append(low_dim_obs)
                for key in action_keys:
                    action_data[key].append([])
                for obs in low_dim_obs._observations:
                    for key in action_keys:
                        action_data[key][-1].append(obs.__dict__[key])
                for key in action_keys:
                    action_data[key][-1] = np.array(action_data[key][-1])
                    if len(action_data[key][-1].shape) < 2:
                        action_data[key][-1] = np.expand_dims(
                            action_data[key][-1], axis=1
                        )

    return demo_list, action_data


OmegaConf.register_new_resolver("get_max_traj_len", get_max_traj_len, replace=True)


# ++task_name=stack_wine ++model_path=/home/local/ASURITE/opatil3/src/compositional_robotics/smolvla_rlbench_train/pc_stack_wine_50_20250909_191645/checkpoints/040000/pretrained_model
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    set_seed(10042)
    OmegaConf.resolve(cfg)
    rollout = SmolVLARLBenchRollout(cfg)
    rollout.run()


if __name__ == "__main__":
    main()
