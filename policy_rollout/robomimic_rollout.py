import os
import sys
import numpy as np
import imageio
import pathlib
from copy import deepcopy
import json
import h5py
import hydra
import numpy as np
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import (
    DATA_DIR,
    HOME,
    get_env_obs_dim,
    set_seed,
    get_rob_obs_dim,
    get_max_traj_len,
)
from policy_rollout.rollout import PolicyRollout

# Handle external imports
sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
sys.path.append(os.path.join(HOME, "src/robosuite"))  # for robomimic

import robomimic
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.tensor_utils as TensorUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.scripts.playback_dataset import DEFAULT_CAMERAS
import robosuite
import robosuite.utils.camera_utils as CU
from robosuite.controllers import load_controller_config


class RobomimicRollout(PolicyRollout):
    def __init__(self, roll_cfg):
        super().__init__(roll_cfg)
        self.roll_cfg = roll_cfg
        set_seed(roll_cfg.seed)

        # space for storing results
        self.OUTPUT_DIR = HydraConfig.get().runtime.output_dir

        # define the environment
        dataset_path = os.path.join(
            DATA_DIR, roll_cfg.datasets.folder, f"{roll_cfg.datasets.filepath}.hdf5"
        )
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset_path)
        env_type = EnvUtils.get_env_type(env_meta=env_meta)
        self.env = EnvUtils.create_env_from_metadata(
            env_meta=env_meta, render=roll_cfg.gui, render_offscreen=not roll_cfg.gui
        )

        # self.env = robosuite.make(
        #     "Lift",
        #     robots=["Panda"],
        #     controller_configs=load_controller_config(default_controller="OSC_POSE"),
        #     has_renderer=roll_cfg.gui,    
        #     has_offscreen_renderer=not roll_cfg.gui,
        #     ignore_done=True,
        #     use_camera_obs=False,
        #     reward_shaping=False,
        #     control_freq=20,
        # )
        dummy_spec = dict(
            obs=dict(
                low_dim=["robot0_eef_pos"],
                rgb=[],
            ),
        )
        ObsUtils.initialize_obs_utils_with_obs_specs(obs_modality_specs=dummy_spec)
        self.render_image_names = DEFAULT_CAMERAS[env_type]

        # maybe create video writer
        self.video_writer = None
        if roll_cfg.save_video:
            self.video_writer = imageio.get_writer(
                os.path.join(self.OUTPUT_DIR, "rollout_video.mp4"), fps=20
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
            stats, traj = self.rollout(roll_cfg, roll_idx=i)
            print(f"rollout {i} done! ...")
            rollout_stats.append(stats)

            if write_dataset:
                # store transitions
                ep_data_grp = data_grp.create_group("demo_{}".format(i))
                ep_data_grp.create_dataset("actions", data=np.array(traj["actions"]))
                ep_data_grp.create_dataset("states", data=np.array(traj["states"]))
                ep_data_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
                ep_data_grp.create_dataset("dones", data=np.array(traj["dones"]))

                # episode metadata
                if "model" in traj["initial_state_dict"]:
                    ep_data_grp.attrs["model_file"] = traj["initial_state_dict"][
                        "model"
                    ]  # model xml for this episode
                ep_data_grp.attrs["num_samples"] = traj["actions"].shape[
                    0
                ]  # number of transitions in this episode
                total_samples += traj["actions"].shape[0]

        rollout_stats = TensorUtils.list_of_flat_dict_to_dict_of_list(rollout_stats)
        avg_rollout_stats = {k: np.mean(rollout_stats[k]) for k in rollout_stats}
        avg_rollout_stats["Num_Success"] = np.sum(rollout_stats["Success_Rate"])
        print("Average Rollout Stats")
        print(json.dumps(avg_rollout_stats, indent=4))

        if self.video_writer:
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
    def rollout(self, roll_cfg, roll_idx):
        """
        Helper function to carry out rollouts. Supports on-screen rendering, off-screen rendering to a video,
        and returns the rollout trajectory.

        Returns:
            stats (dict): some statistics for the rollout - such as return, horizon, and task success
            traj (dict): dictionary that corresponds to the rollout trajectory
        """

        obs = self.env.reset()
        state_dict = self.env.get_state()
        obs = self.env.reset_to(
            state_dict
        )  # hack that is necessary for robosuite tasks for deterministic action playback

        video_count = 0  # video frame counter
        total_reward = 0.0
        traj = dict(
            actions=[], rewards=[], dones=[], states=[], initial_state_dict=state_dict
        )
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
        input_obs = np.concatenate(
            [
                np.expand_dims(obs[key], 0)
                for key in roll_cfg.datasets.rob_obs_keys
                + roll_cfg.datasets.env_obs_keys
            ],
            axis=1,
        )
        self.obs_history[:, :, :] = np.expand_dims(input_obs, 0)
        rollout_steps = roll_cfg.rollout_steps
        try:
            steps = 0  # count the num of action steps
            while steps < roll_cfg.max_traj_len and not self.roll_success:
                # get action from policy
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

                # action_horizon = act_h.shape[0]
                for h in range(rollout_steps):
                    act = act_h[h].cpu().numpy()
                    # play action
                    next_obs, r, done, _ = self.env.step(act)

                    # compute reward
                    total_reward += r
                    success = self.env.is_success()["task"]

                    # update for next iter
                    obs = deepcopy(next_obs)
                    state_dict = self.env.get_state()
                    self.obs_history = np.roll(self.obs_history, shift=-1, axis=1)
                    input_obs = np.concatenate(
                        [
                            np.expand_dims(obs[key], 0)
                            for key in roll_cfg.datasets.rob_obs_keys
                            + roll_cfg.datasets.env_obs_keys
                        ],
                        axis=1,
                    )
                    self.obs_history[:, -1, :] = np.expand_dims(input_obs, 0)

                    # visualization
                    if roll_cfg.gui:
                        self.env.render(
                            mode="human", camera_name=self.render_image_names[0]
                        )
                    if self.video_writer is not None and roll_idx % 5 == 0:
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
                    traj["states"].append(state_dict["states"])

                    # break if done or if success
                    steps += 1
                    if done or success:
                        self.roll_success = True
                        break

        except self.env.rollout_exceptions as e:
            print("WARNING: got rollout exception {}".format(e))
        stats = dict(
            Return=total_reward, Horizon=(steps + 1), Success_Rate=float(success)
        )

        # list to numpy array
        for k in traj:
            if k == "initial_state_dict":
                continue
            if isinstance(traj[k], dict):
                for kp in traj[k]:
                    traj[k][kp] = np.array(traj[k][kp])
            else:
                traj[k] = np.array(traj[k])

        return stats, traj


OmegaConf.register_new_resolver("get_max_traj_len", get_max_traj_len, replace=True)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    rollout = RobomimicRollout(cfg)
    rollout.run()


# conda activate comp_robotics; CUDA_VISIBLE_DEVICES=0; python policy_rollout/robomimic_rollout.py ++ckpt_tag=dit_5_vf1 ++compose=true ++datasets.filepath='lift_low_dim' ++mm_bb
# conda activate comp_robotics; CUDA_VISIBLE_DEVICES=0 python policy_rollout/rbmc_img_rollout.py --multirun ++seed=10042,100142,1001542 models@_global_=gdn_dit ++datasets.filepath='lift_img' ++ckpt_tag=dit_100_gm3kod1
if __name__ == "__main__":
    main()

# CUDA_VISIBLE_DEVICES=0 python policy_rollout/robomimic_rollout.py --multirun ++seed=10042,100142,1001542 ++ckpt_tag=dit_100_gmodlin models@_global_=gdn_dit_linear ++datasets.filepath='square_low_dim'