import os
import sys
import h5py
import numpy as np
import imageio

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME

# Handle external imports
sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
from robomimic.scripts.playback_dataset import (
    playback_trajectory_with_env,
    DEFAULT_CAMERAS,
)
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils


# code modified from robomimic
def playback_dataset(dataset_path, write_video=True, cap_n=None):
    # We fill in the automatic values
    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset_path)
    env_type = EnvUtils.get_env_type(env_meta=env_meta)
    render_image_names = DEFAULT_CAMERAS[env_type]

    dummy_spec = dict(
        obs=dict(
            low_dim=["robot0_eef_pos"],
            rgb=[],
        ),
    )
    ObsUtils.initialize_obs_utils_with_obs_specs(obs_modality_specs=dummy_spec)

    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset_path)
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=not write_video, render_offscreen=write_video
    )

    # some operations for playback are robosuite-specific, so determine if this environment is a robosuite env
    is_robosuite_env = EnvUtils.is_robosuite_env(env_meta)

    f = h5py.File(dataset_path, "r")

    demos = list(f["data"].keys())
    inds = np.argsort([int(elem[5:]) for elem in demos])
    demos = [demos[i] for i in inds]

    # maybe reduce the number of demonstrations to playback
    if cap_n is not None:
        demos = demos[:cap_n]

    for ind in range(10):
        ep = demos[ind]
        print("Playing back episode: {}".format(ep))

        # prepare initial state to reload from
        states = f["data/{}/states".format(ep)][()]
        initial_state = dict(states=states[0])
        if is_robosuite_env:
            initial_state["model"] = f["data/{}".format(ep)].attrs["model_file"]

        actions = None

        # maybe dump video
        video_writer = None
        if write_video:
            video_writer = imageio.get_writer(
                os.path.join(
                    HOME,
                    "src",
                    "compositional_robotics",
                    "envs",
                    "robomimic",
                    "outputs",
                    f"playback_dataset_{ind}.mp4",
                ),
                fps=20,
            )

        playback_trajectory_with_env(
            env=env,
            initial_state=initial_state,
            states=states,
            actions=actions,
            render=not video_writer,
            video_writer=video_writer,
            video_skip=5,
            camera_names=render_image_names,
            first=False,
        )

    f.close()
    if write_video:
        video_writer.close()


if __name__ == "__main__":
    playback_dataset(
        # dataset_path=f"{DATA_DIR}/robomimic/lift_low_dim.hdf5",
        # dataset_path=f"{DATA_DIR}/robomimic/can_img.hdf5",
        dataset_path=f"{DATA_DIR}robomimic/can_low_dim.hdf5",
        # dataset_path=f"{DATA_DIR}/robomimic/square_low_dim.hdf5",
        # dataset_path=f"{DATA_DIR}/robomimic/toolhang_low_dim.hdf5",
        # write_video=True,
        # cap_n=4,
    )
