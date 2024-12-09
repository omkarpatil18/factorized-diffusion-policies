import os
import cv2
import random
import torch
import numpy as np
from typing import Optional, Callable, Any
import copy
import json
import numbers
import mujoco

# HOME = "/home/local/ASUAD/opatil3/"
# DATA_DIR = os.path.join(HOME, "datasets/compositional_robotics")
HOME = "/home/local/ASURITE/opatil3/"
DATA_DIR = "/media/scratch2/omkar/datasets/compositional_robotics"

CAMERA_NAMES = [
    "front_rgb",
    "right_shoulder_rgb",
    "left_shoulder_rgb",
    "overhead_rgb",
    "wrist_rgb",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    # print(f"Random seed set as {seed}")


def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def get_model_ckpt(directory=None, ckpt_name=None, ckpt_tag=None, return_all=False):
    """Recursively search for a model ckpt in a directory and its subdirectories."""
    assert os.path.isdir(directory)
    paths = []
    for root, dirnames, filenames in os.walk(directory):
        for filename in filenames:
            abs_path = os.path.join(root, filename)
            if ckpt_name in os.path.join(root, abs_path):
                sat = True
                for tag in ckpt_tag:
                    if tag not in abs_path:
                        sat = False
                if sat:
                    if return_all:
                        paths.append((root, abs_path))
                    else:
                        return root, abs_path
    return paths


# env obs dim
def get_env_obs_dim(filepath):
    if filepath == "can_low_dim":
        return 14
    if filepath == "square_low_dim":
        return 14
    if filepath == "lift_low_dim":
        return 10
    if filepath == "toolhang_low_dim":
        return 44
    return 0


# number of cameras
def get_num_cameras():
    return len(CAMERA_NAMES)


def add_visual_capsule(scene, point1, point2, radius, rgba):
    """Adds one capsule to an mjvScene."""

    # max geom set to 20k
    if scene.ngeom >= scene.maxgeom:
        return

    scene.ngeom += 1  # increment ngeom
    # initialise a new capsule, add it to the model using mjv_makeConnector
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom - 1],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.zeros(9),
        rgba.astype(np.float32),
    )
    mujoco.mjv_makeConnector(
        scene.geoms[scene.ngeom - 1],
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        radius,
        point1[0],
        point1[1],
        point1[2],
        point2[0],
        point2[1],
        point2[2],
    )


class JsonLogger:
    def __init__(
        self, path: str, filter_fn: Optional[Callable[[str, Any], bool]] = None
    ):
        if filter_fn is None:
            filter_fn = lambda k, v: isinstance(v, numbers.Number)

        # default to append mode
        self.path = path
        self.filter_fn = filter_fn
        self.file = None
        self.last_log = None

    def start(self):
        # use line buffering
        try:
            self.file = file = open(self.path, "r+", buffering=1)
        except FileNotFoundError:
            self.file = file = open(self.path, "w+", buffering=1)

        # Move the pointer (similar to a cursor in a text editor) to the end of the file
        pos = file.seek(0, os.SEEK_END)

        # Read each character in the file one at a time from the last
        # character going backwards, searching for a newline character
        # If we find a new line, exit the search
        while pos > 0 and file.read(1) != "\n":
            pos -= 1
            file.seek(pos, os.SEEK_SET)
        # now the file pointer is at one past the last '\n'
        # and pos is at the last '\n'.
        last_line_end = file.tell()

        # find the start of second last line
        pos = max(0, pos - 1)
        file.seek(pos, os.SEEK_SET)
        while pos > 0 and file.read(1) != "\n":
            pos -= 1
            file.seek(pos, os.SEEK_SET)
        # now the file pointer is at one past the second last '\n'
        last_line_start = file.tell()

        if last_line_start < last_line_end:
            # has last line of json
            last_line = file.readline()
            self.last_log = json.loads(last_line)

        # remove the last incomplete line
        file.seek(last_line_end)
        file.truncate()

    def stop(self):
        self.file.close()
        self.file = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def log(self, data: dict):
        filtered_data = dict(filter(lambda x: self.filter_fn(*x), data.items()))
        # save current as last log
        self.last_log = filtered_data
        for k, v in filtered_data.items():
            if isinstance(v, numbers.Integral):
                filtered_data[k] = int(v)
            elif isinstance(v, numbers.Number):
                filtered_data[k] = float(v)
        buf = json.dumps(filtered_data)
        # ensure one line per json
        buf = buf.replace("\n", "") + "\n"
        self.file.write(buf)

    def get_last_log(self):
        return copy.deepcopy(self.last_log)


def save_videos(video, dt=0.02, video_path=None):
    """
    Save videos of rollouts
    video: list
        Torch tensor of images [num_cam, depth, height, width]
    """
    if isinstance(video, list):
        cam_names = list(video[0].keys())
        _, h, w = video[0][cam_names[0]].shape
        w = w * len(cam_names)
        fps = int(1 / dt)
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for ts, image_dict in enumerate(video):
            images = []
            for cam_name in cam_names:
                image = image_dict[cam_name]
                image = image[:, :, [2, 1, 0]]  # swap B and R channel
                images.append(image)
            images = np.concatenate(images, axis=1)
            out.write(images)
        out.release()
        print(f"Saved video to: {video_path}")
    elif isinstance(video, dict):
        cam_names = list(video.keys())
        all_cam_videos = []
        for cam_name in cam_names:
            all_cam_videos.append(video[cam_name])
        all_cam_videos = np.concatenate(all_cam_videos, axis=2)  # width dimension

        n_frames, _, h, w = all_cam_videos.shape
        fps = int(1 / dt)
        out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for t in range(n_frames):
            image = all_cam_videos[t]
            image = image[:, :, [2, 1, 0]]  # swap B and R channel
            out.write(image)
        out.release()
        print(f"Saved video to: {video_path}")
