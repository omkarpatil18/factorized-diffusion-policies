import os
import cv2
import random
import torch
import imageio
import numpy as np
from einops import rearrange
from typing import Optional, Callable, Any
import copy
import json
import numbers

# import mujoco
import re

# HOME = "/home/local/ASUAD/opatil3/"
# DATA_DIR = os.path.join(HOME, "datasets/compositional_robotics")
# CKPT_DIR = os.path.join(HOME, "src/compositional_robotics/training")

# HOME = "/home/opatil3/"
# DATA_DIR = "/home/opatil3/datasets/"
# CKPT_DIR = "/home/opatil3/src/compositional_robotics/training"

HOME = "/home/local/ASURITE/opatil3/"
DATA_DIR = "/mount/scratch4/omkar/datasets/"
CKPT_DIR = "/mount/scratch3/omkar/training"

TASK_PROMPTS = {
    "stack_wine": "Pick up the wine bottle and place it into the holder",
    "sweep_to_dustpan": "Pick up the broom and sweep to the dustpan",
    "turn_tap": "Turn the tap",
}


RLBENCH_CAMERA_NAMES = [
    "front_rgb",
    "right_shoulder_rgb",
    "left_shoulder_rgb",
    "overhead_rgb",
    "wrist_rgb",
]
RLBENCH_PCD_NAMES = [
    "front_point_cloud",
    "right_shoulder_point_cloud",
    "left_shoulder_point_cloud",
    "overhead_point_cloud",
    "wrist_point_cloud",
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
    # robomimic
    if re.fullmatch(r"can_low_dim", filepath):
        return 14
    if re.fullmatch(r"square_low_dim", filepath):
        return 14
    if re.fullmatch(r"lift_low_dim", filepath):
        return 10
    if re.fullmatch(r"toolhang_low_dim", filepath):
        return 44
    # rbmc img is handled in the config file
    # adroit
    if re.fullmatch(r"door_(human|cloned|expert)", filepath):
        return 12
    if re.fullmatch(r"hammer_(human|cloned|expert)", filepath):
        return 13
    if re.fullmatch(r"pen_(human|cloned|expert)", filepath):
        return 21
    if re.fullmatch(r"relocate_(human|cloned|expert)", filepath):
        return 9
    # kitchen
    if re.match(r"kitchen_(complete|partial|mixed)_", filepath):
        return 51
    if re.match(r"antmaze", filepath):
        return 13
    # rlbench is handled in config file
    raise NotImplementedError


def get_rob_obs_mask(filepath):
    """All the revolute joints together. Free joints are included in env_obs"""
    if re.match(r"antmaze", filepath):
        return np.array(
            [False] * 7  # xyz pos + xyzw ori for torso
            + [True] * 8
            + [False] * 6  # xyz vel + xyz ang vel torso
            + [True] * 8
        )
    else:
        raise NotImplementedError


# rob obs dim
def get_rob_obs_dim(filepath):
    # adroit
    if re.fullmatch(r"door_(human|cloned|expert)", filepath):
        return 27
    if re.fullmatch(r"hammer_(human|cloned|expert)", filepath):
        return 33
    if re.fullmatch(r"pen_(human|cloned|expert)", filepath):
        return 24
    if re.fullmatch(r"relocate_(human|cloned|expert)", filepath):
        return 30
    # kitchen
    if re.match(r"kitchen_(complete|partial|mixed)_", filepath):
        return 9
    # robomimic
    if re.fullmatch(r"(can|square|lift|toolhang)_(low_dim|img)", filepath):
        return 9
    if re.match(r"antmaze", filepath):
        return 16
    if re.match(
        r"(vertical_holder|triangle_holder|square_holder|insertion|door)", filepath
    ):
        return 0
    if re.match(r"(block|egg)_rotate", filepath):
        return 24
    if re.match(
        r"block_pick|put_block_in_bowl|pour_in_bowl|block_in_bowl100|softtoy_in_drawer|cloth_fold|div_put_block|drawer_open",
        filepath,
    ):
        return 9
    # rlbench
    return 8


# action dim
def get_action_dim(filepath):
    # adroit
    if re.fullmatch(r"door_(human|cloned|expert)", filepath):
        return 28
    if re.fullmatch(r"hammer_(human|cloned|expert)", filepath):
        return 26
    if re.fullmatch(r"pen_(human|cloned|expert)", filepath):
        return 24
    if re.fullmatch(r"relocate_(human|cloned|expert)", filepath):
        return 30
    # kitchen
    if re.match(r"kitchen_(complete|partial|mixed)_", filepath):
        return 9
    # robomimic
    if re.fullmatch(r"(can|square|lift|toolhang)_(low_dim|img)", filepath):
        return 7
    if re.match(r"antmaze", filepath):
        return 8
    if re.match(r"(vertical_holder|triangle_holder|square_holder|insertion)", filepath):
        return 3
    if re.match(r"(block|egg)_rotate", filepath):
        return 20
    if re.fullmatch(r"(door)", filepath):
        return 7
    if re.match(
        r"block_pick|put_block_in_bowl|pour_in_bowl|block_in_bowl100|softtoy_in_drawer|cloth_fold|div_put_block|drawer_open",
        filepath,
    ):
        return 9
    # rlbench
    return 8


# for rollout- following diffusion policy
def get_max_traj_len(filepath):
    # robomimic
    if re.fullmatch(r"(can|square|lift)_(low_dim|img)", filepath):
        return 400
    if re.fullmatch(r"(toolhang)_(low_dim|img)", filepath):
        return 700
    # kitchen
    if re.match(r"kitchen_(complete|partial|mixed)_", filepath):
        return 475
    # adroit
    if re.fullmatch(r"(door|pen|hammer|relocate)_(human|cloned|expert)", filepath):
        return 475
    if re.match(r"antmaze", filepath):
        return 1000
    # rlbench long horizon
    if re.match(
        r"empty_dishwasher|put_shoes_in_box|wipe_desk|take_tray_out_of_oven", filepath
    ):
        return 600
    if re.match(r"empty_container", filepath):
        return 800
    if re.match(
        r"(vertical_holder|triangle_holder|square_holder|insertion|door)", filepath
    ):
        return 200
    if re.match(r"(block|egg)_rotate", filepath):
        return 100
    # rlbench single task
    return 300


def get_4n_dim(dim):
    """converts the dim into a multiple of 4 for unet"""
    return int(dim) + (4 - int(dim) % 4) % 4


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


def save_videos(video, dt=0.05, video_path=None):
    """
    Save videos of rollouts
    video:`
        List of dicts with key- cam name and value- img array chw in BGR
    """
    cam_names = list(video[0].keys())
    fps = int(1 / dt)
    img_arr = []
    for image_dict in video:
        images = []
        for cam_name in cam_names:
            bgr_img = rearrange(image_dict[cam_name], "c h w -> h w c")
            rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            images.append(rgb_img)
        img_arr.append(np.concatenate(images, axis=1))
    with imageio.get_writer(
        video_path,
        fps=fps,
    ) as writer:
        for im in list(img_arr):
            writer.append_data(im)

    print(f"Saved video to: {video_path}")


def stack_tensor_list(tensor_list):
    """Taken from MJRL"""
    return np.array(tensor_list)
    # tensor_shape = np.array(tensor_list[0]).shape
    # if tensor_shape is tuple():
    #     return np.array(tensor_list)
    # return np.vstack(tensor_list)


def stack_tensor_dict_list(tensor_dict_list):
    """
    Taken from MJRL
    Stack a list of dictionaries of {tensors or dictionary of tensors}.
    :param tensor_dict_list: a list of dictionaries of {tensors or dictionary of tensors}.
    :return: a dictionary of {stacked tensors or dictionary of stacked tensors}
    """
    keys = list(tensor_dict_list[0].keys())
    ret = dict()
    for k in keys:
        example = tensor_dict_list[0][k]
        if isinstance(example, dict):
            v = stack_tensor_dict_list([x[k] for x in tensor_dict_list])
        else:
            v = stack_tensor_list([x[k] for x in tensor_dict_list])
        ret[k] = v
    return ret
