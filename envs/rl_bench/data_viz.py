import os
from os import listdir
from os.path import join, isfile
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from utils.misc import DATA_DIR, HOME

import cv2
import imageio
import pickle

# TASK_NAME = "empty_dishwasher"
TASK_NAME = "open_door"
CAMERA_NAMES = [
    "front_rgb",
    "right_shoulder_rgb",
    "left_shoulder_rgb",
    "overhead_rgb",
    "wrist_rgb",
]
low_dim_keys = ["joint_positions", "joint_velocities", "gripper_open", "gripper_pose"]

data = {}
for cam in CAMERA_NAMES:
    data[cam] = []

# store gifs/videos
save_dir = f"{HOME}src/compositional_robotics/envs/rl_bench/outputs/{TASK_NAME}"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# read and store all cam imgs
task_folder = join(DATA_DIR, "rlbench", TASK_NAME)
for dir in listdir(task_folder):  # variations
    eps_path = join(task_folder, dir, "episodes")
    for ep in listdir(eps_path):  # episodes
        ep_path = join(eps_path, ep)
        for cam in CAMERA_NAMES:  # cameras
            cam_folder = join(ep_path, cam)
            cam_img_paths = sorted(
                [
                    join(cam_folder, f)
                    for f in listdir(cam_folder)
                    if isfile(join(cam_folder, f))
                ],
                key=lambda x: int(x.rsplit("/")[-1].replace(".png", "")),
            )
            img_array = []
            for img_path in cam_img_paths:
                cv_img = cv2.imread(img_path)
                cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                img_array.append(np.asarray(cv_img))
            img_array = np.array(img_array)
            # for img in cam_imgs:
            #     img_array.append(imageio.imread(img))
            data[cam].append(img_array)

        # with open(join(ep_path, "low_dim_obs.pkl"), "rb") as f:
        #     low_dim_obs = pickle.load(f)
        #     for key in low_dim_keys:
        #         data[key].append([])
        #     for obs in low_dim_obs._observations:
        #         for key in low_dim_keys:
        #             data[key][-1].append(obs.__dict__[key])
        #     for key in low_dim_keys:
        #         data[key][-1] = np.array(data[key][-1])
        #         if len(data[key][-1].shape) < 2:
        #             data[key][-1] = np.expand_dims(data[key][-1], axis=1)

# cat all cam imgs
eps_imgs = []
num_eps = 10
for eps_idx in range(num_eps):
    eps_imgs.append(
        np.concatenate([data[cam][eps_idx] for cam in CAMERA_NAMES], axis=2)
    )  # cat along width

for eps_idx in range(num_eps):
    ep_img_stack = eps_imgs[eps_idx]
    print("Generating demo viz")
    with imageio.get_writer(
        # f"{save_dir}/{eps_idx}.gif", mode="I", duration=0.1
        f"{save_dir}/{eps_idx}.mp4",
        fps=20,
    ) as writer:
        for im in list(ep_img_stack):
            writer.append_data(im)
    if eps_idx > 13:
        break
