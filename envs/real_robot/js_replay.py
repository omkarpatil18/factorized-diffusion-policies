import os
import sys
import h5py
import time
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from utils.misc import DATA_DIR, HOME
from bullet_robot_env import BulletRobotEnv

sim_handle = BulletRobotEnv(gui=True)
urdf_path = "/home/local/ASUAD/opatil3/src/compositional_robotics/envs/real_robot/franka_panda/panda.urdf"
rid = sim_handle.load_robot(urdf_path)
TASK = "block_pick"

h5_path = Path(f"{HOME}datasets/compositional_robotics/real_robot/{TASK}.h5")

with h5py.File(h5_path, "r") as f:
    for ep_key in f["data"].keys():  # e.g. data_0, data_1, ...
        ep_group = f["data"][ep_key]

        if "joint_states" in ep_group:
            joint_seq = ep_group["joint_states"][()]  # shape [T, num_joints]
        skip = 0
        import numpy as np

        for js in joint_seq:
            if skip % 3 == 0:
                sim_handle.marionette_robot(rid=rid, joint_state=js)
                time.sleep(0.01)
            skip += 1
