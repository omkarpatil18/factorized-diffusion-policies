import sys
import os

sys.path.append("/home/local/ASUAD/opatil3/src/compositional_dance")

import time
import h5py
import numpy as np
from neural_planner.common import BulletRobotEnv

FILENAME = "demo_yz.h5"
DATA_DIR = "/home/local/ASUAD/opatil3/datasets/compositional_dance"
URDF_PATH = "dataset_generation/neural_planner/urdf/franka_panda/panda_sample.urdf"

sim_handle = BulletRobotEnv(gui=True)
sim_handle.load_robot(URDF_PATH)

with h5py.File(os.path.join(DATA_DIR, FILENAME), "r") as f:
    js_traj_grp = f["js_traj"]
    start_eef_grp = f["start_eef"]
    end_eef_grp = f["end_eef"]

    for idx in np.random.choice(range(len(js_traj_grp)), 10):
        js_traj = js_traj_grp[str(idx)]
        start_eef = start_eef_grp[str(idx)]
        end_eef = end_eef_grp[str(idx)]

        sim_handle.set_dummy_state(start_eef[:3], start_eef[3:], xyzw=True)
        time.sleep(1)
        sim_handle.set_dummy_state(end_eef[:3], end_eef[3:], xyzw=True)

        for js in js_traj:
            sim_handle.marionette_robot(js)
            time.sleep(0.1)
