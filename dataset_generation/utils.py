import sys

sys.path.append("/home/local/ASUAD/opatil3/src/compositional_dance")

import numpy as np
import os
import random
import torch
from dataset_generation.neural_planner.common.rotation_torch import quat_to_rotmat
from tracikpy import TracIKSolver
from traj_functions import circleX, circleY, circleZ, line


class JointConfigTool(object):
    def __init__(self, bounds):
        assert bounds.shape[1] == 2
        self._min = bounds[:, 0]
        self._max = bounds[:, 1]

    def validate_bounds(self, js):
        return np.all(js > self._min and js < self._max)

    def normalize(self, js):
        js = 1.0 * (js - self._min) / (self._max - self._min)
        js = js * 2.0 - 1.0
        return js

    def unnormalize(self, js):
        js = (js + 1.0) / 2.0
        js = 1.0 * js * (self._max - self._min) + self._min
        return js

    def clamp(self, js):
        min_ = np.ones(js.shape) * self._min
        max_ = np.ones(js.shape) * self._max
        js = np.minimum(np.maximum(js, min_), max_)
        return js


def get_ik(
    urdf_path,
    target_ee_pose,
    xyzw=False,
    base_link="base_link",
    tip_link="gripper_base_target",
):
    target_ee_pose = torch.as_tensor(target_ee_pose, dtype=torch.float32)
    tmat = np.zeros((4, 4))
    rotm = quat_to_rotmat(target_ee_pose[3:].unsqueeze(0), xyzw=xyzw)
    tmat[:3, :3] = rotm.numpy()
    tmat[:3, 3] = target_ee_pose[:3].numpy()
    tmat[3, 3] = 1.0
    ik_solver = TracIKSolver(urdf_path, base_link, tip_link)
    itr = 0
    while itr < 1000:
        qout = ik_solver.ik(tmat)
        if qout is not None:
            return qout
        itr += 1
    print("TracIK failed to solve with the provided URDF")
    return None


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
    print(f"Random seed set as {seed}")


# Defining workspace bounds for the three planes
X_BOUNDS = [0.3, 0.6]
Y_BOUNDS = [-0.2, 0.2]
Z_BOUNDS = [0.3, 0.6]
XY_BOUNDS = {
    "name": "xy_plane",
    "pl1_x": X_BOUNDS,
    "pl1_y": Y_BOUNDS,
    "pl1_z": [Z_BOUNDS[0], Z_BOUNDS[0]],
    "pl2_x": X_BOUNDS,
    "pl2_y": Y_BOUNDS,
    "pl2_z": [Z_BOUNDS[1], Z_BOUNDS[1]],
    "func": line,
}
XZ_BOUNDS = {
    "name": "xz_plane",
    "pl1_x": X_BOUNDS,
    "pl1_y": [Y_BOUNDS[0], Y_BOUNDS[0]],
    "pl1_z": Z_BOUNDS,
    "pl2_x": X_BOUNDS,
    "pl2_y": [Y_BOUNDS[1], Y_BOUNDS[1]],
    "pl2_z": Z_BOUNDS,
    "func": line,
}
YZ_BOUNDS = {
    "name": "yz_plane",
    "pl1_x": [X_BOUNDS[0], X_BOUNDS[0]],
    "pl1_y": Y_BOUNDS,
    "pl1_z": Z_BOUNDS,
    "pl2_x": [X_BOUNDS[1], X_BOUNDS[1]],
    "pl2_y": Y_BOUNDS,
    "pl2_z": Z_BOUNDS,
    "func": line,
}

# Circles
CIRCLE_X = {"name": "circle_x", "func": circleX}
CIRCLE_Y = {"name": "circle_y", "func": circleY}
CIRCLE_Z = {"name": "circle_z", "func": circleZ}


# Sample from the workspace
def box_sample():
    x = np.random.uniform(X_BOUNDS[0], X_BOUNDS[1])
    y = np.random.uniform(Y_BOUNDS[0], Y_BOUNDS[1])
    z = np.random.uniform(Z_BOUNDS[0], Z_BOUNDS[1])
    return np.array([x, y, z])


def plane_sample(PLANE):
    pl1_x = np.random.uniform(*PLANE["pl1_x"])
    pl1_y = np.random.uniform(*PLANE["pl1_y"])
    pl1_z = np.random.uniform(*PLANE["pl1_z"])

    pl2_x = np.random.uniform(*PLANE["pl2_x"])
    pl2_y = np.random.uniform(*PLANE["pl2_y"])
    pl2_z = np.random.uniform(*PLANE["pl2_z"])

    if PLANE["name"] == "xy_plane":
        pl2_x = pl1_x
        pl2_y = pl1_y
    elif PLANE["name"] == "xz_plane":
        pl2_x = pl1_x
        pl2_z = pl1_z
    elif PLANE["name"] == "yz_plane":
        pl2_y = pl1_y
        pl2_z = pl1_z

    return (pl1_x, pl1_y, pl1_z), (pl2_x, pl2_y, pl2_z)
