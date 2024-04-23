import numpy as np
import os
import random
import torch
from common.rotation_torch import quat_to_rotmat
from tracikpy import TracIKSolver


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


def get_ik(urdf_path, target_ee_pose, xyzw=False):
    target_ee_pose = torch.as_tensor(target_ee_pose, dtype=torch.float32)
    tmat = np.zeros((4, 4))
    rotm = quat_to_rotmat(target_ee_pose[3:].unsqueeze(0), xyzw=xyzw)
    tmat[:3, :3] = rotm.numpy()
    tmat[:3, 3] = target_ee_pose[:3].numpy()
    tmat[3, 3] = 1.0
    ik_solver = TracIKSolver(urdf_path, "base_link", "gripper_base_target")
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
