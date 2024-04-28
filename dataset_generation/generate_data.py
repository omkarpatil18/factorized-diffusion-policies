import numpy as np
import sys

sys.path.append("/home/local/ASUAD/opatil3/src/compositional_dance")
import pybullet as p
from neural_planner.policy_rollout import GenerateDemosFromPolicy
from dataset_generation.utils import set_seed
from diff_ik.diffik import GenerateDemosFromDiffIK
from utils import (
    box_sample,
    plane_sample,
    XY_BOUNDS,
    XZ_BOUNDS,
    YZ_BOUNDS,
    CIRCLE_X,
    CIRCLE_Y,
    CIRCLE_Z,
)
from functools import partial

set_seed(42)
EE_QUAT = np.array(p.getQuaternionFromEuler([0, -np.pi, 0]))[[3, 0, 1, 2]]  # wxyz
NUM_DEMOS = 10
FREQ = 0.5
TRAJ_TIME = 1 / FREQ + 0.1
planner = GenerateDemosFromDiffIK(gui=False)
idx = 0
while idx < NUM_DEMOS:
    print("Generating demo idx: ", idx)

    #####################################################
    # # Generating line segments
    # PLANE = XY_BOUNDS
    # (pl1_x, pl1_y, pl1_z), (pl2_x, pl2_y, pl2_z) = plane_sample(PLANE)
    # start_eef = [
    #     np.array([pl1_x, pl1_y, pl1_z], dtype=np.float32),
    #     np.array(EE_QUAT, dtype=np.float32),
    # ]
    # end_eef = [
    #     np.array([pl2_x, pl2_y, pl2_z], dtype=np.float32),
    #     np.array(EE_QUAT, dtype=np.float32),
    # ]
    #####################################################

    #####################################################
    # Generating eef circles
    PLANE = CIRCLE_Z
    pl_x, pl_y, pl_z = box_sample()
    start_eef = [
        np.array([pl_x, pl_y, pl_z], dtype=np.float32),
        np.array(EE_QUAT, dtype=np.float32),
    ]
    RADIUS = 0.05
    #####################################################

    if planner.gen_demo(
        start_eef,
        xyzw=False,
        traj_time=TRAJ_TIME,
        traj_func=partial(PLANE["func"], pl_x, pl_y, pl_z, RADIUS, FREQ),
        # traj_func=partial(PLANE["func"], start_eef[0], end_eef[0], FREQ),
    ):
        idx += 1


planner.save_data(PLANE["name"])
