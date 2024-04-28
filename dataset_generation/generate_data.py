import numpy as np
import sys

sys.path.append("/home/local/ASUAD/opatil3/src/compositional_dance")
import pybullet as p
from neural_planner.policy_rollout import GenerateDemosFromPolicy
from dataset_generation.utils import set_seed
from diff_ik.diffik import GenerateDemosFromDiffIK
from utils import box_sample, plane_sample, XY_BOUNDS, XZ_BOUNDS, YZ_BOUNDS
from functools import partial
from traj_functions import circleX, circleY, circleZ, line

set_seed(42)
EE_QUAT = np.array(p.getQuaternionFromEuler([0, -np.pi, 0]))[[3, 0, 1, 2]]  # wxyz
NUM_DEMOS = 10
FREQ = 0.5
TRAJ_TIME = 1 / FREQ + 0.1
planner = GenerateDemosFromDiffIK(gui=True)
idx = 0
while idx < NUM_DEMOS:

    print("Generating demo idx: ", idx)

    # Generating line segments
    PLANE = YZ_BOUNDS
    (pl1_x, pl1_y, pl1_z), (pl2_x, pl2_y, pl2_z) = plane_sample(PLANE)
    start_eef = [
        np.array([pl1_x, pl1_y, pl1_z], dtype=np.float32),
        np.array(EE_QUAT, dtype=np.float32),
    ]
    end_eef = [
        np.array([pl2_x, pl2_y, pl2_z], dtype=np.float32),
        np.array(EE_QUAT, dtype=np.float32),
    ]

    # # Generating eef circles
    # pl_x, pl_y, pl_z = box_sample()
    # start_eef = [
    #     np.array([pl_x, pl_y, pl_z], dtype=np.float32),
    #     np.array(EE_QUAT, dtype=np.float32),
    # ]
    # end_eef = [
    #     np.array([pl_x, pl_y, pl_z], dtype=np.float32),
    #     np.array(EE_QUAT, dtype=np.float32),
    # ]
    # RADIUS = 0.05

    if planner.gen_demo(
        start_eef,
        end_eef,
        xyzw=False,
        # traj_func=partial(circleX, RADIUS, pl_y, pl_z, FREQ, p1_x),
        # traj_func=partial(circleY, RADIUS, pl_x, pl_z, FREQ, pl_y),
        # traj_func=partial(circleZ, RADIUS, pl_x, pl_y, FREQ, pl_z),
        traj_time=TRAJ_TIME,
        traj_func=partial(line, start_eef[0], end_eef[0], FREQ),
    ):
        idx += 1


planner.save_data("xy_plane")
