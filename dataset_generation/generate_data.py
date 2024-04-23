import numpy as np
import sys

sys.path.append("/home/local/ASUAD/opatil3/src/compositional_dance")
import pybullet as p
from neural_planner.policy_rollout import GenerateDemosFromPolicy
from neural_planner.common.utils import set_seed

set_seed(42)
X_BOUNDS = [0.2, 0.6]
Y_BOUNDS = [-0.2, 0.2]
Z_BOUNDS = [0.2, 0.6]
XY_PLANE = {
    "name": "xy",
    "pl1_x_bounds": X_BOUNDS,
    "pl1_y_bounds": Y_BOUNDS,
    "pl1_z_bounds": [Z_BOUNDS[0], Z_BOUNDS[0]],
    "pl2_x_bounds": X_BOUNDS,
    "pl2_y_bounds": Y_BOUNDS,
    "pl2_z_bounds": [Z_BOUNDS[1], Z_BOUNDS[1]],
}
XZ_PLANE = {
    "name": "xz",
    "pl1_x_bounds": X_BOUNDS,
    "pl1_y_bounds": [Y_BOUNDS[0], Y_BOUNDS[0]],
    "pl1_z_bounds": Z_BOUNDS,
    "pl2_x_bounds": X_BOUNDS,
    "pl2_y_bounds": [Y_BOUNDS[1], Y_BOUNDS[1]],
    "pl2_z_bounds": Z_BOUNDS,
}
YZ_PLANE = {
    "name": "yz",
    "pl1_x_bounds": [X_BOUNDS[0], X_BOUNDS[0]],
    "pl1_y_bounds": Y_BOUNDS,
    "pl1_z_bounds": Z_BOUNDS,
    "pl2_x_bounds": [X_BOUNDS[1], X_BOUNDS[1]],
    "pl2_y_bounds": Y_BOUNDS,
    "pl2_z_bounds": Z_BOUNDS,
}
NUM_DEMOS = 1000

EE_QUAT = np.array(p.getQuaternionFromEuler([0, -np.pi, 0]))  # xyzw
gen_demos = GenerateDemosFromPolicy(gui=False)
PLANE = XY_PLANE  # Change this to XZ_PLANE or YZ_PLANE to generate data for the respective planes
idx = 0

while idx < NUM_DEMOS:
    print("Generating demo idx: ", idx, " for plane: ", PLANE["name"])
    pl1_x = np.random.uniform(*PLANE["pl1_x_bounds"])
    pl1_y = np.random.uniform(*PLANE["pl1_y_bounds"])
    pl1_z = np.random.uniform(*PLANE["pl1_z_bounds"])

    pl2_x = np.random.uniform(*PLANE["pl2_x_bounds"])
    pl2_y = np.random.uniform(*PLANE["pl2_y_bounds"])
    pl2_z = np.random.uniform(*PLANE["pl2_z_bounds"])

    if PLANE["name"] == "xy":
        pl2_x = pl1_x
        pl2_y = pl1_y
    elif PLANE["name"] == "xz":
        pl2_x = pl1_x
        pl2_z = pl1_z
    elif PLANE["name"] == "yz":
        pl2_y = pl1_y
        pl2_z = pl1_z

    start_eef = [
        np.array([pl1_x, pl1_y, pl1_z], dtype=np.float32),
        np.array(EE_QUAT, dtype=np.float32),
    ]

    end_eef = [
        np.array([pl2_x, pl2_y, pl2_z], dtype=np.float32),
        np.array(EE_QUAT, dtype=np.float32),
    ]
    for _ in range(5):  # Allow 5 IK attempts
        if gen_demos.gen_demo(start_eef, end_eef, xyzw=True):
            idx += 1
            break

gen_demos.save_data(PLANE["name"])
