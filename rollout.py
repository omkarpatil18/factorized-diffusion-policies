import sys
import os

# HOME = "/home/local/ASUAD/opatil3/"
HOME = "/home/omkar/"

sys.path.append(os.path.join(HOME, "src/compositional_dance"))

import time
import mujoco
import mujoco.viewer
import h5py
import numpy as np

FILENAME = "demo_spiral_x.h5"
# DATA_DIR = "/home/local/ASUAD/opatil3/datasets/compositional_dance"
DATA_DIR = "/home/omkar/datasets/compositional_dance"

with h5py.File(os.path.join(DATA_DIR, FILENAME), "r") as f:
    js_traj_grp = f["js_traj"]
    eef_pose_grp = f["eef_pose"]
    dt = f["meta/dt"][()]
    actuator_ids = f["meta/actuator_ids"][()]

    # Load the model and data.
    model = mujoco.MjModel.from_xml_path(
        os.path.join(
            HOME,
            "src/compositional_dance/dataset_generation/diff_ik/franka_emika_panda/mjcf/scene.xml",
        )
    )
    # fmt: off
    # Name of bodies we wish to apply gravity compensation to.
    body_names = [
        "link1", "link2", "link3", "link4", "link5", "link6", "link7", # "hand",
    ]
    # fmt: on
    body_ids = [model.body(name).id for name in body_names]
    model.body_gravcomp[body_ids] = 1.0
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(
        model=model,
        data=data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE

        for idx in np.random.choice(range(len(js_traj_grp)), 10):
            js_traj = js_traj_grp[str(idx)][()]
            eef_pose = eef_pose_grp[str(idx)][()]

            # Wait for the simulator to catch up
            data.ctrl[actuator_ids] = js_traj[0][actuator_ids]
            data.mocap_pos[0, 0:3] = eef_pose[0][:3]
            data.mocap_quat[0, 0:4] = eef_pose[0][3:]
            step_start = time.time()
            while time.time() - step_start < 1:
                mujoco.mj_step(model, data)
            viewer.sync()

            for js_idx, js in enumerate(js_traj):
                step_start = time.time()
                pose = eef_pose[js_idx]
                target_pos = pose[:3]
                target_quat = pose[3:]

                # Set the target mocap
                data.mocap_pos[0, 0:3] = target_pos
                data.mocap_quat[0, 0:4] = target_quat

                # Control the robot
                data.ctrl[actuator_ids] = js[actuator_ids]
                mujoco.mj_step(model, data)
                viewer.sync()

                # Run the simulation in real time
                time_until_next_step = dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
