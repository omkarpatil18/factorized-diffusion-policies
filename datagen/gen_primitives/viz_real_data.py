import os
import sys
import time
import mujoco
import mujoco.viewer
import h5py
import numpy as np
import itertools

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from utils.misc import HOME, DATA_DIR, add_visual_capsule

FILENAME = "snake_15_dse.h5"


with h5py.File(os.path.join(DATA_DIR, "primitives", FILENAME), "r") as f:
    js_grp = f["js"]

    # Load the model and data.
    model = mujoco.MjModel.from_xml_path(
        os.path.join(
            HOME,
            "src/compositional_robotics/datagen/gen_primitives/franka_emika_panda/mjcf/scene.xml",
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

        for num, idx in enumerate(np.random.choice(range(len(js_grp)), 10)):
            # if num == 3:
            #     mujoco.mj_resetDataKeyframe(model, data, 0)
            #     mujoco.mjv_defaultFreeCamera(model, viewer.cam)
            #     viewer.sync()
            #     pass
            js_traj = js_grp[str(idx)][()]

            # Wait for the simulator to catch up
            data.ctrl[:] = js_traj[0][:]
            step_start = time.time()
            while time.time() - step_start < 2:
                mujoco.mj_step(model, data)

            viewer.sync()

            for js_idx, js in enumerate(js_traj):
                step_start = time.time()
                # Control the robot
                data.ctrl[:] = js[:]
                mujoco.mj_step(model, data)
                viewer.sync()

                # Run the simulation in real time

                time_until_next_step = 0.01 - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
