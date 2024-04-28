import sys
import os

HOME = "/home/local/ASUAD/opatil3/"
sys.path.append(os.path.join(HOME, "src/compositional_dance"))

import mujoco
import mujoco.viewer
import numpy as np
import time
import h5py
from utils import get_ik

DATA_DIR = os.path.join(HOME, "datasets/compositional_dance")
URDF_PATH = "dataset_generation/diff_ik/franka_emika_panda/urdf/panda_mod.urdf"


class GenerateDemosFromDiffIK:
    def __init__(self, gui=False):
        self.gui = gui
        # Integration timestep in seconds. This corresponds to the amount of time the joint
        # velocities will be integrated for to obtain the desired joint positions.
        self.integration_dt: float = 1.0

        # Damping term for the pseudoinverse. This is used to prevent joint velocities from
        # becoming too large when the Jacobian is close to singular.
        damping: float = 1e-4

        # Whether to enable gravity compensation.
        gravity_compensation: bool = True

        # Simulation timestep in seconds.
        self.dt: float = 0.002

        # Maximum allowable joint velocity in rad/s. Set to 0 to disable.
        self.max_angvel = 0.0

        # Load the model and data.
        self.model = mujoco.MjModel.from_xml_path(
            os.path.join(
                HOME,
                "src/compositional_dance/dataset_generation/diff_ik/franka_emika_panda/mjcf/scene.xml",
            )
        )
        self.data = mujoco.MjData(self.model)

        # Override the simulation timestep.
        self.model.opt.timestep = self.dt

        # End-effector site we wish to control, in this case a site attached to the last
        # link (wrist_3_link) of the robot.
        self.site_id = self.model.site("attachment_site").id
        # fmt: off
        # Name of bodies we wish to apply gravity compensation to.
        body_names = [
            "link1", "link2", "link3", "link4", "link5", "link6", "link7", # "hand",
        ]
        body_ids = [self.model.body(name).id for name in body_names]
        if gravity_compensation:
            self.model.body_gravcomp[body_ids] = 1.0

        actuator_names = [
            # "actuator1", "actuator2", "actuator3", "actuator4", "actuator5", "actuator6", "actuator7"
            "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"
        ]
        # fmt: on
        self.actuator_ids = np.array(
            [self.model.actuator(name).id for name in actuator_names]
        )

        # Initial joint configuration saved as a keyframe in the XML file.
        self.key_id = self.model.key("home").id

        # Mocap body we will control with our mouse.
        self.mocap_id = self.model.body("target").mocapid[0]

        # Memory allocation for C functions
        self.jac = np.zeros((6, self.model.nv))
        self.diag = damping * np.eye(6)
        self.error = np.zeros(6)
        self.error_pos = self.error[:3]
        self.error_ori = self.error[3:]
        self.site_quat = np.zeros(4)
        self.site_quat_conj = np.zeros(4)
        self.error_quat = np.zeros(4)

        # Structures to store the data
        self.js_traj = []
        self.eef_pose = []

    def set_control_error(self):
        """Stores error as a reference to the memory allocated for C functions."""
        # Position error.
        self.error_pos[:] = (
            self.data.mocap_pos[self.mocap_id] - self.data.site(self.site_id).xpos
        )

        # Orientation error.
        mujoco.mju_mat2Quat(self.site_quat, self.data.site(self.site_id).xmat)
        mujoco.mju_negQuat(self.site_quat_conj, self.site_quat)
        mujoco.mju_mulQuat(
            self.error_quat, self.data.mocap_quat[self.mocap_id], self.site_quat_conj
        )
        mujoco.mju_quat2Vel(self.error_ori, self.error_quat, 1.0)

    def control_js(self, target_eef):
        """Uses Damped L.S. IK to set the state of the robot to the desired end-effector position and orientation."""
        # Get the desired end-effector position and orientation.
        target_pos = target_eef[0]
        target_quat = target_eef[1]

        # Set the target position of the end-effector site.
        self.data.mocap_pos[self.mocap_id, 0:3] = target_pos

        # Set the target orientation of the end-effector site.
        self.data.mocap_quat[self.mocap_id, 0:4] = target_quat

        # Calculate the control error: self.error
        self.set_control_error()

        # Get the Jacobian with respect to the end-effector site.
        mujoco.mj_jacSite(
            self.model, self.data, self.jac[:3], self.jac[3:], self.site_id
        )

        # Solve system of equations: J @ dq = error.
        dq = self.jac.T @ np.linalg.solve(self.jac @ self.jac.T + self.diag, self.error)

        # Scale down joint velocities if they exceed maximum.
        if self.max_angvel > 0:
            dq_abs_max = np.abs(dq).max()
            if dq_abs_max > self.max_angvel:
                dq *= self.max_angvel / dq_abs_max

        # Integrate joint velocities to obtain joint positions.
        q = self.data.qpos.copy()
        mujoco.mj_integratePos(self.model, q, dq, self.integration_dt)

        # Set the control signal.
        np.clip(q, *self.model.jnt_range.T, out=q)
        self.data.ctrl[self.actuator_ids] = q[self.actuator_ids]

        # Step the simulation.
        mujoco.mj_step(self.model, self.data)

    def gen_demo(self, start_eef, traj_time, traj_func=None, **kwargs):
        if self.gui:
            with mujoco.viewer.launch_passive(
                model=self.model,
                data=self.data,
                show_left_ui=False,
                show_right_ui=False,
            ) as viewer:
                # Reset the simulation to the initial keyframe.
                mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)

                # Initialize the camera view to that of the free camera.
                mujoco.mjv_defaultFreeCamera(self.model, viewer.cam)

                # Toggle site frame visualization.
                viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE

                js_traj, eef_pose = self.sim_traj(
                    start_eef, traj_time, traj_func, viewer
                )
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
            js_traj, eef_pose = self.sim_traj(start_eef, traj_time, traj_func)

        if js_traj is None:
            return 0
        else:
            self.js_traj.append(js_traj)
            self.eef_pose.append(eef_pose)
            return 1

    def sim_traj(self, start_eef, traj_time, traj_func, viewer=None):
        # Fix eef orientation
        js_traj = []
        eef_pose = [np.concatenate(start_eef, 0)]
        self.data.mocap_pos[self.mocap_id, 0:3] = start_eef[0]
        self.data.mocap_quat[self.mocap_id, 0:4] = start_eef[1]

        #######################################################################
        # # TrackIK for initial position : Does not work currently
        # for _ in range(5):
        #     start_js = get_ik(
        #         URDF_PATH,
        #         np.concatenate(start_eef, axis=0),
        #         xyzw=False,
        #         base_link="base_link",
        #         tip_link="gripper_base_target",
        #     )
        #     if start_js is not None:
        #         break
        # if start_js is None:
        #     return None, None
        # np.clip(start_js, *self.model.jnt_range.T[:, :-2], out=start_js)
        # self.data.ctrl[self.actuator_ids] = start_js[self.actuator_ids]
        # mujoco.mj_step(self.model, self.data)
        #######################################################################

        # DiffIK for initial position
        err_tol = 1e-2
        self.set_control_error()
        itr = 0
        while np.linalg.norm(self.error) > err_tol:
            self.control_js(start_eef)
            itr += 1
            if itr > 1000:
                print("DiffIK failed to solve for initial position")
                return None, None

        if viewer:
            viewer.sync()
        self.data.time = 0.0
        # Save data
        js_traj.append(self.data.qpos.copy())
        eef_pose.append(np.zeros(7))
        eef_pose[-1][:3] = self.data.site(self.site_id).xpos.copy()
        mujoco.mju_mat2Quat(eef_pose[-1][3:], self.data.site(self.site_id).xmat)
        while self.data.time < traj_time:
            step_start = time.time()

            # Control the js to the desired end-effector position and orientation.
            self.control_js([traj_func(t=self.data.time), start_eef[1]])
            if viewer:
                viewer.sync()
            js_traj.append(self.data.qpos.copy())
            eef_pose.append(np.zeros(7))
            eef_pose[-1][:3] = self.data.site(self.site_id).xpos.copy()
            mujoco.mju_mat2Quat(eef_pose[-1][3:], self.data.site(self.site_id).xmat)

            time_until_next_step = self.dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
        return js_traj, eef_pose

    def save_data(self, ds_name):
        with h5py.File(os.path.join(DATA_DIR, f"demo_{ds_name}.h5"), "w") as hf:
            js_traj_grp = hf.create_group("js_traj")
            for idx, js_traj in enumerate(self.js_traj):
                js_traj_grp.create_dataset(f"{idx}", data=js_traj)

            eef_pose_grp = hf.create_group("eef_pose")
            for idx, eef_pose in enumerate(self.eef_pose):
                eef_pose_grp.create_dataset(f"{idx}", data=eef_pose)

            meta_grp = hf.create_group("meta")
            meta_grp.create_dataset("integration_dt", data=self.integration_dt)
            meta_grp.create_dataset("dt", data=self.dt)
            meta_grp.create_dataset("max_angvel", data=self.max_angvel)
            meta_grp.create_dataset("site_id", data=self.site_id)
            meta_grp.create_dataset("actuator_ids", data=self.actuator_ids)
            meta_grp.create_dataset("key_id", data=self.key_id)
            meta_grp.create_dataset("mocap_id", data=self.mocap_id)
