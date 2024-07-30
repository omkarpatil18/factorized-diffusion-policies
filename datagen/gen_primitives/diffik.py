import os
import mujoco
import mujoco.viewer
import numpy as np
import time
import h5py
from datagen.gen_primitives.traj_generator import Trajectory
from utils.misc import DATA_DIR, HOME


class DiffIK:
    def __init__(self, tg: Trajectory, sample_ori=False, gui=False):
        self.gui = gui
        self.tg = tg  # trajectory generator obj
        self.sample_ori = sample_ori

        # Integration timestep in seconds. This corresponds to the amount of time the joint
        # velocities will be integrated for to obtain the desired joint positions.
        self.integration_dt: float = 1.0

        # Damping term for the pseudoinverse. This is used to prevent joint velocities from
        # becoming too large when the Jacobian is close to singular.
        damping: float = 1e-4

        # Whether to enable gravity compensation.
        gravity_compensation: bool = True

        # Simulation timestep in seconds.
        self.dt: float = 0.01

        # Maximum allowable joint velocity in rad/s. Set to 0 to disable.
        self.max_angvel = 0.0

        # Load the model and data.
        self.model = mujoco.MjModel.from_xml_path(
            os.path.join(
                HOME,
                "src/compositional_robotics/datagen/gen_primitives/franka_emika_panda/mjcf/scene.xml",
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
        self.js = []
        self.jv = []
        self.ja = []
        self.eef = []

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
        # Set the target position of the end-effector site.
        self.data.mocap_pos[self.mocap_id, 0:3] = target_eef[:3]

        # Set the target orientation of the end-effector site.
        self.data.mocap_quat[self.mocap_id, 0:4] = target_eef[3:]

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

    def gen_demo(self):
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

                js, jv, ja, eef = self.sim_traj(viewer)
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.key_id)
            js, jv, ja, eef = self.sim_traj()

        if js is None:
            return 0
        else:
            self.js.append(js)
            self.jv.append(jv)
            self.ja.append(ja)
            self.eef.append(eef)
            return 1

    def set_initial_state(self, viewer):
        """
        Sample a trajectory starting point. Raises InvalidIkException
        if the initial position cannot be solved for.
        """
        self.tg.sample(sample_ori=self.sample_ori)
        start_eef = self.tg.start_eef
        self.data.mocap_pos[self.mocap_id, 0:3] = start_eef[:3]
        self.data.mocap_quat[self.mocap_id, 0:4] = start_eef[3:]

        # DiffIK for initial position
        err_tol = 1e-2
        self.control_js(np.array(start_eef))
        itr = 0
        while np.linalg.norm(self.error) > err_tol:
            self.control_js(np.array(start_eef))
            itr += 1
            if itr > 1000:
                print("DiffIK failed to solve for initial position")
                raise InvalidIKException()
        if viewer:
            viewer.sync()

    def sim_traj(self, viewer=None):
        # Set the initial state
        try:
            self.set_initial_state(viewer)
        except InvalidIKException:
            return [None] * 4
        js = []
        jv = []
        ja = []
        eef = []

        # Save data
        js.append(self.data.qpos.copy())
        jv.append(self.data.qvel.copy())
        ja.append(self.data.act.copy())
        eef.append(np.zeros(7))
        eef[-1][:3] = self.data.site(self.site_id).xpos.copy()
        mujoco.mju_mat2Quat(eef[-1][3:], self.data.site(self.site_id).xmat.copy())

        self.data.time = 0.0
        while self.data.time < self.tg.traj_time:
            step_start = time.time()

            # Check for termination
            pos = self.tg.pos_step(t=self.data.time)
            if pos is None:
                break
            # Control the js to the desired end-effector position and orientation.
            self.control_js(
                [
                    *pos,
                    *self.tg.quat_step(t=self.data.time),
                ]
            )
            if viewer:
                viewer.sync()
            js.append(self.data.qpos.copy())
            jv.append(self.data.qvel.copy())
            ja.append(self.data.act.copy())
            eef.append(np.zeros(7))
            eef[-1][:3] = self.data.site(self.site_id).xpos.copy()
            mujoco.mju_mat2Quat(eef[-1][3:], self.data.site(self.site_id).xmat.copy())

            time_until_next_step = self.dt - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
        return js, jv, ja, eef

    def save_data(self, ds_name):
        with h5py.File(
            os.path.join(DATA_DIR, "primitives",  f"{ds_name}.h5"), "w"
        ) as hf:
            js_grp = hf.create_group("js")
            for idx, js in enumerate(self.js):
                js_grp.create_dataset(f"{idx}", data=js)

            jv_grp = hf.create_group("jv")
            for idx, jv in enumerate(self.jv):
                jv_grp.create_dataset(f"{idx}", data=jv)

            ja_grp = hf.create_group("ja")
            for idx, ja in enumerate(self.ja):
                ja_grp.create_dataset(f"{idx}", data=ja)

            eef_grp = hf.create_group("eef")
            for idx, eef in enumerate(self.eef):
                eef_grp.create_dataset(f"{idx}", data=eef)

            meta_grp = hf.create_group("meta")
            meta_grp.create_dataset("integration_dt", data=self.integration_dt)
            meta_grp.create_dataset("dt", data=self.dt)
            meta_grp.create_dataset("max_angvel", data=self.max_angvel)
            meta_grp.create_dataset("site_id", data=self.site_id)
            meta_grp.create_dataset("actuator_ids", data=self.actuator_ids)
            meta_grp.create_dataset("key_id", data=self.key_id)
            meta_grp.create_dataset("mocap_id", data=self.mocap_id)


class InvalidIKException(Exception):
    pass
