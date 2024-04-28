import sys
import os

HOME = "/home/local/ASUAD/opatil3/"
sys.path.append(os.path.join(HOME, "src/compositional_dance"))

import torch
import yaml
import time
import h5py
import numpy as np
from dataset_generation.neural_planner.transformer_policy import TransformerPolicy
from dataset_generation.neural_planner.js_retrival import JointStateRetriever
from dataset_generation.neural_planner.common import (
    BulletRobotEnv,
    RealRobotPointSampler,
)
from urdfpy import URDF
from dataset_generation.neural_planner.common.rotation_torch import (
    rot6d_to_rotmat,
    quat_to_rotmat,
)
from dataset_generation.utils import get_ik

DEVICE = "cuda"
DATA_DIR = os.path.join(HOME, "datasets/compositional_dance")
SAVE_DIR = os.path.join(HOME, "checkpoints")
URDF_PATH = "dataset_generation/neural_planner/urdf/franka_panda/panda_sample.urdf"
MAX_ROLLOUT_STEPS = 100


class GenerateDemosFromPolicy:
    def __init__(self, gui=False):
        self.gui = gui
        self.sim_handle = BulletRobotEnv(gui=gui)
        self.sim_handle.load_robot(URDF_PATH)
        self.urdf_handle = URDF.load(URDF_PATH)
        self.js_ret = JointStateRetriever(self.urdf_handle, cost_th=0.5)

        with open(
            "dataset_generation/neural_planner/config/robot_point_sampler.yaml"
        ) as file:
            self.robot_point_sampler = RealRobotPointSampler(
                urdf_path=URDF_PATH,
                config=yaml.safe_load(file)["neural_planning"],
                device=DEVICE,
            )

        with open(
            "dataset_generation/neural_planner/config/transformer_policy.yaml"
        ) as file:
            model_config = yaml.safe_load(file)
            self.model = TransformerPolicy(model_config).to(DEVICE)
            checkpoint = torch.load(
                os.path.join(SAVE_DIR, "anynmp/Dist_EncTransformer_1_terminal.pth")
            )
            # model.load_state_dict(checkpoint['ema_model'])
            self.model.load_state_dict(checkpoint["model"])
            self.model.eval()

        # Structures to store the data
        self.js_traj = []
        self.start_eef = []
        self.end_eef = []

    def gen_demo(self, start_eef, end_eef, xyzw=False, **kwargs):  # both in xyzw format
        start_pos = start_eef[0]
        end_pos = end_eef[0]
        js_traj = []
        start_js = get_ik(URDF_PATH, np.concatenate(start_eef, axis=0), xyzw=xyzw)
        if start_js is None:
            return 0
        if self.gui:
            self.sim_handle.set_dummy_state(start_eef[0], start_eef[1], xyzw=xyzw)

        self.sim_handle.marionette_robot(start_js)
        curr_js = torch.from_numpy(start_js).to(DEVICE)
        curr_link_poses = self.robot_point_sampler.get_link_poses(curr_js.unsqueeze(0))
        js_traj.append(start_js)

        if self.gui:
            time.sleep(1)
            self.sim_handle.set_dummy_state(end_eef[0], end_eef[1], xyzw=xyzw)

        # Specify target for local planning, can also use traj_func
        DISCR = int(np.linalg.norm(end_pos - start_pos) / 0.05)
        delta_x = (end_pos[0] - start_pos[0]) / DISCR
        delta_y = (end_pos[1] - start_pos[1]) / DISCR
        delta_z = (end_pos[2] - start_pos[2]) / DISCR

        for discr in range(1, DISCR + 1):
            # specify goal eef pose
            goal_eef = [
                np.array(
                    [
                        start_pos[0] + delta_x * discr,
                        start_pos[1] + delta_y * discr,
                        start_pos[2] + delta_z * discr,
                    ],
                    dtype=np.float32,
                ),
                end_eef[1],
            ]
            goal_eef_pose = torch.as_tensor(
                np.concatenate(goal_eef, axis=0), dtype=torch.float32, device=DEVICE
            )
            goal_rot_mat = quat_to_rotmat(
                goal_eef_pose[3:].unsqueeze(0), xyzw=xyzw
            ).squeeze()
            goal_pose_9d = torch.cat(
                (goal_eef_pose[:3], goal_rot_mat[:, 0], goal_rot_mat[:, 1])
            )

            # assign dof mask
            dof_mask = torch.full((self.model.max_dof + 1,), True, device=DEVICE)
            dof_mask[: self.robot_point_sampler.DOF] = False
            dof_mask[-1] = False

            # prepare data dict
            data_dict_batch = dict(
                goal_pose_9d=goal_pose_9d.unsqueeze(0), dof_mask=dof_mask.unsqueeze(0)
            )

            # rollout policy
            for itr in range(MAX_ROLLOUT_STEPS):
                PA = torch.cat(list(curr_link_poses.values()))
                PA_9d = torch.zeros((self.model.max_dof + 1, 9), device=DEVICE)
                T_9d = torch.cat((PA[:, :3, 3], PA[:, :3, 0], PA[:, :3, 1]), dim=1)
                PA_9d[: self.robot_point_sampler.DOF] = T_9d[
                    : self.robot_point_sampler.DOF
                ]
                PA_9d[-1] = T_9d[self.robot_point_sampler.DOF]
                data_dict_batch["PA_9d"] = PA_9d.unsqueeze(0)
                data_dict_batch["TAB_9d_h"] = torch.zeros(
                    dtype=torch.float32,
                    device=DEVICE,
                    size=(1, 1, self.model.max_dof + 1, 9),
                )

                with torch.no_grad():
                    rel_poses_p = self.model.get_action(data_dict_batch)
                rel_poses_p = rel_poses_p[~data_dict_batch["dof_mask"]]

                TAB_p = torch.zeros(
                    (self.robot_point_sampler.DOF + 1, 4, 4), device=DEVICE
                )
                TAB_p[:, :3, :3] = rot6d_to_rotmat(rel_poses_p[:, 3:])
                TAB_p[:, :3, 3] = rel_poses_p[:, :3]
                TAB_p[:, 3, 3] = 1
                PB_p = TAB_p @ PA

                target_poses_9d = {}
                for key, pose in zip(curr_link_poses.keys(), PB_p.cpu().numpy()):
                    target_poses_9d[
                        self.urdf_handle.link_map[key].visuals[0].geometry
                    ] = np.concatenate((pose[:3, 3], pose[:3, 0], pose[:3, 1]))
                joint_config_n_p = self.js_ret.retrieve_js(
                    target_poses_9d, curr_js.cpu().numpy()
                )

                self.sim_handle.marionette_robot(joint_config_n_p)
                curr_js = torch.from_numpy(joint_config_n_p).to(DEVICE)
                curr_link_poses = self.robot_point_sampler.get_link_poses(
                    curr_js.unsqueeze(0)
                )

                # Calculate distance to goal
                curr_pose = curr_link_poses["gripper_base_target"].squeeze()
                curr_pose_9d = torch.cat(
                    (curr_pose[:3, 3], curr_pose[:3, 0], curr_pose[:3, 1])
                )
                goal_ik_dist = torch.linalg.norm(goal_pose_9d - curr_pose_9d)
                js_traj.append(joint_config_n_p)
                if goal_ik_dist < 0.05:
                    break
                elif itr == MAX_ROLLOUT_STEPS - 1:
                    print(
                        "######## Max rollout steps reached --- Trying again with different IK ########"
                    )
                    return 0
        self.start_eef.append(np.concatenate(start_eef))
        self.end_eef.append(np.concatenate(end_eef))
        self.js_traj.append(js_traj)
        return 1

    def save_data(self, ds_name):
        with h5py.File(os.path.join(DATA_DIR, f"demo_{ds_name}.h5"), "w") as hf:
            js_traj_grp = hf.create_group("js_traj")
            for idx, js_traj in enumerate(self.js_traj):
                js_traj_grp.create_dataset(f"{idx}", data=js_traj)

            start_eef_grp = hf.create_group("start_eef")
            for idx, start_eef in enumerate(self.start_eef):
                start_eef_grp.create_dataset(f"{idx}", data=start_eef)

            end_eef_grp = hf.create_group("end_eef")
            for idx, end_eef in enumerate(self.end_eef):
                end_eef_grp.create_dataset(f"{idx}", data=end_eef)

        self.sim_handle.clear_scene()
