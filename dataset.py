import os
import h5py
import numpy as np
from torch.utils.data import Dataset


class DanceDataset(Dataset):
    def __init__(self, filepath, obs_h, act_h):
        """
        Args:
            filepath (str): Path to the HDF5 file containing the dataset.
            obs_h (int): Number of observation steps.
            act_h (int): Number of action steps.
        """
        self.obs_h = obs_h
        self.act_h = act_h

        with h5py.File(filepath, "r") as f:
            self.js_traj_grp = f["js_traj"]
            self.eef_pose_grp = f["eef_pose"]
            self.dt = f["meta/dt"][()]
            self.actuator_ids = f["meta/actuator_ids"][()]

    def __len__(self):
        return len(self.js_traj_grp)

    def __getitem__(self, idx):
        js_traj = self.js_traj_grp[str(idx)][()]
        eef_pose = self.eef_pose_grp[str(idx)][()]
        traj_len = js_traj.shape[0]
        start_ts = np.random.randint(self.obs_h, traj_len - self.act_h)
        js_traj = js_traj[start_ts - self.obs_h : start_ts + self.act_h]
        eef_pose = eef_pose[start_ts - self.obs_h : start_ts + self.act_h]
        return {"js_traj": js_traj, "eef_pose": eef_pose}
