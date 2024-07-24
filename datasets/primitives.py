import os
import h5py
import numpy as np
from torch.utils.data import Dataset
from model.tools.normalizer import LinearNormalizer
from utils.misc import DATA_DIR


data_keys = ["js", "eef"]
metadata_keys = ["dt", "actuator_ids"]


class PrimitivesDataset(Dataset):

    def __init__(self, data, n_obs_steps, n_action_steps, obs_as_cond, max_traj_len):
        """
        Args:
            filepath (str): Path to the HDF5 file containing the dataset.
                n_obs_steps (int): Number of observation steps.
            n_action_steps (int): Number of action steps.
            obs_as_cond (bool): Whether to use the observation as global conditioning.
            max_traj_len (int): Maximum length of the trajectory.
        """
        self.data = data
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.obs_as_cond = obs_as_cond
        self.max_traj_len = max_traj_len

    def __len__(self):
        return len(self.data[data_keys[0]])

    def __getitem__(self, idx):
        """Todo: Shift the heavy-lifting to init"""
        item = {}
        if self.obs_as_cond:
            if self.n_action_steps == self.max_traj_len:
                start_ts = self.n_obs_steps
                action_ts = 0
            else:
                start_ts = np.random.randint(
                    0, len(self.data[data_keys[0]][idx]) - self.n_action_steps
                )  # start action here
                action_ts = start_ts

            for key in data_keys:
                item[f"{key}_obs"] = self.data[key][idx][
                    max(start_ts - self.n_obs_steps, 0) : start_ts
                ]
                # add padding
                deficit = self.n_obs_steps - item[f"{key}_obs"].shape[0]
                if deficit > 0:
                    item[f"{key}_obs"] = np.pad(
                        item[f"{key}_obs"],
                        pad_width=((deficit, 0), (0, 0)),
                        constant_values=0,
                    )

                item[f"{key}_action"] = self.data[key][idx][
                    action_ts : (action_ts + self.n_action_steps)
                ]
        else:
            for key in data_keys:
                item[f"{key}_obs"] = self.data[key][idx][: self.max_traj_len]
                item[f"{key}_action"] = self.data[key][idx][: self.max_traj_len]
        return item

    def get_normalizer(self, mode="limits", **kwargs):
        normalizer = LinearNormalizer()
        normalizer.fit(data=self.data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer


def get_datasets(
    filepath, n_obs_steps, n_action_steps, obs_as_cond, max_traj_len, **kwargs
):
    data = {}
    with h5py.File(os.path.join(DATA_DIR, filepath), "r") as f:
        for key in data_keys:
            data[key] = []
            for i in range(len(f[key])):
                data[key].append(np.array(f[key][f"{i}"]))
            clean_data = []
            discarded = []
            for i in range(len(data[key])):
                if len(data[key][i])==111:
                    clean_data.append(data[key][i])
                else:    
                    discarded.append(i)        
            print(f"Discarding {len(discarded)} data points: {discarded}")
            data[key] = np.array(clean_data)
        # for key in metadata_keys:
        #     data[key] = f[f"meta/{key}"][()]

    dataset_len = len(data[data_keys[0]])
    mask = np.random.rand(dataset_len) < 0.8
    train_data = {key: data[key][mask] for key in data_keys}
    val_data = {key: data[key][~mask] for key in data_keys}
    # for key in metadata_keys:
    #     train_data[key] = data[key]
    #     val_data[key] = data[key]
    train_dataset = PrimitivesDataset(
        train_data, n_obs_steps, n_action_steps, obs_as_cond, max_traj_len
    )
    val_dataset = PrimitivesDataset(
        val_data, n_obs_steps, n_action_steps, obs_as_cond, max_traj_len
    )
    return train_dataset, val_dataset
