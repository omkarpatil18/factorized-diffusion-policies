import os
import h5py
import numpy as np
from torch.utils.data import Dataset
from models.tools.normalizer import LinearNormalizer
from utils.misc import DATA_DIR


data_keys = ["js"]  # , "eef"]
metadata_keys = ["dt", "actuator_ids"]


class MotionDataset(Dataset):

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
                item[f"obs_{key}"] = self.data[key][idx][
                    max(start_ts - self.n_obs_steps, 0) : start_ts
                ]
                # add padding
                deficit = self.n_obs_steps - item[f"obs_{key}"].shape[0]
                if deficit > 0:
                    item[f"obs_{key}"] = np.pad(
                        item[f"obs_{key}"],
                        pad_width=((deficit, 0), (0, 0)),
                        constant_values=0,
                    )

                item[f"action_{key}"] = self.data[key][idx][
                    action_ts : (action_ts + self.n_action_steps)
                ]
        else:
            for key in data_keys:
                item[f"obs_{key}"] = self.data[key][idx][: self.max_traj_len]
                item[f"action_{key}"] = self.data[key][idx][: self.max_traj_len]
        return item

    def get_normalizer(self, mode="limits", **kwargs):
        data = {"action_" + key: [] for key in data_keys}
        data = {**data, **{"obs_" + key: [] for key in data_keys}}
        for seq_idx in range(len(self)):
            for key, val in self[seq_idx].items():
                data[key].append(val)
        data = {key: np.array(value) for key, value in data.items()}

        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer


def get_datasets(
    filepath,
    folder,
    n_obs_steps,
    n_action_steps,
    obs_as_cond=True,
    max_traj_len=105,
    datapoints=None,
    **kwargs,
):
    data = {}
    with h5py.File(os.path.join(DATA_DIR, folder, filepath), "r") as f:
        datapoints = (
            min(datapoints, len(f[data_keys[0]]))
            if datapoints
            else len(f[data_keys[0]])
        )
        print(f"### Working with {datapoints} datapoints ###")
        for key in data_keys:
            data[key] = []
            for i in range(datapoints):
                data[key].append(np.array(f[key][f"{i}"]))
            clean_data = []
            discarded = []
            for i in range(len(data[key])):
                if len(data[key][i]) >= 105:
                    clean_data.append(data[key][i])
                else:
                    discarded.append(i)
            print(f"Discarding {len(discarded)} data points: {discarded}")
            data[key] = np.array(clean_data)

    dataset_len = len(data[data_keys[0]])
    # mask = np.random.rand(dataset_len) < 0.8
    mask = np.full(dataset_len, False)
    mask[:int(dataset_len*0.8)] = True
    np.random.shuffle(mask)
    train_data = {key: data[key][mask] for key in data_keys}
    val_data = {key: data[key][~mask] for key in data_keys}

    train_dataset = MotionDataset(
        train_data, n_obs_steps, n_action_steps, obs_as_cond, max_traj_len
    )
    val_dataset = MotionDataset(
        val_data, n_obs_steps, n_action_steps, obs_as_cond, max_traj_len
    )
    return train_dataset, val_dataset
