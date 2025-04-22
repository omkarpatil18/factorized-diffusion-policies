import os
import sys
import cv2
import numpy as np
import hydra
import pathlib
import h5py
from omegaconf import OmegaConf
from types import SimpleNamespace
import torch.utils.data
from contextlib import contextmanager
import torch.nn.functional as F

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME, set_seed

sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
from models.tools.normalizer import LinearNormalizer
import robomimic.utils.log_utils as LogUtils
import robomimic.utils.tensor_utils as TensorUtils


class RealRobotDataset(torch.utils.data.Dataset):
    """Real robot dataset"""

    def __init__(
        self,
        hdf5_path,
        dataset_keys,
        max_demos,
        env_obs_keys,
        rob_obs_keys,
        mm,
        camera_names,
        frame_stack=1,
        seq_length=1,
        pad_frame_stack=True,
        pad_seq_length=True,
        get_pad_mask=False,
        hdf5_cache_mode=None,
        hdf5_use_swmr=True,
        hdf5_normalize_obs=False,
    ):
        self.hdf5_path = os.path.expanduser(hdf5_path)
        self.hdf5_use_swmr = hdf5_use_swmr
        self.hdf5_normalize_obs = hdf5_normalize_obs
        self._hdf5_file = None
        self.max_demos = max_demos
        self.env_obs_keys = env_obs_keys
        self.rob_obs_keys = rob_obs_keys
        self.mm = mm
        self.camera_names = camera_names
        self.rob_obs_keys = rob_obs_keys

        assert hdf5_cache_mode in ["all", "low_dim", None]
        self.hdf5_cache_mode = hdf5_cache_mode

        # get all keys that needs to be fetched
        self.dataset_keys = tuple(dataset_keys)

        self.n_frame_stack = frame_stack
        assert self.n_frame_stack >= 1

        self.seq_length = seq_length
        assert self.seq_length >= 1
        self.pad_seq_length = pad_seq_length
        self.pad_frame_stack = pad_frame_stack
        self.get_pad_mask = get_pad_mask

        self.load_demo_info()

        # maybe store dataset in memory for fast access
        if self.hdf5_cache_mode in ["all", "low_dim"]:
            if self.hdf5_cache_mode == "low_dim":
                # fetch images lazily
                self.keys_in_memory = set(
                    self.dataset_keys + self.rob_obs_keys + self.env_obs_keys
                )
                self.hdf5_cache = self.load_dataset_in_memory(
                    demo_list=self.demos,
                    hdf5_file=self.hdf5_file,
                    keys_in_memory=self.keys_in_memory,
                )

            if self.hdf5_cache_mode == "all":
                # cache getitem calls for even more speedup. We don't do this for
                # "low-dim" since image observations require calls to getitem anyways.
                print("SequenceDataset: caching get_item calls...")
                self.getitem_cache = [
                    self.get_item(i) for i in LogUtils.custom_tqdm(range(len(self)))
                ]
                # don't need the previous cache anymore
                del self.hdf5_cache
                self.hdf5_cache = None
        else:
            self.hdf5_cache = None

        self.close_and_delete_hdf5_handle()

    @property
    def hdf5_file(self):
        """
        This property allows for a lazy hdf5 file open.
        """
        if self._hdf5_file is None:
            self._hdf5_file = h5py.File(
                self.hdf5_path, "r", swmr=self.hdf5_use_swmr, libver="latest"
            )
        return self._hdf5_file

    def close_and_delete_hdf5_handle(self):
        """
        Maybe close the file handle.
        """
        if self._hdf5_file is not None:
            self._hdf5_file.close()
        self._hdf5_file = None

    @contextmanager
    def hdf5_file_opened(self):
        """
        Convenient context manager to open the file on entering the scope
        and then close it on leaving.
        """
        should_close = self._hdf5_file is None
        yield self.hdf5_file
        if should_close:
            self.close_and_delete_hdf5_handle()

    def __del__(self):
        self.close_and_delete_hdf5_handle()

    def __len__(self):
        """
        Ensure that the torch dataloader will do a complete pass through all sequences in
        the dataset before starting a new iteration.
        """
        return self.total_num_sequences

    def load_dataset_in_memory(self, demo_list, hdf5_file, keys_in_memory):
        """
        Loads the hdf5 dataset into memory, preserving the structure of the file. Note that this
        differs from `self.getitem_cache`, which, if active, actually caches the outputs of the
        `getitem` operation.

        Args:
            demo_list (list): list of demo keys, e.g., 'demo_0'
            hdf5_file (h5py.File): file handle to the hdf5 dataset.
            keys_in_memory (list, tuple): keys to fetch, e.g., 'actions'
        Returns:
            all_data (dict): dictionary of loaded data.
        """
        all_data = dict()
        print("SequenceDataset: loading dataset into memory...")
        for ep in LogUtils.custom_tqdm(demo_list):
            all_data[ep] = {}
            all_data[ep]["attrs"] = {}
            all_data[ep]["attrs"]["num_samples"] = len(
                hdf5_file["data/{}".format(ep)][self.rob_obs_keys[0]]
            )
            # get obs
            for k in keys_in_memory:
                if k == "joint_states":
                    # all_data[ep][k] = threshold_gripper(
                    #     np.array(hdf5_file["data/{}/{}".format(ep, k)][()])[:, 0, :]
                    # )
                    all_data[ep][k] = np.array(
                        hdf5_file["data/{}/{}".format(ep, k)][()]
                    )[:, 0, :]
                else:
                    all_data[ep][k] = np.array(
                        hdf5_file["data/{}/{}".format(ep, k)][()]
                    )
        return all_data

    def load_demo_info(self, demos=None):
        """
        Args:
            filter_by_attribute (str): if provided, use the provided filter key
                to select a subset of demonstration trajectories to load

            demos (list): list of demonstration keys to load from the hdf5 file. If
                omitted, all demos in the file (or under the @filter_by_attribute
                filter key) are used.
        """
        # filter demo trajectory by mask
        if demos is not None:
            self.demos = demos
        else:
            self.demos = list(self.hdf5_file["data"].keys())

        # only take max number of demos; don't shuffle
        # random.shuffle(self.demos)
        self.demos = self.demos[: self.max_demos]

        # sort demo keys
        inds = np.argsort([int(elem[5:]) for elem in self.demos])
        self.demos = [self.demos[i] for i in inds]
        self.n_demos = len(self.demos)

        # keep internal index maps to know which transitions belong to which demos
        self._index_to_demo_id = dict()  # maps every index to a demo id
        self._demo_id_to_start_indices = dict()  # gives start index per demo id
        self._demo_id_to_demo_length = dict()

        # determine index mapping
        self.total_num_sequences = 0
        for ep in self.demos:
            demo_length = len(
                self.hdf5_file["data/{}".format(ep)][self.rob_obs_keys[0]]
            )
            self._demo_id_to_start_indices[ep] = self.total_num_sequences
            self._demo_id_to_demo_length[ep] = demo_length

            num_sequences = demo_length
            # determine actual number of sequences taking into account whether to pad for frame_stack and seq_length
            if not self.pad_frame_stack:
                num_sequences -= self.n_frame_stack - 1
            if not self.pad_seq_length:
                num_sequences -= self.seq_length - 1

            if self.pad_seq_length:
                assert demo_length >= 1  # sequence needs to have at least one sample
                num_sequences = max(num_sequences, 1)
            else:
                assert (
                    num_sequences >= 1
                )  # assume demo_length >= (self.n_frame_stack - 1 + self.seq_length)

            for _ in range(num_sequences):
                self._index_to_demo_id[self.total_num_sequences] = ep
                self.total_num_sequences += 1

    def get_dataset_for_ep(self, ep, key):
        """
        Helper utility to get a dataset for a specific demonstration.
        Takes into account whether the dataset has been loaded into memory.
        """

        # check if this key should be in memory
        key_should_be_in_memory = self.hdf5_cache_mode in ["all", "low_dim"]
        if key_should_be_in_memory and key in self.keys_in_memory:
            ret = self.hdf5_cache[ep][key]
        else:
            # read from file
            hd5key = "data/{}/{}".format(ep, key)
            ret = self.hdf5_file[hd5key]
        return ret

    def __getitem__(self, index):
        """
        Fetch dataset sequence @index (inferred through internal index map), using the getitem_cache if available.
        """
        if self.hdf5_cache_mode == "all":
            return self.getitem_cache[index]
        return self.get_item(index)

    def get_low_dim_item(self, index):

        demo_id = self._index_to_demo_id[index]
        demo_start_index = self._demo_id_to_start_indices[demo_id]

        # start at offset index if not padding for frame stacking
        demo_index_offset = 0 if self.pad_frame_stack else (self.n_frame_stack - 1)
        index_in_demo = index - demo_start_index + demo_index_offset

        meta = {}
        action_seq, _ = self.get_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.dataset_keys,
            num_frames_to_stack=0,
            seq_length=self.seq_length,
        )

        # meta["action_" + "_".join(self.dataset_keys)] = np.concatenate(
        #     (
        #         [
        #             action_seq["joint_states"][:, :-1],  # leave out the gripper obs
        #             action_seq["gripper_state"],
        #         ]
        #     ),
        #     axis=1,
        # )
        for key, val in action_seq.items():
            meta["action_" + key] = val

        env_obs_seq, _ = self.get_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.env_obs_keys,
            num_frames_to_stack=self.n_frame_stack - 1,
            seq_length=1,
        )
        rob_obs_seq, _ = self.get_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.rob_obs_keys,
            num_frames_to_stack=self.n_frame_stack - 1,
            seq_length=1,
        )

        # merge obs
        if len(self.env_obs_keys) > 0:
            meta["env_obs_" + "_".join(self.env_obs_keys)] = np.concatenate(
                (list(env_obs_seq.values())), axis=1
            )
        meta["rob_obs_" + "_".join(self.rob_obs_keys)] = np.concatenate(
            (list(rob_obs_seq.values())), axis=1
        )
        return meta

    def get_item(self, index):
        """Overriding implementation of getitem from SequenceDataset."""

        demo_id = self._index_to_demo_id[index]
        demo_start_index = self._demo_id_to_start_indices[demo_id]

        # start at offset index if not padding for frame stacking
        demo_index_offset = 0 if self.pad_frame_stack else (self.n_frame_stack - 1)
        index_in_demo = index - demo_start_index + demo_index_offset

        meta = self.get_low_dim_item(index)

        # get images
        if not self.mm:
            for cam in self.camera_names:
                cam_obs_seq, _ = self.get_sequence_from_demo(
                    demo_id,
                    index_in_demo=index_in_demo,
                    keys=[cam],
                    num_frames_to_stack=self.n_frame_stack - 1,
                    seq_length=1,
                )
                meta["cam_obs_" + cam] = (
                    np.moveaxis(np.array(cam_obs_seq[cam]), -1, -3) / 255.0
                )

        return meta

    def get_sequence_from_demo(
        self, demo_id, index_in_demo, keys, num_frames_to_stack=0, seq_length=1
    ):
        """
        Extract a (sub)sequence of data items from a demo given the @keys of the items.

        Args:
            demo_id (str): id of the demo, e.g., demo_0
            index_in_demo (int): beginning index of the sequence wrt the demo
            keys (tuple): list of keys to extract
            num_frames_to_stack (int): numbers of frame to stack. Seq gets prepended with repeated items if out of range
            seq_length (int): sequence length to extract. Seq gets post-pended with repeated items if out of range

        Returns:
            a dictionary of extracted items.
        """
        assert num_frames_to_stack >= 0
        assert seq_length >= 1

        demo_length = self._demo_id_to_demo_length[demo_id]
        assert index_in_demo < demo_length

        # determine begin and end of sequence
        seq_begin_index = max(0, index_in_demo - num_frames_to_stack)
        seq_end_index = min(demo_length, index_in_demo + seq_length)

        # determine sequence padding
        seq_begin_pad = max(
            0, num_frames_to_stack - index_in_demo
        )  # pad for frame stacking
        seq_end_pad = max(
            0, index_in_demo + seq_length - demo_length
        )  # pad for sequence length

        # make sure we are not padding if specified.
        if not self.pad_frame_stack:
            assert seq_begin_pad == 0
        if not self.pad_seq_length:
            assert seq_end_pad == 0

        # fetch observation from the dataset file
        seq = dict()
        for k in keys:
            data = self.get_dataset_for_ep(demo_id, k)
            seq[k] = data[seq_begin_index:seq_end_index]

        seq = TensorUtils.pad_sequence(
            seq, padding=(seq_begin_pad, seq_end_pad), pad_same=True
        )
        pad_mask = np.array(
            [0] * seq_begin_pad
            + [1] * (seq_end_index - seq_begin_index)
            + [0] * seq_end_pad
        )
        pad_mask = pad_mask[:, None].astype(bool)

        return seq, pad_mask

    def get_normalizer(self, mode="limits", **kwargs):
        normalizer = LinearNormalizer()
        data = {
            "action_" + "_".join(self.dataset_keys): [],
            "rob_obs_" + "_".join(self.rob_obs_keys): [],
        }
        if len(self.env_obs_keys) > 0:
            data["env_obs_" + "_".join(self.env_obs_keys)] = []
        # iterate over the dataset
        for seq_idx in range(len(self)):
            for key, val in self.get_low_dim_item(seq_idx).items():
                data[key].append(val)

        data = {
            key: np.array(value) for key, value in data.items()
        }  # action is already normalized
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)

        if not self.mm:
            img_keys = []
            for cam in self.camera_names:
                img_keys.append("cam_obs_" + cam)
            # use the first image in the dataset
            img_data = self.get_item(0)
            img_data = {key: img_data[key] for key in img_keys}
            normalizer.fit(data=img_data, last_n_dims=3, mode=mode, **kwargs)
        return normalizer


# code modified from robomimic
def get_datasets(**kwargs):
    config = SimpleNamespace(**kwargs)  # for attribute access
    dataset_path = os.path.join(DATA_DIR, config.folder, f"{config.filepath}.h5")

    ds_kwargs = dict(
        hdf5_path=dataset_path,
        dataset_keys=config.action_keys,
        frame_stack=config.frame_stack,
        seq_length=config.seq_length,
        pad_frame_stack=config.pad_frame_stack,
        pad_seq_length=config.pad_seq_length,
        get_pad_mask=False,
        hdf5_cache_mode=config.hdf5_cache_mode,
        hdf5_use_swmr=config.hdf5_use_swmr,
        max_demos=config.max_demos,
        mm=config.mm,
        camera_names=config.camera_names,
    )

    train_dataset = RealRobotDataset(
        **ds_kwargs,
        env_obs_keys=config.env_obs_keys,
        rob_obs_keys=config.rob_obs_keys,
    )
    return train_dataset, None


def threshold_gripper(batch, threshold=0.039):
    result = batch[:, :-1].copy()  # first 8 dims
    result[:, -1] = (batch[:, -1] >= threshold).astype(float)
    return result


def downsample_imgs(imgs, size=(96, 96)):
    return np.stack(
        [
            np.stack(
                [cv2.resize(ch, size, interpolation=cv2.INTER_LINEAR) for ch in img],
                axis=0,
            )
            for img in imgs
        ]
    )


@hydra.main(
    version_base=None,
    config_path=str(
        pathlib.Path(__file__).parent.parent.joinpath("config").joinpath("datasets")
    ),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    set_seed(42)
    OmegaConf.resolve(cfg)
    train_ds, test_ds = get_datasets(**cfg)
    item0 = train_ds[2]
    normalizer = train_ds.get_normalizer()
    pass


# ++max_demos=2
if __name__ == "__main__":
    main()
