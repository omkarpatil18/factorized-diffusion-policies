import os
import sys
import random
import numpy as np
import hydra
from omegaconf import OmegaConf
import pathlib
from types import SimpleNamespace
from copy import deepcopy

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME
from models.tools.normalizer import LinearNormalizer
from torch.utils.data import ConcatDataset

# Handle external imports
sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
from robomimic.utils.dataset import SequenceDataset
import robomimic.utils.file_utils as FileUtils


class RoboMimicDataset(SequenceDataset):
    """Custom normalization"""

    def __init__(self, max_demos, env_obs_keys, rob_obs_keys, **kwargs):
        """For few-shot learning"""
        self.max_demos = max_demos
        self.env_obs_keys = env_obs_keys
        self.rob_obs_keys = rob_obs_keys
        super().__init__(**kwargs)

    def load_demo_info(self, filter_by_attribute=None, demos=None):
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
        elif filter_by_attribute is not None:
            self.demos = [
                elem.decode("utf-8")
                for elem in np.array(
                    self.hdf5_file["mask/{}".format(filter_by_attribute)][:]
                )
            ]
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
            demo_length = self.hdf5_file["data/{}".format(ep)].attrs["num_samples"]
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

    def get_item(self, index):
        """Overriding implementation of getitem from SequenceDataset."""

        demo_id = self._index_to_demo_id[index]
        demo_start_index = self._demo_id_to_start_indices[demo_id]
        demo_length = self._demo_id_to_demo_length[demo_id]

        # start at offset index if not padding for frame stacking
        demo_index_offset = 0 if self.pad_frame_stack else (self.n_frame_stack - 1)
        index_in_demo = index - demo_start_index + demo_index_offset

        # end at offset index if not padding for seq length
        demo_length_offset = 0 if self.pad_seq_length else (self.seq_length - 1)
        end_index_in_demo = demo_length - demo_length_offset
        meta = {}
        action_seq = self.get_dataset_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.dataset_keys,
            num_frames_to_stack=0,
            seq_length=self.seq_length,
        )
        for key, val in action_seq.items():
            meta["action_" + key] = val

        env_obs_seq = self.get_obs_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.env_obs_keys,
            num_frames_to_stack=self.n_frame_stack - 1,
            seq_length=1,
            prefix="obs",
        )

        rob_obs_seq = self.get_obs_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.rob_obs_keys,
            num_frames_to_stack=self.n_frame_stack - 1,
            seq_length=1,
            prefix="obs",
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

    def get_normalizer(self, mode="limits", **kwargs):
        normalizer = LinearNormalizer()
        data = {"action_" + key: [] for key in self.dataset_keys}
        if len(self.env_obs_keys) > 0:
            data["env_obs_" + "_".join(self.env_obs_keys)] = []
        data["rob_obs_" + "_".join(self.rob_obs_keys)] = []
        for seq in self:
            for key, val in seq.items():
                if key in data:
                    data[key].append(val)
        data = {
            key: np.array(value) for key, value in data.items()
        }  # action is already normalized
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer


class RoboMimicImgDataset(RoboMimicDataset):
    """Handles img observations for robomimic"""

    def __init__(
        self, max_demos, env_obs_keys, rob_obs_keys, camera_names, mm, **kwargs
    ):
        self.mm = mm  # don't load img data when mm=true
        self.camera_names = camera_names
        super().__init__(max_demos, env_obs_keys, rob_obs_keys, **kwargs)

    def get_item(self, index):
        """Overriding implementation of getitem from SequenceDataset."""
        meta = super().get_item(index)

        # handle camera obs
        demo_id = self._index_to_demo_id[index]
        demo_start_index = self._demo_id_to_start_indices[demo_id]
        demo_index_offset = 0 if self.pad_frame_stack else (self.n_frame_stack - 1)
        index_in_demo = index - demo_start_index + demo_index_offset

        if not self.mm:
            for cam in self.camera_names:
                cam_obs_seq = self.get_obs_sequence_from_demo(
                    demo_id,
                    index_in_demo=index_in_demo,
                    keys=[cam],
                    num_frames_to_stack=self.n_frame_stack - 1,
                    seq_length=1,
                )
                meta["cam_obs_" + cam] = (
                    np.moveaxis(np.array(cam_obs_seq[cam]), -1, -3) / 255.
                )

        return meta

    def get_normalizer(self, mode="limits", **kwargs):
        normalizer = LinearNormalizer()
        data = {
            "action_" + "_".join(self.dataset_keys): [],
            "rob_obs_" + "_".join(self.rob_obs_keys): [],
        }
        if len(self.env_obs_keys) > 0:
            data["env_obs_" + "_".join(self.env_obs_keys)] = []
        low_dim_keys = list(data.keys())
        img_keys = []
        for cam in self.camera_names:
            img_keys.append("cam_obs_" + cam)
            data[img_keys[-1]] = []

        # iterate over the dataset
        for seq_idx in range(len(self)):
            for key, val in self[seq_idx].items():
                data[key].append(val)

        # normalize
        low_dim_data = {key: np.array(data[key]) for key in low_dim_keys}
        normalizer.fit(data=low_dim_data, last_n_dims=1, mode=mode, **kwargs)

        if not self.mm:
            img_data = {key: np.array(data[key]) for key in img_keys}
            normalizer.fit(data=img_data, last_n_dims=3, mode=mode, **kwargs)

        return normalizer


# code modified from robomimic
def get_datasets(**kwargs):
    config = SimpleNamespace(**kwargs)  # for attribute access
    dataset_path = os.path.join(DATA_DIR, config.folder, f"{config.filepath}.hdf5")
    train_filter_by_attribute = config.hdf5_filter_key
    valid_filter_by_attribute = config.hdf5_validation_filter_key

    train_demo_keys = FileUtils.get_demos_for_filter_key(
        hdf5_path=os.path.expanduser(dataset_path),
        filter_key=train_filter_by_attribute,
    )
    valid_demo_keys = FileUtils.get_demos_for_filter_key(
        hdf5_path=os.path.expanduser(dataset_path),
        filter_key=valid_filter_by_attribute,
    )
    assert set(train_demo_keys).isdisjoint(set(valid_demo_keys)), (
        "training demonstrations overlap with " "validation demonstrations!"
    )
    ds_kwargs = dict(
        hdf5_path=dataset_path,
        obs_keys=set(config.env_obs_keys + config.rob_obs_keys),
        dataset_keys=config.action_keys,
        load_next_obs=config.hdf5_load_next_obs,  # whether to load next observations (s') from dataset
        frame_stack=config.frame_stack,
        seq_length=config.seq_length,
        pad_frame_stack=config.pad_frame_stack,
        pad_seq_length=config.pad_seq_length,
        get_pad_mask=False,
        goal_mode=config.goal_mode,
        hdf5_cache_mode=config.hdf5_cache_mode,
        hdf5_use_swmr=config.hdf5_use_swmr,
        hdf5_normalize_obs=config.hdf5_normalize_obs,
        max_demos=config.max_demos,
    )
    if config.visual:
        ds_kwargs["mm"] = config.mm
        ds_kwargs["camera_names"] = config.camera_names
        DS_Class = RoboMimicImgDataset
    else:
        DS_Class = RoboMimicDataset

    train_dataset = DS_Class(
        **ds_kwargs,
        filter_by_attribute=train_filter_by_attribute,
        env_obs_keys=config.env_obs_keys,
        rob_obs_keys=config.rob_obs_keys,
    )
    valid_dataset = DS_Class(
        **ds_kwargs,
        filter_by_attribute=valid_filter_by_attribute,
        env_obs_keys=config.env_obs_keys,
        rob_obs_keys=config.rob_obs_keys,
    )

    return train_dataset, valid_dataset


# for testing specify: +n_action_steps=3 +n_obs_steps=5 ++filepath=can_low_dim // --config-name kitchen
@hydra.main(
    version_base=None,
    config_path=str(
        pathlib.Path(__file__).parent.parent.joinpath("config").joinpath("datasets")
    ),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    OmegaConf.resolve(cfg)
    train_ds, test_ds = get_datasets(**cfg)
    item0 = train_ds[0]
    normalizer = train_ds.get_normalizer()
    pass


if __name__ == "__main__":
    main()
