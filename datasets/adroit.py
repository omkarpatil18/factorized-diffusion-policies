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
from datasets.kitchen import KitchenDataset
from models.tools.normalizer import LinearNormalizer
from torch.utils.data import ConcatDataset

# Handle external imports
sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
import robomimic.utils.file_utils as FileUtils


class AdroitDataset(KitchenDataset):
    """Filter based on rewards"""

    def __init__(self, max_demos, env_obs_keys, rob_obs_keys, filepath, **kwargs):
        super().__init__(max_demos, env_obs_keys, rob_obs_keys, filepath, **kwargs)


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
        filepath=config.filepath,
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
    train_dataset = AdroitDataset(
        **ds_kwargs,
        filter_by_attribute=train_filter_by_attribute,
        env_obs_keys=config.env_obs_keys,
        rob_obs_keys=config.rob_obs_keys,
    )

    valid_dataset = AdroitDataset(
        **ds_kwargs,
        filter_by_attribute=valid_filter_by_attribute,
        env_obs_keys=config.env_obs_keys,
        rob_obs_keys=config.rob_obs_keys,
    )

    return train_dataset, valid_dataset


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
