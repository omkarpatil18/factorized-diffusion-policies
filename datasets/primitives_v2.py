import os
import sys
import h5py
import numpy as np
import hydra
import pathlib
from omegaconf import OmegaConf
from types import SimpleNamespace

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from datasets.trajectory import TrajectoryDataset
from utils.misc import DATA_DIR, set_seed


def get_datasets(**kwargs):
    cfg = SimpleNamespace(**kwargs)  # for attribute access
    data = {}
    fetch_keys = cfg.action_keys + cfg.obs_keys
    with h5py.File(os.path.join(DATA_DIR, cfg.folder, cfg.filepath), "r") as f:
        for key in fetch_keys:
            data[key] = []
            for i in range(len(f[key])):
                data[key].append(np.array(f[key][f"{i}"]))
            data[key] = np.array(data[key])

    dataset_len = len(data[fetch_keys[0]])
    # mask = np.random.rand(dataset_len) < 0.8
    mask = np.full(dataset_len, False)
    mask[:int(dataset_len*0.8)] = True
    np.random.shuffle(mask)
    train_data = {key: data[key][mask] for key in fetch_keys}
    val_data = {key: data[key][~mask] for key in fetch_keys}

    ds_kwargs = dict(
        obs_keys=cfg.obs_keys,
        action_keys=cfg.action_keys,
        frame_stack=cfg.frame_stack,
        seq_length=cfg.seq_length,
        pad_frame_stack=cfg.pad_frame_stack,
        pad_seq_length=cfg.pad_seq_length,
        get_pad_mask=False,
        cache_mode=cfg.cache_mode,
    )
    train_dataset = TrajectoryDataset(train_data, **ds_kwargs)
    val_dataset = TrajectoryDataset(val_data, **ds_kwargs)
    return train_dataset, val_dataset


# for testing specify: +n_action_steps=3 +n_obs_steps=5 ++traj.generator.key=line_x
@hydra.main(
    version_base=None,
    config_path=str(
        pathlib.Path(__file__).parent.parent.joinpath("config").joinpath("datasets")
    ),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    set_seed(42)
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)
    train_ds, test_ds = get_datasets(**cfg)
    item0 = train_ds[0]
    normalizer = train_ds.get_normalizer()
    pass


if __name__ == "__main__":
    main()
