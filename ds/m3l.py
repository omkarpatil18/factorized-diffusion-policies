import os
import re
import h5py
import numpy as np
from types import SimpleNamespace
from typing import Tuple

# local imports
from .rl_bench import RLBenchDataset
from models.tools.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from utils.misc import DATA_DIR, HOME




def _resolve_h5_path(folder: str, filepath: str) -> str:
    # Only look in ${HOME}/datasets/compositional_robotics/m3l/
    base_home_m3l = os.path.join(HOME, "datasets/compositional_robotics", "m3l")
    has_ext = filepath.endswith(".h5") or filepath.endswith(".hdf5")
    candidates = []
    if has_ext:
        candidates.append(os.path.join(base_home_m3l, filepath))
    else:
        candidates.append(os.path.join(base_home_m3l, f"{filepath}.h5"))
        candidates.append(os.path.join(base_home_m3l, f"{filepath}.hdf5"))

    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Could not resolve dataset file for folder='{folder}', filepath='{filepath}'. Tried: {candidates}"
    )


def get_datasets(**kwargs) -> Tuple[RLBenchDataset, RLBenchDataset]:
    """
    Build train/val datasets for M3L from an HDF5 file with groups 'traj_XXXXX'.

    Expects each trajectory group to contain:
      - 'images': (T, H, W, 3)
      - 'tactile_left': (T, 3, Ht, Wt)
      - 'tactile_right': (T, 3, Ht, Wt)
      - 'actions': (T, A)

    Returns RLBenchDataset instances to reuse sequence stacking and normalization.
    """
    cfg = SimpleNamespace(**kwargs)

    # camera names used as visual modalities (processed by image encoder)
    camera_names = getattr(cfg, "camera_names", ["image", "tactile_left", "tactile_right"])  # default

    # resolve file path
    h5_path = _resolve_h5_path(cfg.folder, cfg.filepath)

    # Prepare storage similar to RLBenchDataset
    low_dim_keys = list(set([*cfg.action_keys, *cfg.rob_obs_keys, *cfg.env_obs_keys]))
    data = {key: [] for key in low_dim_keys}
    data["path"] = []
    if not cfg.mm:
        for cam in camera_names:
            data[cam] = []

    # Read HDF5 and populate per-episode arrays
    with h5py.File(h5_path, "r") as f:
        traj_keys = sorted([k for k in f.keys() if re.match(r"^traj_\d+", k)])
        for k in traj_keys:
            g = f[k]
            # actions
            if "actions" not in g:
                continue  # skip malformed
            a = np.asarray(g["actions"], dtype=np.float32)

            # visuals
            imgs = g.get("images")
            tact_l = g.get("tactile_left")
            tact_r = g.get("tactile_right")
            need_qpos = ("qpos" in getattr(cfg, "rob_obs_keys", []))
            qpos = g.get("qpos") if need_qpos else None

            T = a.shape[0]

            # camera tensors: channel-first, float32 in [0,1] if possible
            if not cfg.mm:
                if "image" in camera_names and imgs is not None:
                    im = np.asarray(imgs, dtype=np.float32)  # (T,H,W,3), RGB
                    if im.max() > 1.0:
                        im = im / 255.0
                    im = np.einsum("t h w c -> t c h w", im)
                    data["image"].append(im)
                if "tactile_left" in camera_names and tact_l is not None:
                    tl = np.asarray(tact_l, dtype=np.float32)  # (T,3,Ht,Wt) or (3,Ht,Wt)?
                    if tl.ndim == 3:
                        # stored as (3,Ht,Wt) without time -> tile to T if possible
                        tl = np.tile(tl[None, ...], (T, 1, 1, 1))
                    data["tactile_left"].append(tl)
                if "tactile_right" in camera_names and tact_r is not None:
                    tr = np.asarray(tact_r, dtype=np.float32)
                    if tr.ndim == 3:
                        tr = np.tile(tr[None, ...], (T, 1, 1, 1))
                    data["tactile_right"].append(tr)

            # finally actions
            data["actions"].append(a)
            data["path"].append(k)
            # env obs: qpos (xyz)
            if qpos is not None:
                q = np.asarray(qpos, dtype=np.float32)
                if q.ndim == 1:
                    q = np.tile(q[None, ...], (T, 1))
                # ensure data key exists based on config
                if "qpos" not in data:
                    data["qpos"] = []
                data["qpos"].append(q[:, :3]) # xyz

    # validate consistency
    dataset_len = len(data["actions"])
    if dataset_len == 0:
        raise RuntimeError(f"No trajectories found in {h5_path}")

    # train/val split (80/20), preserve order for reproducibility
    mask = np.zeros(dataset_len, dtype=bool)
    mask[: int(dataset_len * 0.8)] = True

    def sel(d, m):
        return [x for x, keep in zip(d, m) if keep]

    train_data = {k: sel(v, mask) if k != "path" else sel(v, mask) for k, v in data.items()}
    val_data = {k: sel(v, ~mask) if k != "path" else sel(v, ~mask) for k, v in data.items()}

    # few-shot: limit number of training demos if specified
    train_len = len(train_data["actions"])
    if getattr(cfg, "max_demos", None):
        k = min(int(cfg.max_demos), train_len)
        # Simple slicing keeps the first k episodes consistently across all keys
        for key in list(train_data.keys()):
            train_data[key] = train_data[key][:k]

    # cap val set to half of the train set size (by episodes)
    train_len_eff = len(train_data["actions"])
    val_cap = train_len_eff // 2
    if val_cap > 0:
        for key in list(val_data.keys()):
            val_data[key] = val_data[key][:val_cap]

    # build dataset instances
    ds_kwargs = dict(
        action_keys=cfg.action_keys,
        frame_stack=cfg.frame_stack,
        seq_length=cfg.seq_length,
        pad_frame_stack=cfg.pad_frame_stack,
        pad_seq_length=cfg.pad_seq_length,
        get_pad_mask=False,
        cache_mode=cfg.cache_mode,
        env_obs_keys=cfg.env_obs_keys,
        rob_obs_keys=cfg.rob_obs_keys,
        mm=cfg.mm,
        camera_names=camera_names,
    )
    train_dataset = M3LDataset(train_data, **ds_kwargs)
    val_dataset = M3LDataset(val_data, **ds_kwargs)
    return train_dataset, val_dataset


class M3LDataset(RLBenchDataset):
    """RLBench-style dataset with identity normalizer (no normalization)."""

    def get_normalizer(self, mode: str = "limits", **kwargs):  # mode ignored
        normalizer = LinearNormalizer()

        # determine keys like RLBenchDataset.get_normalizer
        low_dim_keys = ["action_" + "_".join(self.action_keys)]
        if len(self.rob_obs_keys) > 0:
            low_dim_keys.append("rob_obs_" + "_".join(self.rob_obs_keys))
        if len(self.env_obs_keys) > 0:
            low_dim_keys.append("env_obs_" + "_".join(self.env_obs_keys))
        img_keys = []
        if not self.mm:
            for cam in self.camera_names:
                img_keys.append("cam_obs_" + cam)

        # fetch one sample to infer dimensions per key
        if len(self) == 0:
            return normalizer  # empty dataset; return uninitialized
        sample = self[0]

        def _set_identity_for_key(key: str):
            if key not in sample:
                return
            arr = sample[key]
            # infer flattened feature dimension
            if arr.ndim >= 2:
                if key in img_keys and arr.ndim >= 4:
                    # shape: (T, C, H, W)
                    c, h, w = arr.shape[-3:]
                    dim = int(c * h * w)
                else:
                    # low-dim: (..., D)
                    dim = int(arr.shape[-1])
            else:
                dim = int(arr.size)

            # build manual identity params
            import torch

            scale = torch.ones(dim, dtype=torch.float32)
            offset = torch.zeros(dim, dtype=torch.float32)
            input_stats = {
                "min": torch.full((dim,), -1.0, dtype=torch.float32),
                "max": torch.full((dim,), 1.0, dtype=torch.float32),
                "mean": torch.zeros(dim, dtype=torch.float32),
                "std": torch.ones(dim, dtype=torch.float32),
            }
            single = SingleFieldLinearNormalizer.create_manual(
                scale=scale, offset=offset, input_stats_dict=input_stats
            )
            normalizer[key] = single

        for k in low_dim_keys:
            _set_identity_for_key(k)
        for k in img_keys:
            _set_identity_for_key(k)

        return normalizer
