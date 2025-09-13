import os
from os import listdir
from os.path import join, isfile
import einops
import torch
import cv2
import sys
import pickle
import itertools
import numpy as np
import hydra
from omegaconf import OmegaConf
import pathlib
from types import SimpleNamespace
from torch.utils.data import Dataset
from tqdm import tqdm
import dgl.geometry as dgl_geo

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME, set_seed, get_model_ckpt
from models.tools.normalizer import LinearNormalizer
from th_datasets.rl_bench import RLBenchDataset

sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
import robomimic.utils.log_utils as LogUtils
import robomimic.utils.tensor_utils as TensorUtils


class PcdRLBenchDataset(RLBenchDataset):

    def __init__(
        self,
        data,
        env_obs_keys,
        rob_obs_keys,
        action_keys,
        frame_stack=1,
        seq_length=1,
        pad_frame_stack=True,
        pad_seq_length=True,
        get_pad_mask=False,
        cache_mode=None,
        mm=False,
        camera_names=...,
        pcd_only=False,
        rgb_pcd_only=True,
        pcd_names: list = [],
    ):
        self.pcd_names = pcd_names
        self.pcd_only = pcd_only
        self.rgb_pcd_only = rgb_pcd_only
        super().__init__(
            data,
            env_obs_keys,
            rob_obs_keys,
            action_keys,
            frame_stack,
            seq_length,
            pad_frame_stack,
            pad_seq_length,
            get_pad_mask,
            cache_mode,
            mm,
            camera_names,
        )

    def get_item(self, index):
        """
        Main implementation of getitem when not using cache.
        """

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
        # handle actions
        action_seq = self.get_key_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.action_keys,
            num_frames_to_stack=0,
            seq_length=self.seq_length,
        )
        meta["action_" + "_".join(self.action_keys)] = np.concatenate(
            (list(action_seq.values())), axis=1
        )

        # handle obs
        env_obs_seq = self.get_key_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.env_obs_keys,
            num_frames_to_stack=self.n_frame_stack - 1,
            seq_length=1,
        )
        rob_obs_seq = self.get_key_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.rob_obs_keys,
            num_frames_to_stack=self.n_frame_stack - 1,
            seq_length=1,
        )
        if len(self.env_obs_keys) > 0:
            meta["env_obs_" + "_".join(self.env_obs_keys)] = np.concatenate(
                (list(env_obs_seq.values())), axis=1
            )
        meta["rob_obs_" + "_".join(self.rob_obs_keys)] = np.concatenate(
            (list(rob_obs_seq.values())), axis=1
        )

        # handle camera obs
        if (not self.mm) and (not self.pcd_only):
            for cam in self.camera_names:
                if cam.replace("rgb", "point_cloud") in self.pcd_names:
                    rgb_obs_seq = self.get_key_sequence_from_demo(
                        demo_id,
                        index_in_demo=index_in_demo,
                        keys=["rgb_" + cam],
                        num_frames_to_stack=self.n_frame_stack - 1,
                        seq_length=1,
                    )
                    meta["rgb_obs_" + cam] = np.array(rgb_obs_seq["rgb_" + cam])

            # also send the whole img
            if not self.rgb_pcd_only:
                for cam in self.camera_names:
                    cam_obs_seq = self.get_key_sequence_from_demo(
                        demo_id,
                        index_in_demo=index_in_demo,
                        keys=["cam_" + cam],
                        num_frames_to_stack=self.n_frame_stack - 1,
                        seq_length=1,
                    )
                    meta["cam_obs_" + cam] = np.array(cam_obs_seq["cam_" + cam])

        # get pcd data
        for pcd_name in self.pcd_names:
            meta["pcd_obs_" + pcd_name] = self.get_key_sequence_from_demo(
                demo_id,
                index_in_demo=index_in_demo,
                keys=[pcd_name],
                num_frames_to_stack=self.n_frame_stack - 1,
                seq_length=1,
            )[pcd_name]

        return meta

    def get_normalizer(self, mode="limits", **kwargs):
        normalizer = LinearNormalizer()
        data = {
            "action_" + "_".join(self.action_keys): [],
            "rob_obs_" + "_".join(self.rob_obs_keys): [],
        }
        if len(self.env_obs_keys) > 0:
            data["env_obs_" + "_".join(self.env_obs_keys)] = []
        low_dim_keys = list(data.keys())

        rgb_keys = []
        for cam in self.camera_names:
            if cam.replace("rgb", "point_cloud") in self.pcd_names:
                rgb_keys.append("rgb_obs_" + cam)
                data[rgb_keys[-1]] = []

        if not self.rgb_pcd_only:
            cam_keys = []
            for cam in self.camera_names:
                cam_keys.append("cam_obs_" + cam)
                data[cam_keys[-1]] = []

        pcd_keys = []
        for pcd_name in self.pcd_names:
            pcd_keys.append("pcd_obs_" + pcd_name)
            data[pcd_keys[-1]] = []

        # iterate over the dataset
        for seq_idx in range(len(self)):
            for key, val in self[seq_idx].items():
                data[key].append(val)

        # normalize
        low_dim_data = {key: np.array(data[key]) for key in low_dim_keys}
        normalizer.fit(data=low_dim_data, last_n_dims=1, mode=mode, **kwargs)

        if (not self.mm) and (not self.pcd_only):
            rgb_data = {key: np.array(data[key]) for key in rgb_keys}
            normalizer.fit(data=rgb_data, last_n_dims=1, mode=mode, **kwargs)

            if not self.rgb_pcd_only:
                img_data = {key: np.array(data[key]) for key in cam_keys}
                normalizer.fit(data=img_data, last_n_dims=3, mode=mode, **kwargs)

        pcd_data = {key: np.array(data[key]) for key in pcd_keys}  # already a tensor
        normalizer.fit(data=pcd_data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer


def get_datasets(**kwargs):
    cfg = SimpleNamespace(**kwargs)  # for attribute access
    device = torch.device(cfg.device)

    # init the storage
    low_dim_keys = list(set([*cfg.env_obs_keys, *cfg.rob_obs_keys, *cfg.action_keys]))
    data = {key: [] for key in low_dim_keys}  # store all data here
    if (not cfg.mm) and (not cfg.pcd_only):
        for cam in cfg.camera_names:
            if cam.replace("rgb", "point_cloud") in cfg.pcd_names:
                data["rgb_" + cam] = []
        if not cfg.rgb_pcd_only:
            for cam in cfg.camera_names:
                data["cam_" + cam] = []

    for pcd_name in cfg.pcd_names:
        data[pcd_name] = []

    if cfg.pcd_noise:
        print(f"XXX Adding pcd noise with std {cfg.pcd_noise}")
    else:
        print("XXX No pcd noise")

    data["path"] = []
    skipped = 0
    task_folder = join(DATA_DIR, cfg.folder.replace("_", ""), cfg.filepath)
    for dir in listdir(task_folder):  # variations
        eps_path = join(task_folder, dir, "episodes")
        with tqdm(total=len(listdir(eps_path))) as pbar:
            for ep in listdir(eps_path):  # episodes
                try:
                    if skipped < cfg.skip_data:
                        skipped += 1
                        continue
                    ep_path = join(eps_path, ep)
                    data["path"].append(ep_path)

                    # store samples inds to get rgb
                    sampled_inds_dict = {}

                    # read pkl file for low dim info and pcd
                    with open(join(ep_path, "low_dim_obs.pkl"), "rb") as f:
                        low_dim_obs = pickle.load(f)
                        for key in low_dim_keys:
                            data[key].append([])
                        for pcd_name in cfg.pcd_names:
                            data[pcd_name].append([])

                        for obs in low_dim_obs._observations:
                            for key in low_dim_keys:
                                data[key][-1].append(obs.__dict__[key])
                            for pcd_name in cfg.pcd_names:
                                data[pcd_name][-1].append(obs.__dict__[pcd_name])

                        for key in low_dim_keys:
                            data[key][-1] = np.array(data[key][-1])
                            if len(data[key][-1].shape) < 2:
                                data[key][-1] = np.expand_dims(data[key][-1], axis=1)
                        for pcd_name in cfg.pcd_names:
                            pcd_data = np.array(data[pcd_name][-1])
                            context_features = einops.rearrange(
                                torch.tensor(pcd_data, device=device),
                                "t x y c -> t (x y) c",
                            )
                            if cfg.pcd_noise:
                                context_features = add_isotropic_noise(
                                    context_features, noise_std=cfg.pcd_noise
                                )

                            # sample the pcd
                            sampled_inds = dgl_geo.farthest_point_sampler(
                                context_features, 1024
                            ).long()
                            expanded_sampled_inds = sampled_inds.unsqueeze(-1).expand(
                                -1, -1, 3
                            )
                            sampled_inds_dict[pcd_name.replace("point_cloud", "")] = (
                                expanded_sampled_inds
                            )
                            sampled_context_features = torch.gather(
                                context_features, 1, expanded_sampled_inds
                            ).float()
                            data[pcd_name][-1] = (
                                sampled_context_features.detach().cpu().numpy()
                            )

                    if (not cfg.mm) and (not cfg.pcd_only):
                        for cam in cfg.camera_names:  # cameras
                            cam_folder = join(ep_path, cam)
                            cam_imgs = sorted(
                                [
                                    join(cam_folder, f)
                                    for f in listdir(cam_folder)
                                    if isfile(join(cam_folder, f))
                                ],
                                key=lambda x: int(x.rsplit("/")[-1].replace(".png", "")),
                            )
                            rgb_img_array = []
                            for img in cam_imgs:
                                im = np.asarray(cv2.imread(img), dtype=np.float32)
                                rgb_img_array.append(im / 255)
                            rgb_img_array = np.array(rgb_img_array)

                            if cam.replace("rgb", "point_cloud") in cfg.pcd_names:
                                T, H, W, C = rgb_img_array.shape
                                rgb_array = np.take_along_axis(
                                    rgb_img_array.reshape(T, -1, C),
                                    indices=sampled_inds_dict[cam.replace("rgb", "")]
                                    .detach()
                                    .cpu()
                                    .numpy(),
                                    axis=1,
                                )
                                data["rgb_" + cam].append(rgb_array)

                            # send the whole img, not just the sampled values
                            if not cfg.rgb_pcd_only:
                                cam_array = np.einsum(
                                    "t h w c -> t c h w", rgb_img_array
                                )  # channel last
                                data["cam_" + cam].append(cam_array)
                except Exception as e:
                    print(f"!! Warning !! Corrupted episode {ep}: {e}")
                    continue
                pbar.update(1)

            # validate the data
            # cmd file num check: du -a | sed '/.*\.\/.*\/.*/!d' | cut -d/ -f2 | sort | uniq -c
            dataset_len = len(data[low_dim_keys[0]])
            for i in range(dataset_len):
                ep_len = len(data[low_dim_keys[0]][i])
                for key in data.keys():
                    if key != "path":
                        assert (
                            len(data[key][i]) == ep_len
                        ), f"unequal ep len for ep {data['path'][i]} for {key}"

    print(f"XXX Skipped {skipped} datapoints")

    # train test split
    mask = np.full(dataset_len, False) 
    mask[: int(dataset_len * 0.8)] = True
    # shuffling turned off so that cm training (= mm training
    # np.random.shuffle(mask)
    train_data = {key: list(itertools.compress(data[key], mask)) for key in data.keys()}
    val_data = {key: list(itertools.compress(data[key], ~mask)) for key in data.keys()}

    # few-shot spec
    train_dataset_len = len(train_data[low_dim_keys[0]])
    assert cfg.max_demos <= train_dataset_len, "Not enough datapoints"
    fs_mask = np.full(train_dataset_len, False)
    fs_mask[: int(cfg.max_demos)] = True
    # shuffling turned off so that cm training (= mm training
    # np.random.shuffle(fs_mask)
    train_data = {
        key: list(itertools.compress(train_data[key], fs_mask))
        for key in train_data.keys()
    }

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
        pcd_only=cfg.pcd_only,
        rgb_pcd_only=cfg.rgb_pcd_only,
        camera_names=cfg.camera_names,
        pcd_names=cfg.pcd_names,
    )
    train_dataset = PcdRLBenchDataset(train_data, **ds_kwargs)
    val_dataset = PcdRLBenchDataset(val_data, **ds_kwargs)
    return train_dataset, val_dataset


def add_isotropic_noise(batch_pcd, noise_std=0.01):
    """
    Add isotropic Gaussian noise (same std in x, y, z) to a batch of point clouds.

    Args:
        batch_pcd (torch.Tensor): (B, N, 3) tensor.
        noise_std (float): Standard deviation for noise (meters).

    Returns:
        torch.Tensor: Noisy batch (B, N, 3).
    """
    noise = torch.randn_like(batch_pcd) * noise_std
    return batch_pcd + noise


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
    item0 = train_ds[0]
    normalizer = train_ds.get_normalizer()
    pass
