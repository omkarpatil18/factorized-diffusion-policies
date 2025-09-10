import os
from os import listdir
from os.path import join, isfile
import cv2
import sys
import pickle
import itertools
import numpy as np
from typing import Optional
import pathlib
from torch.utils.data import Dataset

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME, set_seed, get_model_ckpt, RLBENCH_CAMERA_NAMES
from models.tools.normalizer import LinearNormalizer

sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
import robomimic.utils.log_utils as LogUtils
import robomimic.utils.tensor_utils as TensorUtils


class LeRobotRLBenchDataset(Dataset):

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
        mm=False,  # motion model
        camera_names: Optional[list] = None,
        task_str: Optional[str] = None,
    ):
        """
        Dataset class for fetching sequences of experience.
        Length of the fetched sequence is equal to (@frame_stack - 1 + @seq_length)

        Args:
            data: data dictionary (assuming a flat hierarchy)
            (env/rob)_obs_keys (tuple, list): keys to low-dim observation items to fetch
            action_keys (tuple, list): keys to dataset items (actions, rewards, etc) to fetch
            frame_stack (int): number of stacked frames
            seq_length (int): sequence length per sample
            pad_frame_stack (bool): pad at beginning for frame stacking
            pad_seq_length (bool): pad at end for sequence length
            get_pad_mask (bool): include pad mask in sequences
            cache_mode (str): "all" or None
            mm (bool): True => no image data
        """

        super(LeRobotRLBenchDataset, self).__init__()
        self.data = data
        assert cache_mode in ["all", None]
        self.cache_mode = cache_mode

        # keys
        self.action_keys = tuple(action_keys)
        self.env_obs_keys = (
            tuple(env_obs_keys) if isinstance(env_obs_keys, (list, tuple)) else ()
        )
        self.rob_obs_keys = (
            tuple(rob_obs_keys) if isinstance(rob_obs_keys, (list, tuple)) else ()
        )

        # sequence params
        self.n_frame_stack = int(frame_stack)
        assert self.n_frame_stack >= 1
        self.seq_length = int(seq_length)
        assert self.seq_length >= 1
        self.pad_seq_length = bool(pad_seq_length)
        self.pad_frame_stack = bool(pad_frame_stack)
        self.get_pad_mask = bool(get_pad_mask)
        self.mm = bool(mm)
        self.camera_names = list(camera_names) if camera_names is not None else []

        # task string (ensure trailing newline if non-empty)
        base_task = (task_str or "").strip()
        self.task = (
            (base_task + "\n")
            if base_task and not base_task.endswith("\n")
            else base_task
        )

        # build index maps
        self.load_demo_info()

        # optional cache
        if self.cache_mode == "all":
            print("TrajectoryDataset: caching get_item calls...")
            self.getitem_cache = [
                self.get_item(i) for i in LogUtils.custom_tqdm(range(len(self)))
            ]

    def load_demo_info(self):
        self.n_demos = len(self.data[self.action_keys[0]])

        # keep internal index maps to know which transitions belong to which demos
        self._index_to_demo_id = dict()  # maps every index to a demo id
        self._demo_id_to_start_indices = dict()  # gives start index per demo id
        self._demo_id_to_demo_length = dict()

        # determine index mapping
        self.total_num_sequences = 0
        for ep_idx in range(self.n_demos):
            demo_length = len(self.data[self.action_keys[0]][ep_idx])
            self._demo_id_to_start_indices[ep_idx] = self.total_num_sequences
            self._demo_id_to_demo_length[ep_idx] = demo_length

            num_sequences = demo_length  # last of obs = first of action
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
                self._index_to_demo_id[self.total_num_sequences] = ep_idx
                self.total_num_sequences += 1

    def __repr__(self):
        """
        Pretty print the class and important attributes on a call to `print`.
        """
        msg = str(self.__class__.__name__)
        msg += " (\n\tseq_length={}\n\tframe_stack={}\n"
        msg += "\tpad_seq_length={}\n\tpad_frame_stack={}\n"
        msg += "\tcache_mode={}\n"
        msg += "\tnum_demos={}\n\tnum_sequences={}\n)"

        cache_mode_str = self.cache_mode if self.cache_mode is not None else "none"
        msg = msg.format(
            self.seq_length,
            self.n_frame_stack,
            self.pad_seq_length,
            self.pad_frame_stack,
            cache_mode_str,
            self.n_demos,
            self.total_num_sequences,
        )
        return msg

    def __len__(self):
        """
        Ensure that the torch dataloader will do a complete pass through all sequences in
        the dataset before starting a new iteration.
        """
        return self.total_num_sequences

    def __getitem__(self, index):
        """
        Fetch dataset sequence @index (inferred through internal index map), using the getitem_cache if available.
        """
        if self.cache_mode == "all":
            return self.getitem_cache[index]
        return self.get_item(index)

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

        # end at offset index if not padding for seq length (kept for parity)
        demo_length_offset = 0 if self.pad_seq_length else (self.seq_length - 1)
        _ = demo_length - demo_length_offset  # not used but computed for clarity

        meta = {}

        # actions: shape (L, D_action) where L=self.seq_length
        action_data, action_pad_mask = self.get_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.action_keys,
            num_frames_to_stack=0,
            seq_length=self.seq_length,
        )
        meta["action"] = np.concatenate(list(action_data.values()), axis=1).astype(
            np.float32
        )
        meta["actions_id_pad"] = (~action_pad_mask.squeeze(1)).astype(bool)

        # low-dim observations: keep time dimension (T, D)
        state_parts = []
        if len(self.rob_obs_keys) > 0:
            rob_obs_seq, _ = self.get_sequence_from_demo(
                demo_id,
                index_in_demo=index_in_demo,
                keys=self.rob_obs_keys,
                num_frames_to_stack=self.n_frame_stack - 1,
                seq_length=1,
            )
            rob_obs_cat = np.concatenate(list(rob_obs_seq.values()), axis=1)
            state_parts.append(rob_obs_cat)
        if len(self.env_obs_keys) > 0:
            env_obs_seq, _ = self.get_sequence_from_demo(
                demo_id,
                index_in_demo=index_in_demo,
                keys=self.env_obs_keys,
                num_frames_to_stack=self.n_frame_stack - 1,
                seq_length=1,
            )
            env_obs_cat = np.concatenate(list(env_obs_seq.values()), axis=1)
            state_parts.append(env_obs_cat)
        if len(state_parts) > 0:
            state_seq = np.concatenate(state_parts, axis=1).astype(np.float32)
            meta["observation.state"] = state_seq

        # camera observations: provide last frame (C, H, W)
        if not self.mm:
            for cam in self.camera_names:
                cam_obs_seq, _ = self.get_sequence_from_demo(
                    demo_id,
                    index_in_demo=index_in_demo,
                    keys=[cam],
                    num_frames_to_stack=self.n_frame_stack - 1,
                    seq_length=1,
                )
                cam_arr = np.array(cam_obs_seq[cam])  # (T, C, H, W)
                cam_arr = cam_arr[-1] if cam_arr.ndim == 4 else cam_arr
                meta[f"observation.images.{cam}"] = cam_arr.astype(np.float32)

        # task string for language conditioning
        meta["task"] = self.task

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
            data = self.data[k][demo_id]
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

    def get_key_sequence_from_demo(
        self, demo_id, index_in_demo, keys, num_frames_to_stack=0, seq_length=1
    ):
        """
        Extract a (sub)sequence of dataset items from a demo given the @keys of the items (e.g., states, actions).

        Args:
            demo_id (str): id of the demo, e.g., demo_0
            index_in_demo (int): beginning index of the sequence wrt the demo
            keys (tuple): list of keys to extract
            num_frames_to_stack (int): numbers of frame to stack. Seq gets prepended with repeated items if out of range
            seq_length (int): sequence length to extract. Seq gets post-pended with repeated items if out of range

        Returns:
            a dictionary of extracted items.
        """
        data, pad_mask = self.get_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=keys,
            num_frames_to_stack=num_frames_to_stack,
            seq_length=seq_length,
        )
        if self.get_pad_mask:
            data["pad_mask"] = pad_mask
        return data


# --------------------
# Defaults (no Hydra)
DEFAULTS = {
    "folder": "rlbench",
    "filepath": "open_door",
    "action_keys": ["joint_positions", "gripper_open"],
    "rob_obs_keys": ["joint_positions", "gripper_open"],
    "env_obs_keys": [],
    # "camera_names": RLBENCH_CAMERA_NAMES,
    "camera_names": [
        "front_rgb",
        "wrist_rgb",
    ],
    "frame_stack": 1,
    "seq_length": 50,
    "pad_frame_stack": True,
    "pad_seq_length": True,
    "cache_mode": "all",
    "mm": False,
    "max_demos": 50,  # effectively no cap
}


def get_datasets(**overrides):
    """Build train/val datasets using module defaults; overrides via kwargs are optional."""
    cfg = {**DEFAULTS, **overrides}
    # normalize lists (avoid accidental tuples)
    cfg["action_keys"] = (
        list(cfg["action_keys"]) if cfg["action_keys"] is not None else []
    )
    cfg["rob_obs_keys"] = (
        list(cfg["rob_obs_keys"]) if cfg["rob_obs_keys"] is not None else []
    )
    cfg["env_obs_keys"] = (
        list(cfg["env_obs_keys"]) if cfg["env_obs_keys"] is not None else []
    )
    cfg["camera_names"] = (
        list(cfg["camera_names"]) if cfg["camera_names"] is not None else []
    )

    # init the storage
    low_dim_keys = list(
        set([*cfg["env_obs_keys"], *cfg["rob_obs_keys"], *cfg["action_keys"]])
    )
    data = {key: [] for key in low_dim_keys}  # store all data here
    if not cfg["mm"]:
        for cam in cfg["camera_names"]:
            data[cam] = []
    data["path"] = []

    task_folder = join(DATA_DIR, cfg["folder"].replace("_", ""), cfg["filepath"])
    if not os.path.isdir(task_folder):
        raise FileNotFoundError(f"RLBench task folder not found: {task_folder}")
    for dir in listdir(task_folder):  # variations
        eps_path = join(task_folder, dir, "episodes")
        for ep in listdir(eps_path):  # episodes
            ep_path = join(eps_path, ep)
            data["path"].append(ep_path)
            if not cfg["mm"]:
                for cam in cfg["camera_names"]:  # cameras
                    cam_folder = join(ep_path, cam)
                    cam_imgs = sorted(
                        [
                            join(cam_folder, f)
                            for f in listdir(cam_folder)
                            if isfile(join(cam_folder, f))
                        ],
                        key=lambda x: int(x.rsplit("/")[-1].replace(".png", "")),
                    )
                    video_array = []
                    for img in cam_imgs:
                        im = np.asarray(cv2.imread(img), dtype=np.float32)
                        im = np.einsum("h w c -> c h w", im / 255)  # channel last
                        video_array.append(im)
                    video_array = np.array(video_array)
                    data[cam].append(video_array)

            # read pkl file for low dim info
            with open(join(ep_path, "low_dim_obs.pkl"), "rb") as f:
                low_dim_obs = pickle.load(f)
                for key in low_dim_keys:
                    data[key].append([])
                for obs in low_dim_obs._observations:
                    for key in low_dim_keys:
                        data[key][-1].append(obs.__dict__[key])
                for key in low_dim_keys:
                    data[key][-1] = np.array(data[key][-1])
                    if len(data[key][-1].shape) < 2:
                        data[key][-1] = np.expand_dims(data[key][-1], axis=1)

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

    # train test split
    mask = np.full(dataset_len, False)
    mask[: int(dataset_len * 0.8)] = True
    # shuffling turned off so that cm training (= mm training
    # np.random.shuffle(mask)
    train_data = {key: list(itertools.compress(data[key], mask)) for key in data.keys()}
    val_data = {key: list(itertools.compress(data[key], ~mask)) for key in data.keys()}

    # few-shot spec
    train_dataset_len = len(train_data[low_dim_keys[0]])
    fs_mask = np.full(train_dataset_len, False)
    fs_mask[: int(cfg["max_demos"])] = True
    # shuffling turned off so that cm training (= mm training
    # np.random.shuffle(fs_mask)
    train_data = {
        key: list(itertools.compress(train_data[key], fs_mask))
        for key in train_data.keys()
    }

    ds_kwargs = dict(
        action_keys=cfg["action_keys"],
        frame_stack=cfg["frame_stack"],
        seq_length=cfg["seq_length"],
        pad_frame_stack=cfg["pad_frame_stack"],
        pad_seq_length=cfg["pad_seq_length"],
        get_pad_mask=False,
        cache_mode=cfg["cache_mode"],
        env_obs_keys=cfg["env_obs_keys"],
        rob_obs_keys=cfg["rob_obs_keys"],
        mm=cfg["mm"],
        camera_names=cfg["camera_names"],
        task_str=f"{cfg['filepath']}",
    )
    train_dataset = LeRobotRLBenchDataset(train_data, **ds_kwargs)
    val_dataset = LeRobotRLBenchDataset(val_data, **ds_kwargs)
    return train_dataset, val_dataset


if __name__ == "__main__":
    # Simple standalone smoke test
    set_seed(42)
    try:
        train_ds, val_ds = get_datasets()
        sample = train_ds[0]
        print("Sample keys:", list(sample.keys()))
        print("OK: built RLBench datasets with defaults.")
    except Exception as e:
        print("Failed to build datasets:", e)
