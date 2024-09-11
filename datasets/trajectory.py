import os
import sys
import numpy as np
from torch.utils.data import Dataset

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import HOME
from models.tools.normalizer import LinearNormalizer

sys.path.append(os.path.join(HOME, "src/robomimic"))  # for robomimic
import robomimic.utils.log_utils as LogUtils
import robomimic.utils.tensor_utils as TensorUtils


# modified from robomimic
class TrajectoryDataset(Dataset):
    def __init__(
        self,
        data,
        obs_keys,
        action_keys,
        frame_stack=1,
        seq_length=1,
        pad_frame_stack=True,
        pad_seq_length=True,
        get_pad_mask=False,
        cache_mode=None,
    ):
        """
        Dataset class for fetching sequences of experience.
        Length of the fetched sequence is equal to (@frame_stack - 1 + @seq_length)

        Args:
            data: data dictionary (assuming a flat hierarchy)

            obs_keys (tuple, list): keys to obs to be fetched from the dataset

            action_keys (tuple, list): keys to dataset items (actions, rewards, etc) to be fetched from the dataset

            frame_stack (int): numbers of stacked frames to fetch. Defaults to 1 (single frame).

            seq_length (int): length of sequences to sample. Defaults to 1 (single frame).

            pad_frame_stack (int): whether to pad sequence for frame stacking at the beginning of a demo. This
                ensures that partial frame stacks are observed, such as (s_0, s_0, s_0, s_1). Otherwise, the
                first frame stacked observation would be (s_0, s_1, s_2, s_3).

            pad_seq_length (int): whether to pad sequence for sequence fetching at the end of a demo. This
                ensures that partial sequences at the end of a demonstration are observed, such as
                (s_{T-1}, s_{T}, s_{T}, s_{T}). Otherwise, the last sequence provided would be
                (s_{T-3}, s_{T-2}, s_{T-1}, s_{T}).

            get_pad_mask (bool): if True, also provide padding masks as part of the batch. This can be
                useful for masking loss functions on padded parts of the data.

            cache_mode (str): one of ["all" or None]. Set to "all" to cache entire hdf5
                in memory - this is by far the fastest for data loading. Set to None to use no caching - in this case, every batch sample is
                retrieved via file i/o.

        super(TrajectoryDataset, self).__init__()

        """
        self.data = data
        assert cache_mode in ["all", None]
        self.cache_mode = cache_mode

        # get all keys that needs to be fetched
        self.action_keys = tuple(action_keys)
        self.obs_keys = tuple(obs_keys)

        self.n_frame_stack = frame_stack
        assert self.n_frame_stack >= 1

        self.seq_length = seq_length
        assert self.seq_length >= 1

        self.pad_seq_length = pad_seq_length
        self.pad_frame_stack = pad_frame_stack
        self.get_pad_mask = get_pad_mask

        # create maps between sequences and demos
        self.load_demo_info()

        if self.cache_mode == "all":
            # cache getitem calls for even more speedup. We don't do this for
            # "low-dim" since image observations require calls to getitem anyways.
            print("TrajectoryDataset: caching get_item calls...")
            self.getitem_cache = [
                self.get_item(i) for i in LogUtils.custom_tqdm(range(len(self)))
            ]
            self.hdf5_cache = None
        else:
            self.hdf5_cache = None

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
        for key, val in action_seq.items():
            meta["action_" + key] = val

        # handle obs
        obs_seq = self.get_key_sequence_from_demo(
            demo_id,
            index_in_demo=index_in_demo,
            keys=self.obs_keys,
            num_frames_to_stack=self.n_frame_stack
            - 1,  # note: need to decrement self.n_frame_stack by one
            seq_length=1,
        )
        # merge obs if needed
        for key, val in obs_seq.items():
            meta["obs_" + key] = val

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

    def get_trajectory_at_index(self, index):
        """
        Method provided as a utility to get an entire trajectory, given
        the corresponding @index.
        """
        demo_id = index
        demo_length = self._demo_id_to_demo_length[demo_id]

        meta = {}
        # handle actions
        action_seq = self.get_key_sequence_from_demo(
            demo_id,
            index_in_demo=0,
            keys=self.action_keys,
            num_frames_to_stack=self.n_frame_stack
            - 1,  # note: need to decrement self.n_frame_stack by one
            seq_length=demo_length,
        )
        for key, val in action_seq.items():
            meta["action_" + key] = val

        # handle obs
        obs_seq = self.get_obs_sequence_from_demo(
            demo_id, index_in_demo=0, keys=self.obs_keys, seq_length=demo_length
        )
        for key, val in obs_seq.items():
            meta["obs_" + key] = val

        meta["ep"] = demo_id
        return meta

    def get_dataset_sampler(self):
        """
        Return instance of torch.utils.data.Sampler or None. Allows
        for dataset to define custom sampling logic, such as
        re-weighting the probability of samples being drawn.
        See the `train` function in scripts/train.py, and torch
        `DataLoader` documentation, for more info.
        """
        return None

    def get_normalizer(self, mode="limits", **kwargs):
        normalizer = LinearNormalizer()
        data = {"action_" + key: [] for key in self.action_keys}
        data = {**data, **{"obs_" + key: [] for key in self.obs_keys}}
        for seq_idx in range(len(self)):
            for key, val in self[seq_idx].items():
                data[key].append(val)
        data = {key: np.array(value) for key, value in data.items()}
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer
