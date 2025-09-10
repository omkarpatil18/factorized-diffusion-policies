import sys
import numpy as np
import torch
from torch import Tensor, nn
from utils.misc import HOME
from transformers import AutoProcessor
from functools import partial

sys.path.append(f"{HOME}/src/lerobot/")
sys.path.append(f"{HOME}/src/compositional_robotics/")
from lerobot.policies.smolvla.modeling_smolvla import *
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.pretrained import PreTrainedPolicy


# Franka joint limits for 7 DOF arm
FRANKA_JOINT_LIMITS = np.asarray(
    [
        [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
        [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    ],
    dtype=np.float32,
).T  # (7, 2)


class JointMinMaxNorm(nn.Module):
    """Normalize first 7 dims of given keys to [-1, 1] using Franka limits."""

    def __init__(self, keys: list[str]):
        super().__init__()
        self.keys = list(keys)

    @torch.no_grad()
    def forward(self, batch):
        if isinstance(batch, dict):
            out = dict(batch)
            for key in self.keys:
                if key in out:
                    t = (
                        out[key]
                        if isinstance(out[key], Tensor)
                        else torch.as_tensor(out[key])
                    )
                    if t.shape[-1] >= 7:
                        low = t.new_tensor(FRANKA_JOINT_LIMITS[:, 0])
                        high = t.new_tensor(FRANKA_JOINT_LIMITS[:, 1])
                        mid, half = (low + high) / 2.0, (high - low) / 2.0
                        t = t.clone()
                        t[..., :7] = ((t[..., :7] - mid) / (half + 1e-6)).clamp(
                            -1.0, 1.0
                        )
                    out[key] = t if isinstance(out[key], Tensor) else t.cpu().numpy()
            return out
        else:
            t = batch if isinstance(batch, Tensor) else torch.as_tensor(batch)
            if t.shape[-1] >= 7:
                low = t.new_tensor(FRANKA_JOINT_LIMITS[:, 0])
                high = t.new_tensor(FRANKA_JOINT_LIMITS[:, 1])
                mid, half = (low + high) / 2.0, (high - low) / 2.0
                t = t.clone()
                t[..., :7] = ((t[..., :7] - mid) / (half + 1e-6)).clamp(-1.0, 1.0)
            return t if isinstance(batch, Tensor) else t.cpu().numpy()


class JointMinMaxUnnorm(nn.Module):
    """Unnormalize first 7 dims of given keys from [-1, 1] back to Franka limits."""

    def __init__(self, keys: list[str]):
        super().__init__()
        self.keys = list(keys)

    @torch.no_grad()
    def forward(self, batch):
        if isinstance(batch, dict):
            out = dict(batch)
            for key in self.keys:
                if key in out:
                    t = (
                        out[key]
                        if isinstance(out[key], Tensor)
                        else torch.as_tensor(out[key])
                    )
                    if t.shape[-1] >= 7:
                        low = t.new_tensor(FRANKA_JOINT_LIMITS[:, 0])
                        high = t.new_tensor(FRANKA_JOINT_LIMITS[:, 1])
                        mid, half = (low + high) / 2.0, (high - low) / 2.0
                        t = t.clone()
                        t[..., :7] = t[..., :7].clamp(-1.0, 1.0) * half + mid
                        t[..., :7] = torch.max(torch.min(t[..., :7], high), low)
                    out[key] = t if isinstance(out[key], Tensor) else t.cpu().numpy()
            return out
        else:
            t = batch if isinstance(batch, Tensor) else torch.as_tensor(batch)
            if t.shape[-1] >= 7:
                low = t.new_tensor(FRANKA_JOINT_LIMITS[:, 0])
                high = t.new_tensor(FRANKA_JOINT_LIMITS[:, 1])
                mid, half = (low + high) / 2.0, (high - low) / 2.0
                t = t.clone()
                t[..., :7] = t[..., :7].clamp(-1.0, 1.0) * half + mid
                t[..., :7] = torch.max(torch.min(t[..., :7], high), low)
            return t if isinstance(batch, Tensor) else t.cpu().numpy()


class SmolVLAPolicy2(PreTrainedPolicy):
    config_class = SmolVLAConfig
    name = "smolvla2"

    def __init__(self, config: SmolVLAConfig):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
        """

        super().__init__(config)
        config.validate_features()
        self.config = config

        # Use nn.Module normalizers for joint-only scaling
        self.normalize_inputs = JointMinMaxNorm(keys=["observation.state"])  # nn.Module
        self.normalize_targets = JointMinMaxNorm(keys=["action"])  # nn.Module
        self.unnormalize_outputs = JointMinMaxUnnorm(keys=["action"])  # nn.Module

        self.language_tokenizer = AutoProcessor.from_pretrained(
            self.config.vlm_model_name
        ).tokenizer
        self.model = VLAFlowMatching(config)
        self.reset()

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }

    # HACK(aliberts, danaaubakirova): we overwrite this classmethod here to fix smolVLA-specific issues
    @classmethod
    def _load_as_safetensor(
        cls,
        model: "SmolVLAPolicy",
        model_file: str,
        map_location: str,
        strict: bool,
    ):
        safetensors.torch.load_model(
            model, model_file, strict=strict, device=map_location
        )
        return load_smolvla(
            model,
            model_file,
            device=map_location,
            checkpoint_keys_mapping="model._orig_mod.//model.",
        )

    def get_optim_params(self) -> dict:
        return self.parameters()

    def _get_action_chunk(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
    ) -> Tensor:
        # TODO: Check if this for loop is needed.
        # Context: In fact, self.queues contains only ACTION field, and in inference, we don't have action in the batch
        # In the case of offline inference, we have the action in the batch
        # that why without the k != ACTION check, it will raise an error because we are trying to stack
        # on an empty container.
        for k in batch:
            if k in self._queues and k != ACTION:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)

        actions = self.model.sample_actions(
            images, img_masks, lang_tokens, lang_masks, state, noise=noise
        )

        # Unpad actions
        original_action_dim = self.config.action_feature.shape[0]
        actions = actions[:, :, :original_action_dim]

        actions = self.unnormalize_outputs({ACTION: actions})[ACTION]

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

        return actions

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])

        batch = self.normalize_inputs(batch)

        return batch

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
    ) -> Tensor:
        self.eval()

        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        actions = self._get_action_chunk(batch, noise)
        return actions

    @torch.no_grad()
    def select_action(
        self, batch: dict[str, Tensor], noise: Tensor | None = None
    ) -> Tensor:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """
        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        # Action queue logic for n_action_steps > 1. When the action_queue is depleted, populate it by
        # querying the policy.
        if len(self._queues[ACTION]) == 0:
            actions = self._get_action_chunk(batch, noise)

            # `self.predict_action_chunk` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
            # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
            self._queues[ACTION].extend(
                actions.transpose(0, 1)[: self.config.n_action_steps]
            )

        return self._queues[ACTION].popleft()

    def forward(
        self, batch: dict[str, Tensor], noise=None, time=None
    ) -> dict[str, Tensor]:
        """Do a full training forward pass to compute the loss"""
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])
        batch = self.normalize_inputs(batch)
        batch = self.normalize_targets(batch)
        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens, lang_masks = self.prepare_language(batch)
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("actions_id_pad")
        loss_dict = {}
        losses = self.model.forward(
            images, img_masks, lang_tokens, lang_masks, state, actions, noise, time
        )
        loss_dict["losses_after_forward"] = losses.clone()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone()

        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone()

        # For backward pass
        loss = losses.mean()
        # For backward pass
        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    def prepare_images(self, batch):
        """Apply SmolVLA preprocessing to the images, like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.
        """
        images = []
        img_masks = []
        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [
            key for key in self.config.image_features if key not in batch
        ]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. (batch: {batch.keys()}) (image_features:{self.config.image_features})"
            )
        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if self.config.resize_imgs_with_padding is not None:
                img = resize_with_pad(
                    img, *self.config.resize_imgs_with_padding, pad_value=0
                )

            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            img = img * 2.0 - 1.0

            bsize = img.shape[0]
            device = img.device
            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)

        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def prepare_language(self, batch) -> tuple[Tensor, Tensor]:
        """Tokenize the text input"""
        device = batch[OBS_STATE].device
        tasks = batch["task"]
        if isinstance(tasks, str):
            tasks = [tasks]

        if len(tasks) == 1:
            tasks = [tasks[0] for _ in range(batch[OBS_STATE].shape[0])]

        tasks = [task if task.endswith("\n") else f"{task}\n" for task in tasks]

        tokenized_prompt = self.language_tokenizer.__call__(
            tasks,
            padding=self.config.pad_language_to,
            padding_side="right",
            max_length=self.config.tokenizer_max_length,
            return_tensors="pt",
        )
        lang_tokens = tokenized_prompt["input_ids"].to(device=device)
        lang_masks = tokenized_prompt["attention_mask"].to(
            device=device, dtype=torch.bool
        )

        return lang_tokens, lang_masks

    def _pi_aloha_decode_state(self, state):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
        return state

    def _pi_aloha_encode_actions(self, actions):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(
                actions[:, :, motor_idx]
            )
        return actions

    def _pi_aloha_encode_actions_inv(self, actions):
        # Flip the joints again.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(
                actions[:, :, motor_idx]
            )
        return actions

    def prepare_state(self, batch):
        """Pad state"""
        state = (
            batch[OBS_STATE][:, -1, :]
            if batch[OBS_STATE].ndim > 2
            else batch[OBS_STATE]
        )
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions


def pad_tensor(tensor, max_len, pad_value=0):
    """
    Efficiently pads a tensor along sequence dimension to match max_len.

    Args:
        tensor (torch.Tensor): Shape (B, L, ...) or (B, L).
        max_len (int): Fixed sequence length.
        pad_value (int/float): Value for padding.

    Returns:
        torch.Tensor: Shape (B, max_len, ...) or (B, max_len).
    """
    b, d = tensor.shape[:2]

    # Create a padded tensor of max_len and copy the existing values
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]),
        pad_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    padded_tensor[:, :d] = tensor  # Efficient in-place copy

    return padded_tensor
