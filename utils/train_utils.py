"""Code modified from Diffusion policy: https://github.com/real-stanford/diffusion_policy"""

from typing import Optional
import os
import pathlib
import hydra
import copy
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
import dill
import torch
import threading
from torch import Tensor


class BaseTrainer:
    include_keys = tuple()
    exclude_keys = tuple()

    def __init__(self, cfg: OmegaConf, output_dir: Optional[str] = None):
        self.cfg = cfg
        self._output_dir = output_dir
        self._saving_thread = None

    @property
    def output_dir(self):
        output_dir = self._output_dir
        if output_dir is None:
            output_dir = HydraConfig.get().runtime.output_dir
        return output_dir

    def run(self):
        """
        Create any resource shouldn't be serialized as local variables
        """
        pass

    def save_checkpoint(
        self,
        path=None,
        tag="latest",
        epoch=None,
        exclude_keys=None,
        include_keys=None,
        use_thread=True,
    ):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")
        else:
            path = pathlib.Path(path)
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ("_output_dir",)

        # to check if the job actually finished
        if epoch and int(epoch) % 1000 == 0:
            # save ckpt with a different name
            path = pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}_{int(epoch)}.ckpt")
            open(
                pathlib.Path(self.output_dir).joinpath(
                    "checkpoints", f"epoch_{epoch}.txt"
                ),
                "w",
            ).write("codig rocks")

        path.parent.mkdir(parents=False, exist_ok=True)
        payload = {"cfg": self.cfg, "state_dicts": dict(), "pickles": dict()}

        for key, value in self.__dict__.items():
            if hasattr(value, "state_dict") and hasattr(value, "load_state_dict"):
                # modules, optimizers and samplers etc
                if key not in exclude_keys:
                    if use_thread:
                        payload["state_dicts"][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload["state_dicts"][key] = value.state_dict()
            elif key in include_keys:
                payload["pickles"][key] = dill.dumps(value)
        if use_thread:
            self._saving_thread = threading.Thread(
                target=lambda: torch.save(payload, path.open("wb"), pickle_module=dill)
            )
            self._saving_thread.start()
        else:
            torch.save(payload, path.open("wb"), pickle_module=dill)
        return str(path.absolute())

    def get_checkpoint_path(self, tag="latest"):
        return pathlib.Path(self.output_dir).joinpath("checkpoints", f"{tag}.ckpt")

    def load_payload(
        self,
        payload,
        exclude_keys=None,
        include_keys=None,
        strict=True,
        mm_bb=False,
        **kwargs,
    ):
        if exclude_keys is None:
            exclude_keys = tuple()
        if include_keys is None:
            include_keys = payload["pickles"].keys()

        for key, value in payload["state_dicts"].items():
            if key not in exclude_keys and self.__dict__[key]:
                new_value = value
                if mm_bb:
                    new_value = {
                        k: self.filter_value(k, key, value, exclude_keys)
                        for k in self.__dict__[key].state_dict().keys()
                    }

                if key == "model" or key == "ema_model":
                    incompatible_keys = self.__dict__[key].load_state_dict(
                        new_value, strict=strict, **kwargs
                    )
                else:  # for optimizer
                    incompatible_keys = self.__dict__[key].load_state_dict(
                        new_value, **kwargs
                    )

                # print the incompatible keys
                if incompatible_keys:
                    if len(incompatible_keys.missing_keys) > 0:
                        print(f"Missing keys for {key}:")
                        for key in incompatible_keys.missing_keys:
                            print(f"- {key}")
                    else:
                        print(f"$$$ No incompatible keys for {key}!")
                    # no unexpected keys
                    assert (
                        len(incompatible_keys.unexpected_keys) == 0
                    ), f"\nUnexpected keys for {key}:"

        for key in include_keys:
            if key in payload["pickles"]:
                self.__dict__[key] = dill.loads(payload["pickles"][key])

    def filter_value(self, k, key, value, exclude_keys):
        """
        Checks size parity otherwise returns the original value
        Prints the defaulters, which is why this fn was created
        """

        def reject(k, key, prt=True):
            if prt:
                print(f" @@!! {key}.{k} not transferred from mm", end=" !!@@")
            return self.__dict__[key].state_dict()[k]

        for exk in exclude_keys:
            if exk in k:
                return reject(k, key, prt=False)

        if value[k].size() == self.__dict__[key].state_dict()[k].size():
            return value[k]  # accept
        else:
            return reject(k, key)

    def load_checkpoint(
        self,
        path=None,
        tag="latest",
        exclude_keys=None,
        include_keys=None,
        strict=True,
        mm_bb=False,
        **kwargs,
    ):
        if path is None:
            path = self.get_checkpoint_path(tag=tag)
        else:
            path = pathlib.Path(path)
        payload = torch.load(path.open("rb"), pickle_module=dill, **kwargs)
        self.load_payload(
            payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            mm_bb=mm_bb,
            strict=strict,
        )
        return payload

    @classmethod
    def create_from_checkpoint(
        cls, path, exclude_keys=None, include_keys=None, **kwargs
    ):
        payload = torch.load(open(path, "rb"), pickle_module=dill)
        instance = cls(payload["cfg"])
        instance.load_payload(
            payload=payload,
            exclude_keys=exclude_keys,
            include_keys=include_keys,
            **kwargs,
        )
        return instance

    def save_snapshot(self, tag="latest"):
        """
        Quick loading and saving for reserach, saves full state of the workspace.

        However, loading a snapshot assumes the code stays exactly the same.
        Use save_checkpoint for long-term storage.
        """
        path = pathlib.Path(self.output_dir).joinpath("snapshots", f"{tag}.pkl")
        path.parent.mkdir(parents=False, exist_ok=True)
        torch.save(self, path.open("wb"), pickle_module=dill)
        return str(path.absolute())

    @classmethod
    def create_from_snapshot(cls, path):
        return torch.load(open(path, "rb"), pickle_module=dill)


def _copy_to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu")
    elif isinstance(x, dict):
        result = dict()
        for k, v in x.items():
            result[k] = _copy_to_cpu(v)
        return result
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)


class NestedTensor(object):
    def __init__(self, tensors, mask: Optional[Tensor]):
        self.tensors = tensors
        self.mask = mask

    def to(self, device):
        cast_tensor = self.tensors.to(device)
        mask = self.mask
        if mask is not None:
            assert mask is not None
            cast_mask = mask.to(device)
        else:
            cast_mask = None
        return NestedTensor(cast_tensor, cast_mask)

    def decompose(self):
        return self.tensors, self.mask

    def __repr__(self):
        return str(self.tensors)
