import os
import sys
import torch
import copy
import pathlib
import hydra
from fvcore.nn import FlopCountAnalysis
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from policy_rollout.rlbench_rollout import RLBenchRollout
from utils.misc import (
    DATA_DIR,
    HOME,
    get_max_traj_len,
    RLBENCH_CAMERA_NAMES,
)


class DummyRollout(RLBenchRollout):

    def benchmark_model(self, input_shape_dict, runs=100):
        """
        Benchmark a PyTorch model for inference time, GFLOPs, and parameter count.

        Args:
            input_shape (tuple): Input shape as (C, H, W) or appropriate for your model.
            runs (int): Number of timed inference passes.

        Returns:
            dict: {
                'inference_time_ms': float,
                'gflops': float,
                'params_million': float
            }
        """
        dummy_input = {}
        for key, input_shape in input_shape_dict.items():
            dummy_input[key] = torch.randn(1, *input_shape)

        # Warm-up
        for _ in range(10):
            _ = self.get_model_pred(**dummy_input)

        # Inference time
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
            enable_timing=True
        )
        times = []

        for _ in range(runs):
            starter.record()
            _ = self.get_model_pred(**dummy_input)
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))  # ms

        # GFLOPs
        try:
            flops = FlopCountAnalysis(self.get_model_pred, (dummy_input,))
            gflops = flops.total() / 1e9
        except Exception as e:
            gflops = -1.0
            print(f"[Warning] GFLOPs estimation failed: {e}")

        # Parameter count
        num_params = sum(
            p.numel() for p in self.base_policies[0].parameters() if p.requires_grad
        )

        return {
            "inference_time_ms": sum(times) / len(times),
            "gflops": gflops,
            "params_million": num_params / 1e6,
        }


OmegaConf.register_new_resolver("get_max_traj_len", get_max_traj_len, replace=True)


# ++ckpt_tag=dit ++datasets.filepath=open_box
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name="rlbench_rollout",
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    dummy_roll = DummyRollout(cfg)
    input_shape_dict = {
        "cam_obs_" + cam_name: (3, 3, 96, 96) for cam_name in RLBENCH_CAMERA_NAMES
    }
    input_shape_dict["rob_obs_history"] = (3, 8)
    results = dummy_roll.benchmark_model(input_shape_dict)
    print(results)


if __name__ == "__main__":
    main()
