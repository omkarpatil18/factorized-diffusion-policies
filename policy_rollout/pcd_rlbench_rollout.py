"""RLBench rollout code only works for obs history=1"""

import os
import sys
import pathlib
import torch
import hydra
import cv2
import numpy as np
import dgl.geometry as dgl_geo
from einops import rearrange
from omegaconf import OmegaConf

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import get_max_traj_len
from policy_rollout.rlbench_rollout import RLBenchRollout


class PcdRLBenchRollout(RLBenchRollout):
    def __init__(self, roll_cfg):
        super().__init__(roll_cfg)
        self.pcd_names = self.base_policies[0].pcd_names

    def get_visual_obs(self, obs):
        cam_img_dict = {}
        for cam_name in self.camera_names:
            cam_im = getattr(obs, cam_name)
            cam_im = cv2.cvtColor(cam_im, cv2.COLOR_RGB2BGR)
            cam_im = rearrange(cam_im, "h w c -> c h w")
            cam_img_dict["cam_obs_" + cam_name] = cam_im

        cam_obs = {}
        pcd_obs = {}
        for pcd_name in self.pcd_names:
            pcd_data = getattr(obs, pcd_name)

            context_features = rearrange(
                torch.tensor(pcd_data, device=self.roll_cfg.device),
                "x y c -> (x y) c",
            ).unsqueeze(0)
            sampled_inds = dgl_geo.farthest_point_sampler(context_features, 1024).long()
            expanded_sampled_inds = sampled_inds.unsqueeze(-1).expand(-1, -1, 3)
            sampled_context_features = torch.gather(
                context_features, 1, expanded_sampled_inds
            ).float()
            
            if not self.roll_cfg.pcd_only:
                # add rgb values
                cam_name = "cam_obs_"+ pcd_name.replace("point_cloud", "rgb")
                cam_img_arr  = rearrange(np.expand_dims(cam_img_dict[cam_name], 0), "t c h w -> t h w c")
                T, H, W, C = cam_img_arr.shape
                rgb_array = np.take_along_axis(cam_img_arr.reshape(T, -1, C), indices=expanded_sampled_inds.detach().cpu().numpy(), axis=1)
                cam_obs[cam_name] = rgb_array.squeeze(0)

            pcd_obs["pcd_obs_" + pcd_name] = (
                sampled_context_features  # .detach().cpu().numpy()
            )

        return cam_img_dict, cam_obs, pcd_obs


OmegaConf.register_new_resolver("get_max_traj_len", get_max_traj_len, replace=True)


# ++ckpt_tag=dit ++datasets.filepath=open_box
@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem,
)
def main(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    rollout = PcdRLBenchRollout(cfg)
    rollout.run()

# ++ckpt_tag=dit_5_dp3 models@_global_=pcd_dit ++datasets.filepath=pc_open_fridge ++pcd_only=true
if __name__ == "__main__":
    main()
