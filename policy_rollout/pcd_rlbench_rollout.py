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
from utils.misc import get_max_traj_len, RLBENCH_CAMERA_NAMES
from policy_rollout.rlbench_rollout import RLBenchRollout
from th_datasets.pcd_rl_bench import add_isotropic_noise

class PcdRLBenchRollout(RLBenchRollout):
    def __init__(self, roll_cfg):
        super().__init__(roll_cfg)
        self.pcd_names = self.base_policies[0].pcd_names
        if roll_cfg.pcd_noise:
            print(f"XXX Adding pcd noise with std {roll_cfg.pcd_noise}")
        else:
            print("XXX No pcd noise")

    def parse_obs(self, obs):
        """parses rlbench obs to extract information"""
        new_cam_viz = {}
        for cam_name in RLBENCH_CAMERA_NAMES:
            cam_im = getattr(obs, cam_name)
            cam_im = cv2.cvtColor(cam_im, cv2.COLOR_RGB2BGR)
            cam_im = rearrange(cam_im, "h w c -> c h w")
            new_cam_viz["cam_obs_" + cam_name] = cam_im

        # perform fps to get the pcd and rgb values
        new_pcd_obs = {}
        new_rgb_obs = {}
        for pcd_name in self.pcd_names:
            pcd_data = getattr(obs, pcd_name)
            context_features = rearrange(
                torch.tensor(pcd_data, device=self.roll_cfg.device),
                "x y c -> (x y) c",
            ).unsqueeze(0)
            if self.roll_cfg.pcd_noise:
                context_features = add_isotropic_noise(
                    context_features, noise_std=self.roll_cfg.pcd_noise
                )

            sampled_inds = dgl_geo.farthest_point_sampler(context_features, 1024).long()
            expanded_sampled_inds = sampled_inds.unsqueeze(-1).expand(-1, -1, 3)
            sampled_context_features = torch.gather(
                context_features, 1, expanded_sampled_inds
            ).float()
            new_pcd_obs["pcd_obs_" + pcd_name] = (
                sampled_context_features  # .detach().cpu().numpy()
            )
            # rgb
            if not self.roll_cfg.pcd_only:
                # add rgb values
                rgb_name = pcd_name.replace("point_cloud", "rgb")
                rgb_array = rearrange(
                    torch.tensor(
                        new_cam_viz["cam_obs_" + rgb_name] / 255,
                        device=self.roll_cfg.device,
                    ).unsqueeze(0),
                    "t c h w -> t h w c",
                )
                T, H, W, C = rgb_array.shape
                new_rgb_obs["rgb_obs_" + rgb_name] = torch.gather(
                    rgb_array.reshape(T, -1, C), 1, expanded_sampled_inds
                ).float()
        return new_cam_viz, new_pcd_obs, new_rgb_obs

    def init_visual_obs(self, obs):
        new_cam_viz, new_pcd_obs, new_rgb_obs = self.parse_obs(obs)
        # create input structure for cam obs
        if not self.roll_cfg.pcd_only and not self.roll_cfg.rgb_pcd_only:
            for cam in self.camera_names:
                cam_name = "cam_obs_" + cam
                im = new_cam_viz[cam_name]
                self.cam_obs[cam_name] = np.expand_dims(np.expand_dims(im / 255, 0), 0)
                self.cam_obs[cam_name] = np.repeat(
                    self.cam_obs[cam_name], self.roll_cfg.datasets.n_obs_steps, axis=1
                )
        # create input structure for pcd obs
        for pcd_name, pcd in new_pcd_obs.items():
            self.pcd_obs[pcd_name] = pcd.unsqueeze(0)
            self.pcd_obs[pcd_name] = torch.repeat_interleave(
                self.pcd_obs[pcd_name], self.roll_cfg.datasets.n_obs_steps, dim=1
            )
        # create input structure for rgb obs
        if not self.roll_cfg.pcd_only:
            for rgb_name, rgb in new_rgb_obs.items():
                self.rgb_obs[rgb_name] = rgb.unsqueeze(0)
                self.rgb_obs[rgb_name] = torch.repeat_interleave(
                    self.rgb_obs[rgb_name], self.roll_cfg.datasets.n_obs_steps, dim=1
                )
        return new_cam_viz

    def update_visual_obs(self, obs, rollout_step):
        """
        processes the obs object from rlbench to update cam_obs, pcd_obs and rgb_obs
        returns cam_viz for saving the rollout videos
        """
        new_cam_viz, new_pcd_obs, new_rgb_obs = self.parse_obs(obs)
        # update only if necessary
        if (
            self.roll_cfg.rollout_steps - rollout_step
            <= self.roll_cfg.datasets.n_obs_steps
        ):
            if not self.roll_cfg.pcd_only and not self.roll_cfg.rgb_pcd_only:
                for cam in self.camera_names:
                    cam_name = "cam_obs_" + cam
                    im = new_cam_viz[cam_name]
                    self.cam_obs[cam_name] = np.roll(
                        self.cam_obs[cam_name], shift=-1, axis=1
                    )
                    self.cam_obs[cam_name][0, -1, ...] = im / 255
            for pcd_name, pcd in new_pcd_obs.items():
                for pcd_name, pcd in new_pcd_obs.items():
                    self.pcd_obs[pcd_name] = torch.roll(
                        self.pcd_obs[pcd_name], shifts=-1, dims=1
                    )
                    self.pcd_obs[pcd_name][0, -1, ...] = pcd
            if not self.roll_cfg.pcd_only:
                for rgb_name, rgb in new_rgb_obs.items():
                    self.rgb_obs[rgb_name] = torch.roll(
                        self.rgb_obs[rgb_name], shifts=-1, dims=1
                    )
                    self.rgb_obs[rgb_name][0, -1, ...] = rgb
        return new_cam_viz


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


# ++ckpt_tag=dit_10_dp3 models@_global_=pcd_dit ++datasets.filepath=stack_wine ++pcd_only=true
if __name__ == "__main__":
    main()
