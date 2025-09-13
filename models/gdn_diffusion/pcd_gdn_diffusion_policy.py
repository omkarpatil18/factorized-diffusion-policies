"""Implements guided diffusion policy for pcd/vision base-models. Guidance is pcd+rgb or pcd+img"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from models.tools.normalizer import LinearNormalizer
from models.tools.module_attr_mixin import ModuleAttrMixin
from models.img_encoder.resnet import get_resnet, replace_bn_with_gn
from models.pcd_encoder.pointnet_extractor import DP3Encoder
from utils.misc import RLBENCH_CAMERA_NAMES, RLBENCH_PCD_NAMES

# terrible sins- hardcoding the cam/pcd names used by the base model
BASE_CAMERA_NAMES = ["front_rgb"]
BASE_PCD_NAMES = ["front_point_cloud"]


class PcdGdnDiffusionPolicy(ModuleAttrMixin):
    """Internal composition of pcd and vision models"""

    def __init__(
        self,
        model: nn.Module,
        m_model: nn.Module,
        noise_scheduler: DDPMScheduler,
        obs_dim,
        action_dim,
        n_action_steps,
        n_obs_steps,
        action_keys,
        rob_obs_keys,
        env_obs_keys,
        pcd_only,
        mm_cond_mod,  # used to init the encoder for the base model
        rgb_pcd_only=False,
        num_inference_steps=None,
        visual=True,
        camera_names=RLBENCH_CAMERA_NAMES,
        pcd_names=RLBENCH_PCD_NAMES,
        mm_pcd_only=True,  # if the mm models needs rgb values with pcd
        **kwargs,
    ):
        super().__init__()
        # motion and gdn models
        self.model = model
        self.g_model = self.model
        self.m_model = m_model
        for param in self.m_model.parameters():
            param.requires_grad = False

        self.noise_scheduler = noise_scheduler
        self.normalizer = LinearNormalizer()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.action_key = "action_" + "_".join(
            action_keys
        )  # inputs can be merged in the dataset
        self.env_obs_key = "env_obs_" + "_".join(env_obs_keys)
        self.rob_obs_key = "rob_obs_" + "_".join(rob_obs_keys)
        self.visual = visual
        self.camera_names = camera_names
        self.pcd_names = pcd_names
        self.pcd_only = pcd_only
        self.rgb_pcd_only = rgb_pcd_only
        self.mm_pcd_only = mm_pcd_only
        self.kwargs = kwargs

        # init the encoder based on mm cond modality
        self.mm_cond_mod = mm_cond_mod
        self.mm_backbones = {}
        if mm_cond_mod == "pcd":
            for pcd_name in BASE_PCD_NAMES:
                print(mm_pcd_only)
                self.mm_backbones[pcd_name] = DP3Encoder(pcd_only=mm_pcd_only)
            self.mm_backbones = nn.ModuleDict(self.mm_backbones)
            for param in self.mm_backbones.parameters():
                param.requires_grad = False
        elif mm_cond_mod == "vision":
            for cam in BASE_CAMERA_NAMES:
                self.mm_backbones[cam] = replace_bn_with_gn(get_resnet("resnet18"))
            self.mm_backbones = nn.ModuleDict(self.mm_backbones)
            for param in self.mm_backbones.parameters():
                param.requires_grad = False
        elif mm_cond_mod == "proprio":
            print("=D=D=D No backbone used for proprio mm cond ...")
            pass  # no backbone

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    def get_model_pred(
        self, trajectory, t, c_rob, im=None, rgb=None, pcd=None, mm_cond=None
    ):
        """Return model's prediction"""

        gdn = self.g_model(
            c_rob=c_rob, t=t, a=trajectory.flatten(start_dim=1), im=im, rgb=rgb, pcd=pcd
        )
        return self.m_model(
            trajectory,
            t,
            cond=mm_cond,
            ctrl=gdn,
        )

    # ========= inference  ============
    def conditional_sample(
        self,
        condition_data,
        c_rob,
        im=None,
        rgb=None,
        pcd=None,
        mm_cond=None,
        generator=None,
        **kwargs,
    ):
        scheduler = self.noise_scheduler
        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator,
        )

        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        for t in scheduler.timesteps:
            # 1. predict model output
            model_output = self.get_model_pred(
                trajectory=trajectory,
                t=t,
                c_rob=c_rob,
                im=im,
                rgb=rgb,
                pcd=pcd,
                mm_cond=mm_cond,
            )

            # 2. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, generator=generator  # , **kwargs
            ).prev_sample

        return trajectory

    def predict_action(
        self, obs_dict: Dict[str, torch.Tensor], **kwargs
    ) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include obs key
        result: must include action key
        """
        nobs_dict = self.normalizer.normalize(obs_dict)

        # setup the cond modalities
        rob_obs = nobs_dict[self.rob_obs_key]  # B, O_H, O_RobDim
        im = {}
        if not self.rgb_pcd_only:
            for cam in self.camera_names:
                im["cam_obs_" + cam] = nobs_dict["cam_obs_" + cam]

        rgb = {}
        for cam in self.camera_names:
            if cam.replace("rgb", "point_cloud") in self.pcd_names:
                rgb["rgb_obs_" + cam] = nobs_dict["rgb_obs_" + cam]

        pcd = {}
        for pcd_name in self.pcd_names:
            pcd["pcd_obs_" + pcd_name] = nobs_dict["pcd_obs_" + pcd_name]

        # get the cond emb for the base model
        mm_cond = self.get_mm_cond(nobs_dict)

        # build input
        B, _, _ = nobs_dict[self.rob_obs_key].shape
        Da = self.action_dim
        Ta = self.n_action_steps
        self.roll_cfg = kwargs.get("roll_cfg", None)
        device = self.device
        dtype = self.dtype
        shape = (B, Ta, Da)
        cond_data = torch.zeros(size=shape, device=device, dtype=dtype)

        # run sampling
        nsample = self.conditional_sample(
            condition_data=cond_data,
            c_rob=rob_obs,
            im=im,  # whole img rgb
            rgb=rgb,  # rgb for pts sampled using fps
            pcd=pcd,
            mm_cond=mm_cond,
            **self.kwargs,
        )

        # unnormalize prediction
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer[self.action_key].unnormalize(naction_pred)

        result = {self.action_key: action_pred, "action_pred": action_pred}
        return result

    # ========= training  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch, mm_policy):
        # normalize input
        nbatch = self.normalizer.normalize(batch)
        trajectory = nbatch[self.action_key]

        # setup the cond modalities
        rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
        im = {}
        if not self.rgb_pcd_only:
            for cam in self.camera_names:
                im["cam_obs_" + cam] = nbatch["cam_obs_" + cam]

        rgb = {}
        for cam in self.camera_names:
            if cam.replace("rgb", "point_cloud") in self.pcd_names:
                rgb["rgb_obs_" + cam] = nbatch["rgb_obs_" + cam]

        pcd = {}
        for pcd_name in self.pcd_names:
            pcd["pcd_obs_" + pcd_name] = nbatch["pcd_obs_" + pcd_name]

        # get the cond emb for the base model
        mm_cond = self.get_mm_cond(nbatch)

        # Sample noise that we'll add to the images
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        # Sample a random timestep for each image
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=trajectory.device,
        ).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        # Predict the noise residual
        pred = self.get_model_pred(
            trajectory=noisy_trajectory,
            t=timesteps,
            c_rob=rob_obs,
            im=im,  # whole img rgb
            rgb=rgb,  # rgb for pts sampled using fps
            pcd=pcd,
            mm_cond=mm_cond,
        )
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction="none")
        loss = reduce(loss, "b ... -> b (...)", "mean")
        loss = loss.mean()
        return loss

    def get_mm_cond(self, nbatch):
        """returns the cond emb for the base vision/pcd model"""

        # get the lowdim conds
        rob_obs = nbatch[self.rob_obs_key]  # B, O_H, O_RobDim
        env_obs = torch.tensor([], device=rob_obs.device)
        if self.env_obs_key in nbatch:
            env_obs = nbatch[self.env_obs_key]  # B, O_H, O_EnvDim
        low_dim_cond = torch.concatenate([rob_obs, env_obs], axis=-1)  # B, O_H, O_Dim

        if self.mm_cond_mod == "pcd":
            pcd_cond = []
            for pcd_name in BASE_PCD_NAMES:
                pcd = nbatch["pcd_obs_" + pcd_name]
                B, O_H, N, C = pcd.shape
                if not self.mm_pcd_only:
                    rgb = nbatch["rgb_obs_" + pcd_name.replace("point_cloud", "rgb")]
                    pcd = torch.concatenate((pcd, rgb), dim=-1)  # cat along channel dim
                pcd = pcd.flatten(end_dim=1)  # merge B and O_H
                features = self.mm_backbones[pcd_name](pcd)
                pcd_cond.append(features)  # B*O_H, Hid_dim
            pcd_cond = torch.concatenate(pcd_cond, axis=-1)  # B*O_H, Hid_dim*NUM_CAM
            pcd_cond = pcd_cond.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
            agg_cond = torch.concatenate([low_dim_cond, pcd_cond], axis=-1)
            agg_cond = agg_cond.flatten(start_dim=1)

        elif self.mm_cond_mod == "vision":
            img_cond = []
            for cam in BASE_CAMERA_NAMES:
                cam_img = nbatch["cam_obs_" + cam]
                B, O_H, C, H, W = cam_img.shape
                cam_img = cam_img.flatten(end_dim=1)  # merge B and O_H
                features = self.mm_backbones[cam](cam_img)
                img_cond.append(features)  # B*O_H, Hid_dim
            img_cond = torch.concatenate(img_cond, axis=-1)  # B*O_H, Hid_dim*NUM_CAM
            img_cond = img_cond.reshape(B, O_H, -1)  # B, O_H, Hid_dim*NUM_CAM
            agg_cond = torch.concatenate([low_dim_cond, img_cond], axis=-1)
            agg_cond = agg_cond.flatten(start_dim=1)

        elif self.mm_cond_mod == "proprio":
            agg_cond = low_dim_cond
            agg_cond = agg_cond.flatten(start_dim=1)

        return agg_cond
