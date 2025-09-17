import sys
import os
import gymnasium as gym
from stable_baselines3.common.utils import set_random_seed
import torch
import argparse
import numpy as np
import time
import cv2

sys.path.append("/home/local/ASUAD/opatil3/src/M3L")
sys.path.append("/home/local/ASUAD/opatil3/src/tactile_envs")
sys.path.append("/home/local/ASUAD/opatil3/src/compositional_robotics")
import envs
import tactile_envs
from train_diffusion import TrainDiffusion
from train_guided_diffusion import TrainGuidedDiffusion


def str2bool(v):
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    raise ValueError(f"boolean argument should be either True or False (got {v})")


def show_tactile(tactile, size=(480, 480), max_shear=0.05, max_pressure=0.1, name="tactile"):
    nx = tactile.shape[2]
    ny = tactile.shape[1]

    loc_x = np.linspace(0, size[1], nx)
    loc_y = np.linspace(size[0], 0, ny)

    img = np.zeros((size[0], size[1], 3))

    for i in range(0, len(loc_x), 1):
        for j in range(0, len(loc_y), 1):
            dir_x = np.clip(tactile[0, j, i] / max_shear, -1, 1) * 20
            dir_y = np.clip(tactile[1, j, i] / max_shear, -1, 1) * 20

            color = np.clip(tactile[2, j, i] / max_pressure, 0, 1)
            r = color
            g = 1 - color

            cv2.arrowedLine(
                img,
                (int(loc_x[i]), int(loc_y[j])),
                (int(loc_x[i] + dir_x), int(loc_y[j] - dir_y)),
                (0, g, r),
                4,
                tipLength=0.5,
            )

    cv2.imshow(name, img)

    return img


def get_robot_state(env):
    """Best-effort getter for robot state from wrapped env.

    Tries common Mujoco access patterns across Gymnasium/Robotics:
    - env.data.qpos/qvel
    - env.sim.data.qpos/qvel
    Also supports legacy `mj_data` attributes as fallback.
    Unwraps typical wrappers via successive `.env` attributes.
    """
    base = env
    for _ in range(12):
        try:
            if hasattr(base, "env"):
                base = base.env
            else:
                break
        except Exception:
            break

    qpos = None
    qvel = None
    try:
        if hasattr(base, "data") and hasattr(base.data, "qpos"):
            qpos = np.array(base.data.qpos).copy()
            qvel = np.array(base.data.qvel).copy()
        elif hasattr(base, "sim") and hasattr(base.sim, "data") and hasattr(base.sim.data, "qpos"):
            qpos = np.array(base.sim.data.qpos).copy()
            qvel = np.array(base.sim.data.qvel).copy()
        elif hasattr(base, "mj_data") and hasattr(base.mj_data, "qpos"):
            qpos = np.array(base.mj_data.qpos).copy()
            qvel = np.array(base.mj_data.qvel).copy()
        elif hasattr(base, "sim") and hasattr(base.sim, "mj_data") and hasattr(base.sim.mj_data, "qpos"):
            qpos = np.array(base.sim.mj_data.qpos).copy()
            qvel = np.array(base.sim.mj_data.qvel).copy()
    except Exception:
        pass
    return {"qpos": qpos, "qvel": qvel}


if __name__ == "__main__":
    parser = argparse.ArgumentParser("M3L")

    parser.add_argument("--seed", type=int, default=0)

    # Environment.
    parser.add_argument(
        "--env",
        type=str,
        default="HandManipulateEggRotateFixed-v1",
        choices=[
            "tactile_envs/Insertion-v0",
            "Door",
            "HandManipulateBlockRotateZFixed-v1",
            "HandManipulateEggRotateFixed-v1",
            "HandManipulatePenRotateFixed-v1",
            # shorthand aliases
            "door",
            "block_rotate",
            "egg_rotate",
            "pen_rotate",
            "insertion",
            # insertion variants
            "square_holder1",
            "triangle_holder2",
            "vertical_holder3",
        ],
    )
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument(
        "--state_type",
        type=str,
        default="vision_and_touch",
        choices=["vision", "touch", "vision_and_touch"],
    )
    parser.add_argument("--norm_reward", type=str2bool, default=True)
    parser.add_argument("--use_latch", type=str2bool, default=True)

    parser.add_argument("--camera_idx", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--frame_stack", type=int, default=4)
    parser.add_argument("--no_rotation", type=str2bool, default=True)

    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument(
        "--device", type=str, default=("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    config = parser.parse_args()
    env_choice_raw = config.env  # preserve original selection for object/holder config

    # Map shorthand alias to canonical env name
    alias_map = {
        "door": "Door",
        "block_rotate": "HandManipulateBlockRotateZFixed-v1",
        "egg_rotate": "HandManipulateEggRotateFixed-v1",
        "pen_rotate": "HandManipulatePenRotateFixed-v1",
        "insertion": "tactile_envs/Insertion-v0",
    }
    if config.env in alias_map:
        config.env = alias_map[config.env]

    set_random_seed(config.seed)

    num_tactiles = 0
    if config.state_type in ("vision_and_touch", "touch"):
        num_tactiles = 2
        if config.env in (
            "HandManipulateBlockRotateZFixed-v1",
            "HandManipulateEggRotateFixed-v1",
            "HandManipulatePenRotateFixed-v1",
        ):
            num_tactiles = 1
    n_episodes = 50
    n_steps = 200

    env_config = {
        "use_latch": config.use_latch,
    }

    # Configure insertion objects/holders per requested variant
    if env_choice_raw in ("insertion", "tactile_envs/Insertion-v0"):
        objects = ["square", "triangle", "horizontal", "vertical", "trapezoidal", "rhombus"]
        holders = ["holder1", "holder2", "holder3"]
    elif env_choice_raw == "square_holder1":
        objects = ["square"]
        holders = ["holder1"]
    elif env_choice_raw == "triangle_holder2":
        objects = ["triangle"]
        holders = ["holder2"]
    elif env_choice_raw == "vertical_holder3":
        objects = ["vertical"]
        holders = ["holder3"]
    else:
        # default minimal set (ignored by non-insertion envs)
        objects = ["square"]
        holders = ["holder1"]

    print(f"Using env {config.env} with objects {objects} and holders {holders} | state_type: {config.state_type} | num_tactiles: {num_tactiles}")

    env = envs.make_env(
        config.env,
        0,
        config.seed,
        config.state_type,
        objects=objects,
        holders=holders,
        camera_idx=config.camera_idx,
        frame_stack=config.frame_stack,
        no_rotation=config.no_rotation,
        **env_config,
    )()

    # load diffusion policy
    try:
        trd = TrainGuidedDiffusion.create_from_checkpoint(config.ckpt_path, strict=False)
    except: # sorry. 
        trd = TrainDiffusion.create_from_checkpoint(config.ckpt_path, strict=True)

    try:
        policy = trd.ema_model or trd.model
    except Exception:
        policy = trd.model
    device = torch.device(config.device)
    policy.to(device).eval()
    camera_names = getattr(policy, "camera_names", ["image", "tactile_left", "tactile_right"])
    mm_camera_names = getattr(policy, "mm_camera_names", []) or []
    used_cameras = list({*camera_names, *mm_camera_names})
    n_obs_steps = getattr(policy, "n_obs_steps", config.frame_stack)

    def _pad_or_slice(seq, T):
        if seq.shape[0] >= T:
            return seq[-T:]
        pad = np.repeat(seq[:1], T - seq.shape[0], axis=0)
        return np.concatenate([pad, seq], axis=0)

    def build_cam_hist(obs):
        cam = {}
        if "image" in used_cameras and "image" in obs:
            im = _pad_or_slice(obs["image"], n_obs_steps)  # (F,H,W,3)
            im = np.einsum("t h w c -> t c h w", im / 255.0).astype(np.float32)
            cam["cam_obs_image"] = im[None, ...]
        if ("tactile_left" in used_cameras or "tactile_right" in used_cameras) and "tactile" in obs:
            tact = _pad_or_slice(obs["tactile"], n_obs_steps).astype(np.float32)  # (F,6,H,W)
            if "tactile_left" in used_cameras:
                cam["cam_obs_tactile_left"] = tact[None, :, :3, ...]
            if "tactile_right" in used_cameras:
                cam["cam_obs_tactile_right"] = tact[None, :, 3:, ...]
        return cam

    def update_cam_hist(cam, obs):
        if "cam_obs_image" in cam and "image" in obs:
            im = np.einsum("h w c -> c h w", obs["image"][-1] / 255.0).astype(np.float32)
            cam["cam_obs_image"] = np.roll(cam["cam_obs_image"], shift=-1, axis=1)
            cam["cam_obs_image"][0, -1] = im
        if "cam_obs_tactile_left" in cam and "tactile" in obs:
            tl = obs["tactile"][-1, :3].astype(np.float32)
            cam["cam_obs_tactile_left"] = np.roll(cam["cam_obs_tactile_left"], shift=-1, axis=1)
            cam["cam_obs_tactile_left"][0, -1] = tl
        if "cam_obs_tactile_right" in cam and "tactile" in obs:
            tr = obs["tactile"][-1, 3:].astype(np.float32)
            cam["cam_obs_tactile_right"] = np.roll(cam["cam_obs_tactile_right"], shift=-1, axis=1)
            cam["cam_obs_tactile_right"][0, -1] = tr

    success_count = 0
    episode_rewards = []  # store cumulative reward per episode
    for j in range(n_episodes):
        seed = np.random.randint(0, 1000)
        print("seed: ", seed)
        obs, _ = env.reset(**{"seed": seed})
        tic = time.time()
        cam_hist = build_cam_hist(obs)
        # low-dim qpos history (xyz) from env state
        qpos_hist = None
        rs = get_robot_state(env)
        if rs["qpos"] is not None:
            q0 = rs["qpos"][:3].astype(np.float32)
            q = np.tile(q0[None, :], (n_obs_steps, 1))  # (T,3)
            qpos_hist = q[None, ...]  # (1,T,3)

        i = 0
        ep_success = False
        ep_reward = 0.0
        while i < n_steps:
            # predict horizon of actions
            with torch.inference_mode():
                obs_dict = {k: torch.from_numpy(v).to(device) for k, v in cam_hist.items()}
                if qpos_hist is not None:
                    qpos_t = torch.from_numpy(qpos_hist).to(device)
                    obs_dict["rob_obs_qpos"] = qpos_t
                out = policy.predict_action(obs_dict)
                act_h = out[policy.action_key].squeeze(0).detach().cpu().numpy()

            for h in range(act_h.shape[0]):
                action = act_h[h]
                obs, reward, terminated, truncated, info = env.step(action)
                r_scalar = float(np.asarray(reward).sum())
                ep_reward += r_scalar
                i += 1

                # update histories
                update_cam_hist(cam_hist, obs)
                if qpos_hist is not None:
                    rs = get_robot_state(env)
                    if rs["qpos"] is not None:
                        qpos_hist = np.roll(qpos_hist, shift=-1, axis=1)
                        qpos_hist[0, -1] = rs["qpos"][:3].astype(np.float32)

                # # viz
                # img_tactile1 = show_tactile(obs["tactile"][ -1, :3], name="tactile1")
                # # img_tactile2 = show_tactile(obs["tactile"][ -1, 3:], name="tactile2")
                # show_highres = False
                # if show_highres:
                #     img = env.unwrapped.render(highres=True)
                #     cv2.imshow("img", img[:, :, ::-1])
                # else:
                #     cv2.imshow("img", obs["image"][ -1, :, :, ::-1])
                # cv2.waitKey(1)

                if bool(info.get("is_success", False)) and not ep_success:
                    ep_success = True
                    print(">>> Success")
                if terminated or truncated:
                    print("> Truncated/Terminated")
                    break
            if terminated or truncated:
                break

        print("Number of steps: ", i)
        print("frequency: ", i / (time.time() - tic))
        success_count += int(ep_success)
        episode_rewards.append(ep_reward)
        print(f"Episode {j} success: {ep_success} | reward: {ep_reward:.3f}")
    print(f"Success rate: {success_count}/{n_episodes} = {100.0*success_count/n_episodes:.1f}%")
    er = np.array(episode_rewards)
    print(
        "Reward stats -> mean: {:.3f} std: {:.3f} min: {:.3f} max: {:.3f}".format(
            er.mean(), er.std(), er.min(), er.max()
        )
    )
    n_steps = 200
