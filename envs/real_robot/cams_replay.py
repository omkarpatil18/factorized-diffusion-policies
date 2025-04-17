import h5py
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import io
import sys
import os
import imageio

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from utils.misc import HOME

TASK = "block_pick_and_place"
h5_path = Path(f"{HOME}datasets/compositional_robotics/real_robot/{TASK}.h5")
save_dir = Path(f"{HOME}/src/compositional_robotics/envs/outputs/real_robot/")
save_dir.mkdir(exist_ok=True)


def stack_frames_side_by_side(front_imgs, wrist_imgs):
    stacked = []
    for f_img, w_img in zip(front_imgs, wrist_imgs):
        f = Image.fromarray(f_img[..., ::-1])
        w = Image.fromarray(w_img[..., ::-1])

        # Resize to same height
        target_h = min(f.height, w.height)
        f = f.resize((int(f.width * target_h / f.height), target_h))
        w = w.resize((int(w.width * target_h / w.height), target_h))

        combined = Image.new("RGB", (f.width + w.width, target_h))
        combined.paste(f, (0, 0))
        combined.paste(w, (f.width, 0))

        stacked.append(np.array(combined))  # Convert RGB to BGR
    return stacked


with h5py.File(h5_path, "r") as f:
    for ep_key in f["data"].keys():
        ep_group = f["data"][ep_key]
        img_data = {"front_img": [], "wrist_img": []}

        for cam_key in img_data:
            if cam_key in ep_group:
                data = ep_group[cam_key][()]
                if isinstance(data, np.ndarray) and data.dtype == np.uint8:
                    img_data[cam_key] = [img for img in data]
                elif data.dtype.type is np.bytes_:
                    img_data[cam_key] = [
                        np.array(Image.open(io.BytesIO(x))) for x in data
                    ]

        if len(img_data["front_img"]) == 0 or len(img_data["wrist_img"]) == 0:
            print(f"Skipping {ep_key}: Missing image data")
            continue

        frames = stack_frames_side_by_side(img_data["front_img"], img_data["wrist_img"])
        out_path = save_dir / f"{ep_key}_combined.mp4"
        imageio.mimsave(out_path, frames, fps=10, codec="libx264", quality=8)
        print(f"Saved: {out_path}")
