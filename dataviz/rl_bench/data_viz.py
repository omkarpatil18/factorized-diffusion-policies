import os
from os import listdir
from os.path import join, isfile
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from utils.misc import DATA_DIR, HOME, get_model_ckpt


import cv2

TASK_NAME = "open_box"

paths = get_model_ckpt(DATA_DIR, TASK_NAME, ["right_shoulder_rgb"], return_all=True)
ep_folders = set([path[0] for path in paths])
for ep in ep_folders:
    print(f"Showing {ep.replace(DATA_DIR, '')} ...")
    imgs = sorted(
        [join(ep, f) for f in listdir(ep) if isfile(join(ep, f))],
        key=lambda x: int(x.rsplit("/")[-1].replace(".png", "")),
    )
    for im in imgs:
        front_rgb = cv2.imread(im)
        # front_rgb = cv2.cvtColor(front_rgb, cv2.COLOR_BGR2RGB)
        cv2.imshow("right_shoulder_rgb", front_rgb)
        cv2.waitKey(10)
    cv2.waitKey(20)
