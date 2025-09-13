import os
import sys
import re
import json
import h5py
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from utils.misc import HOME


RES_DIR = os.path.join(HOME, "src/compositional_robotics/rollout/results/")


def get_stored_res(directory=None, ckpt_name=None, ckpt_tag=None):
    """Recursively search for a rollout result hdf5 in a directory and its subdirectories."""
    assert os.path.isdir(directory)
    found = []
    for root, dirnames, filenames in os.walk(directory):
        for filename in filenames:
            abs_path = os.path.join(root, filename)
            if ckpt_name in os.path.join(root, abs_path):
                sat = True
                for tag in ckpt_tag:
                    if tag not in abs_path:
                        sat = False
                if sat:
                    found.append((root, abs_path))
    return found


def show_res_d4rl(filepath):
    # works for any kind of file
    found = get_stored_res(RES_DIR, filepath, ["results_ds.hdf5"])
    found = sorted(found, key=lambda x: x[1])
    if len(found) > 0:
        for ckpt_root, ckpt_path in found:
            with h5py.File(ckpt_path, "r") as f:
                data = {"rewards": []}
                try:
                    for demo_key in list(f["data"].keys()):
                        for key in ["rewards"]:
                            data[key].append(np.array(f["data"][demo_key][key]))
                except Exception as exc:
                    print(exc)
                    continue
                avg_rewards = [np.round(np.mean(r), 4) for r in data["rewards"]]
                total_rewards = [np.sum(r) for r in data["rewards"]]
                success_levels = f["success"][()].decode("utf-8")

            res = {
                "number of rollouts:": len(data["rewards"]),
                "avg of total(sum) of episode reward": np.mean(total_rewards),
                "avg of episode-avg reward": np.mean(avg_rewards),
                "success_levels": success_levels,
            }
            # # get metrics matching bridgeR
            # if re.fullmatch(
            #     r"(door|pen|hammer|relocate)_(human|cloned|expert)", filepath
            # ):
            #     rlev = 10
            #     if re.fullmatch(r"(door)_(human|cloned|expert)", filepath):
            #         rlev = 9
            #     res[f"$$$$$$$ success rate: "] = np.mean(
            #         [1 if r > rlev else 0 for r in total_rewards]
            #     )

            print(f"<<<<<<<<<<<<<<< ==== Results for {ckpt_path} ==== >>>>>>>>>>>>>>>>")
            print(json.dumps(res, indent=4))
    else:
        print("results not found!")


def show_res_robomimic(filepath, tag="2025"):
    # works for any kind of file
    found = get_stored_res(RES_DIR, filepath, ["results_ds.hdf5", tag])
    found = sorted(found, key=lambda x: x[1])
    if len(found) > 0:
        for ckpt_root, ckpt_path in found:
            print(ckpt_path)
            try:
                with h5py.File(ckpt_path, "r") as f:
                    data = {"rewards": [], "dones":[]}
                    for demo_key in list(f["data"].keys()):
                        for key in ["rewards", "dones"]:
                            data[key].append(np.array(f["data"][demo_key][key]))
                    avg_rewards = [np.round(np.mean(r), 4) for r in data["rewards"]]
                    total_rewards = [np.sum(r) for r in data["rewards"]]
            except Exception as exc:
                print(exc)
                continue
                
            res = {
                "number of rollouts:": len(data["rewards"]),
                "avg of total(sum) of episode reward": np.mean(total_rewards),
                "avg of episode-avg reward": np.mean(avg_rewards),
            }
            print(f"<<<<<<<<<<<<<<< ==== Results for {ckpt_path} ==== >>>>>>>>>>>>>>>>")
            print(json.dumps(res, indent=4))
    else:
        print("results not found!")


if __name__ == "__main__":
    # show_res_d4rl(filepath="door_human")
    # show_res_d4rl(filepath="hammer_human")
    # show_res_d4rl(filepath="pen_human")
    # show_res_d4rl(filepath="relocate_human")
    # show_res_d4rl(filepath="antmaze_umaze_v2")

    show_res_d4rl(filepath="kitchen_complete_v0")
    # show_res_d4rl(filepath="kitchen_partial_v0")
    # show_res_d4rl(filepath="kitchen_mixed_v0")
    # show_res_robomimic(filepath="lift_low_dim")
    # show_res_robomimic(filepath="can_low_dim", tag="vx")
    # show_res_robomimic(filepath="square_low_dim", tag="unet")
    # show_res_robomimic(filepath="toolhang_low_dim", tag="cfg")


    # show_res_robomimic(filepath="lift_img")
    # show_res_robomimic(filepath="can_img", tag="dit_50")
    # show_res_robomimic(filepath="square_img")
    # show_res_robomimic(filepath="toolhang_img")

