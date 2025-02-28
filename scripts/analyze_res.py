import os
import sys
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


# def show_res_old(filepath):
#     # works for any kind of file
#     found = get_stored_res(RES_DIR, filepath, ["results_ds.hdf5"])
#     found = sorted(found, key=lambda x: x[1])
#     if len(found) > 0:
#         for ckpt_root, ckpt_path in found:
#             data = {"rewards": [], "dones": []}
#             try:
#                 with h5py.File(ckpt_path, "r") as f:
#                     for demo_key in list(f["data"].keys()):
#                         for key in ["rewards", "dones"]:
#                             data[key].append(np.array(f["data"][demo_key][key]))
#             except Exception as exc:
#                 print(exc)
#                 continue
#             avg_rewards = [np.round(np.mean(r), 4) for r in data["rewards"]]
#             total_rewards = [np.sum(r) for r in data["rewards"]]

#             res = {
#                 "number of rollouts:": len(data["rewards"]),
#                 "avg of total reward": np.mean(total_rewards),
#                 "avg of demo-avg reward": np.mean(avg_rewards),
#             }
#             print(f"==== Results for {ckpt_path} ====")
#             print(json.dumps(res, indent=4))
#             print("---------- total rewards -----------")
#             print(total_rewards)
#             print("---------- avg rewards -----------")
#             print(avg_rewards)

#     else:
#         print("results not found!")


def show_res(filepath):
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
            print(f"<<<<<<<<<<<<<<< ==== Results for {ckpt_path} ==== >>>>>>>>>>>>>>>>")
            print(json.dumps(res, indent=4))
            # print("---------- total rewards -----------")
            # print(total_rewards)
            # print("---------- avg rewards -----------")
            # print(avg_rewards)
    else:
        print("results not found!")


if __name__ == "__main__":
    show_res(filepath="door_human")
    # show_res(filepath="hammer_human")
    # show_res(filepath="pen_human")
    # show_res(filepath="relocate_human")

    # show_res(filepath="kitchen_complete_v0")
    # show_res(filepath="kitchen_partial_v0")
    # show_res(filepath="kitchen_mixed_v0")
    # show_res(filepath="lift_low_dim")
    # show_res(filepath="can_low_dim")
    # show_res(filepath="square_low_dim")
    # show_res(filepath="toolhang_low_dim")
