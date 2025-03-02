import sys
import os
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

import d4rl  # Import required to register environments, you may need to also import the submodule
from d4rl.hand_manipulation_suite.door_v0 import DoorEnvV0
from d4rl.hand_manipulation_suite.hammer_v0 import HammerEnvV0
from d4rl.hand_manipulation_suite.pen_v0 import PenEnvV0
from d4rl.hand_manipulation_suite.relocate_v0 import RelocateEnvV0
from d4rl import infos
import gym
from gym.envs.registration import register


# V1 envs
MAX_STEPS = {"hammer": 200, "relocate": 200, "door": 200, "pen": 200}
ENV_MAPPING = {
    "hammer": "HammerEnvV1",
    "relocate": "RelocateEnvV1",
    "door": "DoorEnvV1",
    "pen": "PenEnvV1",
}
for agent in ["hammer", "pen", "relocate", "door"]:
    for dataset in ["human", "expert", "cloned"]:
        env_name = "%s-%s-v1" % (agent, dataset)
        d4rl_url = f"http://rail.eecs.berkeley.edu/datasets/offline_rl/hand_dapg_v1/{env_name}.hdf5"
        register(
            id=env_name,
            entry_point="envs.d4rl.adroit.adroit_env:" + ENV_MAPPING[agent],
            max_episode_steps=MAX_STEPS[agent],
            kwargs={
                "ref_min_score": infos.REF_MIN_SCORE[env_name],
                "ref_max_score": infos.REF_MAX_SCORE[env_name],
                "dataset_url": d4rl_url,
            },
        )


def eval_success_at_levels(paths, levels: list = [1, 10, 25]):
    num_levels = len(levels)
    num_success_at_levels = [0] * num_levels
    num_paths = len(paths)
    for path in paths:
        for i in range(num_levels):
            if np.sum(path["env_infos"]["goal_achieved"]) > levels[i]:
                num_success_at_levels[i] += 1

    success_percentage_levels = [
        num_success * 100.0 / num_paths for num_success in num_success_at_levels
    ]
    return {
        f"success_percentage_{levels[i]}": success_percentage_levels[i]
        for i in range(num_levels)
    }


class DoorEnvV1(DoorEnvV0):
    """Redefine eval success method"""

    def render_human(self, *args, **kwargs):
        return self.mj_render()

    def render_rgb(self, frame_size=(480, 480), camera_name=None, **kwargs):
        return np.flipud(
            self.sim.render(
                width=frame_size[0],
                height=frame_size[1],
                mode="offscreen",
                camera_name=camera_name,
                device_id=0,
            )
        )

    def evaluate_success(self, paths):
        return eval_success_at_levels(paths, levels=[1, 10, 25])


class HammerEnvV1(HammerEnvV0):
    """Redefine eval success method"""

    def render_human(self, *args, **kwargs):
        return self.mj_render()

    def render_rgb(self, frame_size=(480, 480), camera_name=None, **kwargs):
        return np.flipud(
            self.sim.render(
                width=frame_size[0],
                height=frame_size[1],
                mode="offscreen",
                camera_name=camera_name,
                device_id=0,
            )
        )

    def evaluate_success(self, paths):
        return eval_success_at_levels(paths, levels=[1, 10, 25])


class PenEnvV1(PenEnvV0):
    """Redefine eval success method"""

    def render_human(self, *args, **kwargs):
        return self.mj_render()

    def render_rgb(self, frame_size=(480, 480), camera_name=None, **kwargs):
        return np.flipud(
            self.sim.render(
                width=frame_size[0],
                height=frame_size[1],
                mode="offscreen",
                camera_name=camera_name,
                device_id=0,
            )
        )

    def evaluate_success(self, paths):
        return eval_success_at_levels(paths, levels=[1, 10, 25])


class RelocateEnvV1(RelocateEnvV0):
    """Redefine eval success method"""

    def render_human(self, *args, **kwargs):
        return self.mj_render()

    def render_rgb(self, frame_size=(480, 480), camera_name=None, **kwargs):
        return np.flipud(
            self.sim.render(
                width=frame_size[0],
                height=frame_size[1],
                mode="offscreen",
                camera_name=camera_name,
                device_id=0,
            )
        )

    def evaluate_success(self, paths):
        return eval_success_at_levels(paths, levels=[1, 10, 25])
