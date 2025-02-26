import sys
import os
from dm_control.mujoco import engine

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

import d4rl  # Import required to register environments, you may need to also import the submodule
from d4rl.kitchen import (
    KitchenMicrowaveKettleLightSliderV0,
    KitchenMicrowaveKettleBottomBurnerLightV0,
)
from d4rl.kitchen.adept_envs.franka.kitchen_multitask_v0 import KitchenTaskRelaxV1
import gym
from gym.envs.registration import register


"""
Franka kitchen 
--------------
The viz is using d4rl ds and relay policy code. 
The dataset for training is converted using robomimic.
https://github.com/ARISE-Initiative/robomimic/blob/v0.1/robomimic/scripts/conversion/convert_d4rl.py

obs/action structure
--------------------
actions: 9 qvel [1-, 1]
obs: 9 qpos + 21 obj pos + 30 goal state
"""

# Smaller dataset with only positive demonstrations.
register(
    id="kitchen-complete-v1",
    entry_point="envs.d4rl.kitchen.kitchen_env:KitchenMicrowaveKettleLightSliderV1",
    max_episode_steps=280,
    kwargs={
        "ref_min_score": 0.0,
        "ref_max_score": 4.0,
        "dataset_url": "gs://d4rl-data/offline_rl/kitchen/mini_kitchen_microwave_kettle_light_slider-v0.hdf5",
    },
)

# Whole dataset with undirected demonstrations. A subset of the demonstrations
# solve the task.
register(
    id="kitchen-partial-v1",
    entry_point="envs.d4rl.kitchen.kitchen_env:KitchenMicrowaveKettleLightSliderV1",
    max_episode_steps=280,
    kwargs={
        "ref_min_score": 0.0,
        "ref_max_score": 4.0,
        "dataset_url": "gs://d4rl-data/offline_rl/kitchen/kitchen_microwave_kettle_light_slider-v0.hdf5",
    },
)

# Whole dataset with undirected demonstrations. No demonstration completely
# solves the task, but each demonstration partially solves different
# components of the task.
register(
    id="kitchen-mixed-v1",
    entry_point="envs.d4rl.kitchen.kitchen_env:KitchenMicrowaveKettleBottomBurnerLightV1",
    max_episode_steps=280,
    kwargs={
        "ref_min_score": 0.0,
        "ref_max_score": 4.0,
        "dataset_url": "gs://d4rl-data/offline_rl/kitchen/kitchen_microwave_kettle_bottomburner_light-v0.hdf5",
    },
)


class KitchenMicrowaveKettleLightSliderV1(KitchenMicrowaveKettleLightSliderV0):
    def render(self, mode="human"):
        if mode == "rgb_array":
            camera = engine.MovableCamera(self.sim, 1920, 2560)
            camera.set_pose(
                distance=2.2, lookat=[-0.2, 0.5, 2.0], azimuth=70, elevation=-35
            )
            img = camera.render()
            return img
        else:
            super(KitchenTaskRelaxV1, self).render()


class KitchenMicrowaveKettleBottomBurnerLightV1(
    KitchenMicrowaveKettleBottomBurnerLightV0
):
    def render(self, mode="human"):
        if mode == "rgb_array":
            camera = engine.MovableCamera(self.sim, 1920, 2560)
            camera.set_pose(
                distance=2.2, lookat=[-0.2, 0.5, 2.0], azimuth=70, elevation=-35
            )
            img = camera.render()
            return img
        else:
            super(KitchenTaskRelaxV1, self).render()


# test
if __name__ == "__main__":
    gym.make("kitchen-partial-v1")
    gym.make("kitchen-mixed-v1")
