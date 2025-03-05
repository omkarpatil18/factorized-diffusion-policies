import sys
import os
import numpy as np
from gym.envs.registration import register

sys.path.append(os.path.join(os.path.dirname(__file__), "../../.."))

import d4rl  # Import required to register environments, you may need to also import the submodule
from d4rl import infos
from d4rl.locomotion import ant, wrappers, maze_env

register(
    id="antmaze-umaze-v2",
    entry_point="envs.d4rl.antmaze.antmaze_env:make_ant_maze_env_v2",
    max_episode_steps=700,
    kwargs={
        "maze_map": maze_env.U_MAZE_TEST,
        "reward_type": "sparse",
        "dataset_url": "http://rail.eecs.berkeley.edu/datasets/offline_rl/ant_maze_v2/Ant_maze_u-maze_noisy_multistart_False_multigoal_False_sparse_fixed.hdf5",
        "non_zero_reset": False,
        "eval": True,
        "maze_size_scaling": 4.0,
        "ref_min_score": 0.0,
        "ref_max_score": 1.0,
        "v2_resets": True,
    },
)

register(
    id="antmaze-umaze-diverse-v2",
    entry_point="envs.d4rl.antmaze.antmaze_env:make_ant_maze_env_v2",
    max_episode_steps=700,
    kwargs={
        "maze_map": maze_env.U_MAZE_TEST,
        "reward_type": "sparse",
        "dataset_url": "http://rail.eecs.berkeley.edu/datasets/offline_rl/ant_maze_v2/Ant_maze_u-maze_noisy_multistart_True_multigoal_True_sparse_fixed.hdf5",
        "non_zero_reset": False,
        "eval": True,
        "maze_size_scaling": 4.0,
        "ref_min_score": 0.0,
        "ref_max_score": 1.0,
        "v2_resets": True,
    },
)


register(
    id="antmaze-medium-diverse-v2",
    entry_point="envs.d4rl.antmaze.antmaze_env:make_ant_maze_env_v2",
    max_episode_steps=1000,
    kwargs={
        "maze_map": maze_env.BIG_MAZE_TEST,
        "reward_type": "sparse",
        "dataset_url": "http://rail.eecs.berkeley.edu/datasets/offline_rl/ant_maze_v2/Ant_maze_big-maze_noisy_multistart_True_multigoal_True_sparse_fixed.hdf5",
        "non_zero_reset": False,
        "eval": True,
        "ref_min_score": 0.0,
        "maze_size_scaling": 4.0,
        "ref_max_score": 1.0,
        "v2_resets": True,
    },
)

register(
    id="antmaze-large-diverse-v2",
    entry_point="envs.d4rl.antmaze.antmaze_env:make_ant_maze_env_v2",
    max_episode_steps=1000,
    kwargs={
        "maze_map": maze_env.HARDEST_MAZE_TEST,
        "reward_type": "sparse",
        "dataset_url": "http://rail.eecs.berkeley.edu/datasets/offline_rl/ant_maze_v2/Ant_maze_hardest-maze_noisy_multistart_True_multigoal_True_sparse_fixed.hdf5",
        "non_zero_reset": False,
        "eval": True,
        "maze_size_scaling": 4.0,
        "ref_min_score": 0.0,
        "ref_max_score": 1.0,
        "v2_resets": True,
    },
)


class AntMazeEnvV2(ant.AntMazeEnv):

    def render_human(self, *args, **kwargs):
        return self.render()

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


class NormalizedBoxEnvV1(wrappers.NormalizedBoxEnv):

    def render_human(self, **kwargs):
        return self._wrapped_env.render_human(**kwargs)

    def render_rgb(self, **kwargs):
        return self._wrapped_env.render_rgb(**kwargs)


def make_ant_maze_env_v2(**kwargs):
    env = AntMazeEnvV2(**kwargs)
    return NormalizedBoxEnvV1(env)
