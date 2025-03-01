import sys
import os
from gym.envs.registration import register

sys.path.append(os.path.join(os.path.dirname(__file__), "../../.."))

import d4rl  # Import required to register environments, you may need to also import the submodule
from d4rl import locomotion
from envs.d4rl.viz_d4rl import VizD4RL


class VizAntMaze(VizD4RL):
    """
    Ant maze
    -----------
    qpos: 13
    action_dim: 8
    obs_dim: 29
    rob_obs_dim: 27
    env_obs_dim: 2
    """

    def get_qpos(self, i_frame):
        qpos = self.dataset["infos/qpos"]
        return {"qpos": qpos[i_frame]}

    def get_qvel(self, i_frame):
        qvel = self.dataset["infos/qvel"]
        return {"qvel": qvel[i_frame]}

    def get_env_state(self, i_frame):
        return {}

    def set_sim_state(self, **kwargs):
        # set the env according to the collected demos
        init_state_dict = {**kwargs}
        self.env.set_env_state(init_state_dict)


if __name__ == "__main__":
    viz_ant_maze = VizAntMaze(env_name="antmaze-umaze-v2", render="gym_onscreen")
    viz_ant_maze.viz_qpos()
