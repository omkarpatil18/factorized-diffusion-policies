import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "../../.."))
import adroit_env  # import d4rl adroit envs
from envs.d4rl.viz_d4rl import VizD4RL

import gym
import time as timer
import time


class VizAdroit(VizD4RL):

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


class VizAdroitDoor(VizAdroit):
    """
    Adroit Door
    -----------
    qpos: 30
    action_dim: 28
    obs_dim: 39
    rob_obs_dim: 27
    env_obs_dim: 12
    """

    def get_env_state(self, i_frame):
        return {"door_body_pos": self.dataset["infos/door_body_pos"][i_frame]}


class VizAdroitHammer(VizAdroit):
    """
    Adroit Hammer
    -----------
    qpos: 33
    action_dim: 26
    obs_dim: 46
    rob_obs_dim: 33
    env_obs_dim: 13
    """

    def get_env_state(self, i_frame):
        return {"board_pos": self.dataset["infos/board_pos"][i_frame]}


class VizAdroitPen(VizAdroit):
    """
    Adroit Pen
    -----------
    qpos: 30
    action_dim: 24
    obs_dim: 45
    rob_obs_dim: 24
    env_obs_dim: 21
    """

    def get_env_state(self, i_frame):
        return {"desired_orien": self.dataset["infos/desired_orien"][i_frame]}


class VizAdroitRelocate(VizAdroit):
    """
    Adroit Relocate
    -----------
    qpos: 36
    action_dim: 30
    obs_dim: 39
    rob_obs_dim: 30
    env_obs_dim: 9
    """

    def get_env_state(self, i_frame):
        return {
            "target_pos": self.dataset["infos/target_pos"][i_frame],
            "obj_pos": self.dataset["infos/obj_pos"][i_frame],
        }


if __name__ == "__main__":
    # # door
    # viz_door = VizAdroitDoor(env_name="door-human-v1")
    # viz_door.viz()

    # # hammer
    # viz_hammer = VizAdroitHammer(env_name="hammer-human-v1")
    # viz_hammer.viz()

    # # pen
    # viz_pen = VizAdroitPen(env_name="pen-human-v1")
    # viz_pen.viz()

    # relocate
    viz_relocate = VizAdroitRelocate(env_name="relocate-human-v1")
    viz_relocate.viz()
