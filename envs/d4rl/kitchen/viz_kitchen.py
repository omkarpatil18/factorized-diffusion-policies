import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "../../.."))

import envs.d4rl.kitchen.kitchen_env  # import required to register environments
from envs.d4rl.viz_d4rl import VizD4RL
import numpy as np
import time as timer


class VizKitchen(VizD4RL):

    def get_qpos(self, i_frame):
        obs = self.observations[i_frame]
        qpos = obs[:30]
        return {"qpos": qpos}

    def get_qvel(self, i_frame):
        return {}

    def get_env_state(self, i_frame):
        return {}

    def set_sim_state(self, **kwargs):
        # reset happens automatically once the goals are achieved
        # not a lot of variation in the environment
        pass


if __name__ == "__main__":
    viz_kitchen = VizKitchen(env_name="kitchen-mixed-v1")
    viz_kitchen.viz_lite()
