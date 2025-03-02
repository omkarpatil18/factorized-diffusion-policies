import sys
import os
from gym.envs.registration import register

sys.path.append(os.path.join(os.path.dirname(__file__), "../../.."))

import d4rl  # Import required to register environments, you may need to also import the submodule
from d4rl.gym_mujoco.gym_envs import OfflineAntEnv
from d4rl import infos
from envs.d4rl.viz_d4rl import VizD4RL
import envs.d4rl.antmaze.antmaze_env

# V1 envs
for agent in [
    "ant",
    # 'hopper', 'halfcheetah', 'walker2d'
]:
    for dataset in [
        "random",
        "medium",
        "expert",
        # "medium-expert",
        # "medium-replay",
        # "full-replay",
    ]:
        for version in [
            # "v1",
            "v2"
        ]:
            env_name = "%s-%s-%s" % (agent, dataset, version)
            d4rl_url = f"http://rail.eecs.berkeley.edu/datasets/offline_rl/gym_mujoco_v2/{env_name.replace('ant-', 'ant_')}.hdf5"
            register(
                id=env_name,
                entry_point="d4rl.gym_mujoco.gym_envs:get_%s_env"
                % agent.replace("halfcheetah", "cheetah").replace("walker2d", "walker"),
                max_episode_steps=1000,
                kwargs={
                    "deprecated": version != "v2",
                    "ref_min_score": infos.REF_MIN_SCORE[env_name],
                    "ref_max_score": infos.REF_MAX_SCORE[env_name],
                    "dataset_url": d4rl_url,
                },
            )


class VizAnt(VizD4RL):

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
    viz_ant = VizAnt(env_name="ant-expert-v2")
    viz_ant.viz_lite()
