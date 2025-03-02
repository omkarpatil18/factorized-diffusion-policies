import time
import gym
import numpy as np


class VizD4RL:
    """
    Parent class for visualizing d4rl datasets using openai gym
    >>>>>
    Root cause of problems: In D4RL. Adroit uses mjrl mujoco_env
    kitchen redefines it, and uses dm_control backend by default
    Ant/AntMaze use gym mujoco_env
    All environments have been overriden to define new functions calls
    render_human and render_rgb to be consistent across envs
    >>>>>
    """

    def __init__(self, env_name):
        self.env = gym.make(env_name)
        env = self.env
        self.dataset = self.env.get_dataset()
        dataset = self.dataset
        # all the demos are joined, check using terminals keys:
        # sum([1 if d == True else 0 for d in dataset["terminals"]])
        self.observations = dataset["observations"]
        self.terminals = dataset["terminals"]
        # rendering env0
        FPS = 30
        self.render_skip = max(
            1, round(1.0 / (FPS * env.sim.model.opt.timestep * env.frame_skip))
        )

    def get_qpos(self, i_frame):
        raise NotImplementedError

    def get_qvel(self, i_frame):
        raise NotImplementedError

    def get_env_state(self, i_frame):
        raise NotImplementedError

    def set_sim_state(self, **kwargs):
        # set the env according to the collected demos
        raise NotImplementedError

    def viz_lite(self):
        """Simulates only the qpos of the robot- used for Kitchen, Ant"""
        # get the data- original from d4rl
        env = self.env
        for i_frame in range(self.observations.shape[0]):
            qpos = self.get_qpos(i_frame=i_frame)["qpos"]
            env.sim.data.qpos[:] = qpos.copy()
            env.sim.forward()

            if i_frame % self.render_skip == 0:
                self.env.render_human()

    def viz(self):
        """Iterates over the dataset and sets the robot and env state"""
        # get the data- original from d4rl
        env = self.env
        for i_frame in range(self.observations.shape[0]):
            self.set_sim_state(
                i_frame=i_frame,
                **self.get_qpos(i_frame),
                **self.get_qvel(i_frame),
                **self.get_env_state(i_frame)
            )
            if i_frame % self.render_skip == 0:
                self.env.render_human()
