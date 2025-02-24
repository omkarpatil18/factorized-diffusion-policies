import time
import gym
import skvideo
import numpy as np


class VizD4RL:
    """Parent class for visualizing d4rl datasets using openai gym"""

    def __init__(self, env_name, render="onscreen"):
        self.env = gym.make(env_name)
        env = self.env
        self.dataset = self.env.get_dataset()
        dataset = self.dataset
        # all the demos are joined, check using terminals keys:
        # sum([1 if d == True else 0 for d in dataset["terminals"]])
        self.observations = dataset["observations"]
        self.terminals = dataset["terminals"]
        # rendering env
        FPS = 30
        self.render_skip = max(
            1, round(1.0 / (FPS * env.sim.model.opt.timestep * env.frame_skip))
        )
        self.render = render
        self.viewer(mode="initialize", render=render)

    def get_qpos(self, i_frame):
        raise NotImplementedError

    def get_qvel(self, i_frame):
        raise NotImplementedError

    def get_env_state(self, i_frame):
        raise NotImplementedError

    def set_sim_state(self, **kwargs):
        # set the env according to the collected demos
        raise NotImplementedError

    def viz_qpos(self, slow_down=False):
        """Simulates only the qpos of the robot- used for Kitchen"""
        # get the data- original from d4rl
        env = self.env
        for i_frame in range(self.observations.shape[0]):
            qpos = self.get_qpos(i_frame=i_frame)["qpos"]
            env.sim.data.qpos[:] = qpos.copy()
            env.sim.forward()

            if i_frame % self.render_skip == 0:
                self.viewer(mode="render", render=self.render)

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
                self.viewer(mode="render", render=self.render)
            time.sleep(0.01)
        # # save ds rollout videos
        # viewer(env, mode="save", filename=filename, render=render)

    def viewer(
        self,
        mode="initialize",
        filename="video",
        frame_size=(480, 480),
        camera_id=0,
        render=None,
    ):
        # modified from adept_envs
        env = self.env
        if render == "onscreen":
            env.mj_render()
        elif render == "gym_onscreen":
            env.render()

        elif render == "offscreen":

            global render_buffer
            if mode == "initialize":
                render_buffer = []
                mode = "render"

            if mode == "render":
                curr_frame = env.render(mode="rgb_array")
                render_buffer.append(curr_frame)

            if mode == "save":
                skvideo.io.vwrite(filename, np.asarray(render_buffer))
                print("\noffscreen buffer saved", filename)

        elif render == "None":
            pass

        else:
            print("unknown render: ", render)
