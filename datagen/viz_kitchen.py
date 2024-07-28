import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.misc import DATA_DIR, HOME

# Handle external imports
sys.path.append(
    os.path.join(HOME, "src/relay-policy-learning/adept_envs")
)  # for adept_envs
import adept_envs
import gym
import numpy as np
import time as timer
import d4rl  # Import required to register environments, you may need to also import the submodule
import skvideo.io


# modified from adept_envs
def viewer(
    env,
    mode="initialize",
    filename="video",
    frame_size=(640, 480),
    camera_id=0,
    render=None,
):
    if render == "onscreen":
        env.mj_render()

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


def viz_kitchen(render="onscreen"):
    # get the data
    data_env = gym.make("kitchen-mixed-v0")
    dataset = data_env.get_dataset()
    observations = dataset["observations"]

    # rendering env
    env = gym.make("kitchen_relax-v1")
    FPS = 30
    render_skip = max(
        1, round(1.0 / (FPS * env.sim.model.opt.timestep * env.frame_skip))
    )
    t0 = timer.time()

    viewer(env, mode="initialize", render=render)
    for i_frame in range(observations.shape[0]):
        obs = observations[i_frame]
        qpos = obs[:30]
        env.sim.data.qpos[:] = qpos.copy()
        env.sim.forward()

        if i_frame % render_skip == 0:
            viewer(env, mode="render", render=render)

    # viewer(env, mode="save", filename=filename, render=render)
    print("time taken = %f" % (timer.time() - t0))


if __name__ == "__main__":
    viz_kitchen()
