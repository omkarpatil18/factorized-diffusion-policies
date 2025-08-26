import numpy as np
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import JointVelocity, JointPosition
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.environment import Environment
from rlbench.observation_config import ObservationConfig
from rlbench.tasks import (
    RemoveCups,
    StackCups,
    PlaceCups,
    LightBulbIn,
    ScrewNail,
    WipeDesk,
    SweepToDustpan,
    StraightenRope,
    StackBlocks,
    BasketballInHoop,
    PickAndLift,
    StackWine,
    StackChairs,
    ReachAndDrag,
    ReachTarget,
    TurnTap,
    OpenJar,
    PourFromCupToCup,
    PutItemInDrawer,
    SlideCabinetOpenAndPlaceCups,
    EmptyDishwasher,
    PutBooksOnBookshelf,
    PutTrayInOven,
    SetTheTable,
    WaterPlants,
    EmptyContainer,
    PickAndLiftSmall,
    OpenGrill,
    TurnOvenOn,
    MoveHanger,
    TakeUmbrellaOutOfUmbrellaStand,
    PutPlateInColoredDishRack,
    PushButton,
    PressSwitch,
    TakeToiletRollOffStand,
    UnplugCharger
)
import time

TASK = PushButton

obs_config = ObservationConfig()
obs_config.set_all(True)

env = Environment(
    action_mode=MoveArmThenGripper(
        arm_action_mode=JointPosition(), gripper_action_mode=Discrete()
    ),
    obs_config=obs_config,
    robot_setup="panda",
    headless=False,
)
env.launch()

steps_per_task = 100
num_episodes = 5

task = env.get_task(TASK)
task.sample_variation()  # random variation
demo = task.get_demos(1, live_demos=True)

for e in range(num_episodes):
    print("Reset Episode")
    descriptions, obs = task.reset()
    for i in range(steps_per_task):
        action = np.random.random(env.action_shape)
        start = time.perf_counter()
        obs, reward, terminate = task.step(action)
        print(f"step time: {time.perf_counter()-start}")

print("Done")
env.shutdown()
