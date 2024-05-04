import numpy as np
import sys

sys.path.append("/home/omkar/src/compositional_dance")
sys.path.append("/home/local/ASUAD/opatil3/src/compositional_dance")
from dataset_generation.utils import set_seed
from diff_ik.diffik import GenerateDemosFromDiffIK
# fmt: off
from dataset_generation.traj_def import (
    POINT, LINE_X, LINE_Y, LINE_Z, CIRCLE_X, CIRCLE_Y, CIRCLE_Z, SPRING_XZ, SPRING_XY, SPRING_YZ, 
    LINE_XY, LINE_YZ, LINE_XZ, SPIRAL_X, SPIRAL_Y, SPIRAL_Z
)
from dataset_generation.traj_generator import (
    OscillateXAxis, OscillateYAxis, OscillateZAxis, Line, 
    CircleX, CircleY, CircleZ, SpiralX, SpiralY, SpiralZ, SpringYZ, SpringXY, SpringXZ
)
# fmt: on

set_seed(42)


tg = SpringXY(**SPRING_XY, oo_box_check=True)
planner = GenerateDemosFromDiffIK(tg, sample_ori=False, gui=True)
NUM_DEMOS = 10
idx = 0
while idx < NUM_DEMOS:
    print("Generating demo idx: ", idx)

    if planner.gen_demo():
        idx += 1
planner.save_data(tg.key)
