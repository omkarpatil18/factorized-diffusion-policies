"""task space trajectory generation for the Franka Emika Panda robot."""

import numpy as np
import pybullet as p
from box_sampler import CUBE_DIM, X_BOUNDS, Y_BOUNDS, Z_BOUNDS


class Trajectory:
    """Base class for trajectory generation."""

    def __init__(self, key: str, sampler, f: float, oo_box_check=False):
        self.key = key
        self.sampler = sampler
        self.f = f
        self.traj_time = 1 / self.f + 0.1
        self.oob_check = oo_box_check

    def sample(self):
        self.x0, self.y0, self.z0 = self.sampler.sample(self.key)
        self.start_eef = [
            self.x0,
            self.y0,
            self.z0,
            *list(np.array(p.getQuaternionFromEuler([0, -np.pi, 0]))[[3, 0, 1, 2]]),
        ]

    def pos_step(self, t: float) -> np.ndarray:
        """Return the (x, y, z) coordinates as a function of time t."""

    def quat_step(self, t: float) -> np.ndarray:
        """Return the (w, x, y, z) quaternion as a function of time t."""
        return self.start_eef[3:]

    def oo_box_check(self, x, y, z):
        PAD = 0.1
        if x > X_BOUNDS[1] + PAD or x < X_BOUNDS[0] - PAD:
            return False
        if y > Y_BOUNDS[1] + PAD or y < Y_BOUNDS[0] - PAD:
            return False
        if z > Z_BOUNDS[1] + PAD or z < Z_BOUNDS[0] - PAD:
            return False
        return True


# Circle trajectory
class CircleX(Trajectory):
    """Return the (x0, y, z) coordinates of an anti-clockwise circle with radius r centered at (x0, y0, z0)
    as a function of time t and frequency f."""

    def __init__(self, r: float, **kwargs):
        self.r = r
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        y = self.r * np.sin(2 * np.pi * self.f * t) + self.y0
        z = self.r * np.cos(2 * np.pi * self.f * t) + self.z0
        return [self.x0, y, z]


class CircleY(Trajectory):
    """Return the (x, y0, z) coordinates of an anti-clockwise circle with radius r centered at (x0, y0, z0)
    as a function of time t and frequency f."""

    def __init__(self, r: float, **kwargs):
        self.r = r
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        x = self.r * np.cos(2 * np.pi * self.f * t) + self.x0
        z = self.r * np.sin(2 * np.pi * self.f * t) + self.z0
        return [x, self.y0, z]


class CircleZ(Trajectory):
    """Return the (x, y, z0) coordinates of an anti-clockwise circle with radius r centered at (x0, y0, z0)
    as a function of time t and frequency f."""

    def __init__(self, r: float, **kwargs):
        self.r = r
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        x = self.r * np.cos(2 * np.pi * self.f * t) + self.x0
        y = self.r * np.sin(2 * np.pi * self.f * t) + self.y0
        return [x, y, self.z0]


# Line trajectories
class Line(Trajectory):
    """Return the (x, y, z) coordinates of a line defined by a direction vector dir
    as a function of time t and frequency f."""

    def __init__(self, dir_vec: list, **kwargs):
        self.dir_vec = dir_vec
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        pos = list(
            np.array([self.x0, self.y0, self.z0])
            + CUBE_DIM * self.f * t * np.array(self.dir_vec)
        )
        if self.oob_check and not self.oo_box_check(*pos):
            return None
        return pos


# Spiral trajectories
class SpiralX(Trajectory):
    """Return the (x, y, z) coordinates of an anti-clockwise spiral with radius r centered at (x0, y0, z0)
    as a function of time t and frequency f."""

    def __init__(self, r: float, **kwargs):
        self.r = r
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        y = self.r * np.sin(2 * np.pi * self.f * t) + self.y0
        z = self.r * np.cos(2 * np.pi * self.f * t) + self.z0
        x = self.x0 + CUBE_DIM * self.f * t
        return [x, y, z]


class SpiralY(Trajectory):
    """Return the (x, y, z) coordinates of an anti-clockwise spiral with radius r centered at (x0, y0, z0)
    as a function of time t and frequency f."""

    def __init__(self, r: float, **kwargs):
        self.r = r
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        x = self.r * np.cos(2 * np.pi * self.f * t) + self.x0
        z = self.r * np.sin(2 * np.pi * self.f * t) + self.z0
        y = self.y0 + CUBE_DIM * self.f * t
        return [x, y, z]


class SpiralZ(Trajectory):
    """Return the (x, y, z) coordinates of an anti-clockwise spiral with radius r centered at (x0, y0, z0)
    as a function of time t and frequency f."""

    def __init__(self, r: float, **kwargs):
        self.r = r
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        x = self.r * np.cos(2 * np.pi * self.f * t) + self.x0
        y = self.r * np.sin(2 * np.pi * self.f * t) + self.y0
        z = self.z0 + CUBE_DIM * self.f * t
        return [x, y, z]
