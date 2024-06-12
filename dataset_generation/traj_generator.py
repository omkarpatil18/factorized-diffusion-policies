"""task space trajectory generation for the Franka Emika Panda robot."""

import copy
import numpy as np
from scipy.spatial.transform import Rotation as radius
from .box_sampler import CUBE_DIM, X_BOUNDS, Y_BOUNDS, Z_BOUNDS


class Trajectory:
    """Base class for trajectory generation."""

    def __init__(self, key: str, sampler, freq: float, oo_box_check=True, **kwargs):
        """
        Initialize the trajectory object.
        key: str, key to identify the trajectory.
        sampler: Sampler2D or Sampler3D object.
        freq: float, frequency of the trajectory.
        oo_box_check: bool, whether to check if the trajectory is within the bounds of the workspace.
        """
        self.key = key
        self.sampler = sampler
        self.freq = freq
        self.traj_time = 1 / self.freq + 0.1
        self.oob_check = oo_box_check

    def sample(self, sample_ori=False):
        """Sample the initial position of the trajectory."""
        self.x0, self.y0, self.z0 = self.sampler.sample_pos(self.key)
        if sample_ori:
            x_sample = np.random.uniform(-1, 1)
            y_sample = np.random.uniform(0.775, 1.225)
            self.euler_angles = [np.pi / 8 * x_sample, np.pi * y_sample, 0]
            rot = radius.from_euler("xyz", self.euler_angles)
            quat = list(rot.as_quat()[[3, 0, 1, 2]])
        else:
            self.euler_angles = [0, np.pi, 0]
            rot = radius.from_euler("xyz", self.euler_angles)
            quat = list(rot.as_quat()[[3, 0, 1, 2]])
        self.start_eef = [self.x0, self.y0, self.z0, *quat]

    def pos_step(self, t: float) -> np.ndarray:
        """Return the (x, y, z) coordinates as a function of time t."""

    def quat_step(self, t: float) -> np.ndarray:
        """Return the (w, x, y, z) quaternion as a function of time t."""
        return self.start_eef[3:]

    def oo_box_check(self, x, y, z):
        PAD = -0.05
        if x > X_BOUNDS[1] + PAD or x < X_BOUNDS[0] - abs(PAD):
            return False
        if y > Y_BOUNDS[1] + abs(PAD) or y < Y_BOUNDS[0] - abs(PAD):
            return False
        if z > Z_BOUNDS[1] + abs(PAD) or z < Z_BOUNDS[0] - abs(PAD):
            return False
        return True


# Pendulum trajectories
class Pendulum(Trajectory):
    """Return the quat of the eef fixed at a Pendulum as a function of time t and frequency freq."""

    def pos_step(self, t: float) -> np.ndarray:
        pos = [self.x0, self.y0, self.z0]
        if self.oob_check and not self.oo_box_check(*pos):
            return None
        return pos


# Oscillating eef with fixed position
class OscillateXAxis(Pendulum):
    """Return the quat of the eef fixed at a Pendulum and oscillating (90) about the X-axis."""

    def __init__(self, ampl=np.pi / 4, **kwargs):
        super().__init__(**kwargs)
        self.ampl = ampl

    def quat_step(self, t: float) -> np.ndarray:
        theta0 = self.euler_angles[0]
        theta = self.ampl * np.sin(2 * np.pi * self.freq * t) + theta0
        rot = radius.from_euler(
            "xyz", [theta, self.euler_angles[1], self.euler_angles[2]]
        )
        return list(rot.as_quat()[[3, 0, 1, 2]])


class OscillateYAxis(Pendulum):
    """Return the quat of the eef fixed at a Pendulum and oscillating (90) about the Y-axis."""

    def __init__(self, ampl=np.pi / 4, **kwargs):
        super().__init__(**kwargs)
        self.ampl = ampl

    def quat_step(self, t: float) -> np.ndarray:
        theta0 = self.euler_angles[1]
        theta = self.ampl * np.sin(2 * np.pi * self.freq * t) + theta0
        rot = radius.from_euler(
            "xyz", [self.euler_angles[0], theta, self.euler_angles[2]]
        )
        return list(rot.as_quat()[[3, 0, 1, 2]])


class OscillateZAxis(Pendulum):
    """Return the quat of the eef fixed at a Pendulum and oscillating (90) about the Z-axis."""

    def __init__(self, ampl=np.pi / 4, **kwargs):
        super().__init__(**kwargs)
        self.ampl = ampl

    def quat_step(self, t: float) -> np.ndarray:
        theta0 = self.euler_angles[2]
        theta = self.ampl * np.sin(2 * np.pi * self.freq * t) + theta0
        rot = radius.from_euler(
            "xyz", [self.euler_angles[0], self.euler_angles[1], theta]
        )
        return list(rot.as_quat()[[3, 0, 1, 2]])


# Line trajectories
class Line(Trajectory):
    """Return the (x, y, z) coordinates of a line defined by a direction vector dir
    as a function of time t and frequency freq."""

    def __init__(self, dir_vec: list, **kwargs):
        self.dir_vec = dir_vec
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        pos = list(
            np.array([self.x0, self.y0, self.z0])
            + CUBE_DIM * self.freq * t * np.array(self.dir_vec)
        )
        if self.oob_check and not self.oo_box_check(*pos):
            return None
        return pos


class Vibrate(Line):
    """Return the (x, y, z) coordinates of shaking about a point along the
    direction vector dir as a function of time t and frequency freq."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        pos = list(
            np.array([self.x0, self.y0, self.z0])
            + 0.01 * np.sin(8 * np.pi * self.freq * t) * np.array(self.dir_vec)
        )
        if self.oob_check and not self.oo_box_check(*pos):
            return None
        return pos


class TwoModes(Trajectory):

    def __init__(self, dir_vec: list, **kwargs):
        self.dir_vec = dir_vec
        self.mode = 0
        self.radius = CUBE_DIM / 2
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        y = self.y0 + self.radius * np.sin(np.pi * self.freq * t * self.mode) / 1.2
        z = self.z0 - self.radius * np.sin(np.pi * self.freq * t) / 1.2
        pos = list(
            np.array([self.x0, y, z])
            - CUBE_DIM * self.freq * t * np.array(self.dir_vec) / 1.2
        )
        # if self.oob_check and not self.oo_box_check(*pos):
        #     return None
        return pos

    def sample(self, sample_ori=False):
        """Sample the initial position of the trajectory."""
        super().sample(sample_ori)
        self.mode = np.random.choice([1, -1])


class LineXOrY(Trajectory):

    def __init__(self, dir_vec: list, **kwargs):
        self.dir_vec = dir_vec
        self.mode = 0
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        dir_vec = copy.copy(self.dir_vec)
        dir_vec[int(self.mode)] = 0
        pos = list(
            np.array([self.x0, self.y0, self.z0])
            + CUBE_DIM * self.freq * t * np.array(dir_vec)
        )
        # if self.oob_check and not self.oo_box_check(*pos):
        #     return None
        return pos

    def sample(self, sample_ori=True):
        """Sample the initial position of the trajectory."""
        super().sample(sample_ori)
        self.mode = np.random.choice([0, 1])


# Circle trajectory
class CircleX(Trajectory):
    """Return the (x0, y, z) coordinates of an circle with radius radius centered at (x0, y0, z0)
    as a function of time t and frequency freq."""

    def __init__(self, radius: float = 0.05, clockwise: bool = True, **kwargs):
        self.radius = radius
        self.clockwise = clockwise
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        y = (
            self.radius
            * np.sin(4 * np.pi * self.freq * t * (1 if self.clockwise else -1))
            + self.y0
        )
        z = (
            self.radius
            * np.cos(4 * np.pi * self.freq * t * (1 if self.clockwise else -1))
            + self.z0
        )
        return [self.x0, y, z]

    def sample(self, sample_ori=False):
        super().sample(sample_ori)
        self.start_eef[1] = self.y0
        self.start_eef[2] = self.z0 + self.radius


class CircleY(Trajectory):
    """Return the (x, y0, z) coordinates of an anti-clockwise circle with radius radius centered at (x0, y0, z0)
    as a function of time t and frequency freq."""

    def __init__(self, radius: float, **kwargs):
        self.radius = radius
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        x = self.radius * np.cos(4 * np.pi * self.freq * t) + self.x0
        z = self.radius * np.sin(4 * np.pi * self.freq * t) + self.z0
        return [x, self.y0, z]

    def sample(self, sample_ori=False):
        super().sample(sample_ori)
        self.start_eef[0] = self.x0 + self.radius
        self.start_eef[2] = self.z0


class CircleZ(Trajectory):
    """Return the (x, y, z0) coordinates of an anti-clockwise circle with radius radius centered at (x0, y0, z0)
    as a function of time t and frequency freq."""

    def __init__(self, radius: float = 0.05, clockwise: bool = True, **kwargs):
        self.radius = radius
        self.clockwise = clockwise
        super().__init__(**kwargs)

    def pos_step(self, t: float) -> np.ndarray:
        x = (
            self.radius
            * np.cos(4 * np.pi * self.freq * t * (-1 if self.clockwise else 1))
            + self.x0
        )
        y = (
            self.radius
            * np.sin(4 * np.pi * self.freq * t * (-1 if self.clockwise else 1))
            + self.y0
        )
        return [x, y, self.z0]

    def sample(self, sample_ori=False):
        super().sample(sample_ori)
        self.start_eef[0] = self.x0 + self.radius
        self.start_eef[1] = self.y0


# Spiral trajectories
class SpiralX(CircleX):
    """Return the (x, y, z) coordinates of an anti-clockwise spiral with radius radius centered at (x0, y0, z0)
    as a function of time t and frequency freq."""

    def pos_step(self, t: float) -> np.ndarray:
        y = self.radius * np.sin(4 * np.pi * self.freq * t) + self.y0
        z = self.radius * np.cos(4 * np.pi * self.freq * t) + self.z0
        x = self.x0 + CUBE_DIM * self.freq * t
        return [x, y, z]


class SpiralY(CircleY):
    """Return the (x, y, z) coordinates of an anti-clockwise spiral with radius radius centered at (x0, y0, z0)
    as a function of time t and frequency freq."""

    def pos_step(self, t: float) -> np.ndarray:
        x = self.radius * np.cos(4 * np.pi * self.freq * t) + self.x0
        z = self.radius * np.sin(4 * np.pi * self.freq * t) + self.z0
        y = self.y0 + CUBE_DIM * self.freq * t
        return [x, y, z]


class SpiralZ(CircleZ):
    """Return the (x, y, z) coordinates of an anti-clockwise spiral with radius radius centered at (x0, y0, z0)
    as a function of time t and frequency freq."""

    def pos_step(self, t: float) -> np.ndarray:
        x = self.radius * np.sin(4 * np.pi * self.freq * t) + self.x0
        y = self.radius * np.cos(4 * np.pi * self.freq * t) + self.y0
        z = self.z0 + CUBE_DIM * self.freq * t
        return [x, y, z]


# 2D Spring trajectories
class SpringYZ(CircleX):
    """Return the (x, y, z) coordinates of an anti-clockwise spring with radius 'radius' centered at
    (
        x0,
        y0 + self.radius * np.sin(4 * np.pi * self.freq * t) + CUBE_DIM * self.freq * t,
        z0 + self.radius * np.cos(4 * np.pi * self.freq * t)
    )
    as a function of time t and frequency freq.
    """

    def pos_step(self, t: float) -> np.ndarray:
        y = (
            self.radius * np.sin(4 * np.pi * self.freq * t)
            + self.y0
            + CUBE_DIM * self.freq * t / 2
        )
        z = self.radius * np.cos(4 * np.pi * self.freq * t) + self.z0
        x = self.x0
        return [x, y, z]


class SpringZX(CircleY):
    """Return the (x, y, z) coordinates of an anti-clockwise spring with radius 'radius' centered at
    (
        x0 + self.radius * np.cos(4 * np.pi * self.freq * t),
        y0,
        z0 + self.radius * np.sin(4 * np.pi * self.freq * t) + CUBE_DIM * self.freq * t / 2
    )
    as a function of time t and frequency freq.
    """

    def pos_step(self, t: float) -> np.ndarray:
        x = self.radius * np.cos(4 * np.pi * self.freq * t) + self.x0
        z = (
            self.radius * np.sin(4 * np.pi * self.freq * t)
            + self.z0
            + CUBE_DIM * self.freq * t / 2
        )
        y = self.y0
        return [x, y, z]


class SpringXY(CircleZ):
    """Return the (x, y, z) coordinates of an anti-clockwise spring with radius 'radius' centered at
    (
        x0 + self.radius * np.sin(4 * np.pi * self.freq * t) + CUBE_DIM * self.freq * t / 2
        y0 + self.radius * np.cos(4 * np.pi * self.freq * t),
        z0
    )
    as a function of time t and frequency freq.
    """

    def pos_step(self, t: float) -> np.ndarray:
        x = (
            self.radius * np.sin(4 * np.pi * self.freq * t)
            + self.x0
            + CUBE_DIM * self.freq * t / 2
        )
        y = self.radius * np.cos(4 * np.pi * self.freq * t) + self.y0
        z = self.z0
        return [x, y, z]


# Ghost trajectories
class GhostX(OscillateXAxis):
    """Return the (x, y0, z0) coordinates of a ghost trajectory as a function of time t and frequency freq."""

    def pos_step(self, t: float) -> np.ndarray:
        y = self.y0
        z = self.z0
        x = self.x0 + CUBE_DIM * self.freq * t
        return [x, y, z]


class GhostY(OscillateYAxis):
    """Return the (x0, y, z0) coordinates of a ghost trajectory as a function of time t and frequency freq."""

    def pos_step(self, t: float) -> np.ndarray:
        x = self.x0
        z = self.z0
        y = self.y0 + CUBE_DIM * self.freq * t
        return [x, y, z]


class GhostZ(OscillateZAxis):
    """Return the (x0, y0, z) coordinates of a ghost trajectory as a function of time t and frequency freq."""

    def pos_step(self, t: float) -> np.ndarray:
        x = self.x0
        y = self.y0
        z = self.z0 + CUBE_DIM * self.freq * t
        return [x, y, z]


class HesitateX(Trajectory):
    pass


class HesitateY(Trajectory):
    pass


class HesitateZ(Trajectory):
    pass


class ShakeyX(Trajectory):
    pass


class ShakeyY(Trajectory):
    pass


class ShakeyZ(Trajectory):
    pass
