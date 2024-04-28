"""Functions for generating trajectories in task space."""

import numpy as np


# Define a trajectory for the end-effector site to follow.
def circleX(
    x_plane: float, y0: float, z0: float, r: float, f: float, t: float
) -> np.ndarray:
    """Return the (x, y, z) coordinates of a anti-clockwise circle with radius r centered at (x_plane, y0, z0)
    as a function of time t and frequency f."""

    y = r * np.sin(2 * np.pi * f * t) + y0
    z = r * np.cos(2 * np.pi * f * t) + z0
    return np.array([x_plane, y, z])


def circleY(
    x0: float, y_plane: float, z0: float, r: float, f: float, t: float
) -> np.ndarray:
    """Return the (x, y, z) coordinates of a anti-clockwise circle with radius r centered at (x0, y_plane, z0)
    as a function of time t and frequency f."""

    x = r * np.cos(2 * np.pi * f * t) + x0
    z = r * np.sin(2 * np.pi * f * t) + z0
    return np.array([x, y_plane, z])


def circleZ(
    x0: float, y0: float, z_plane: float, r: float, f: float, t: float
) -> np.ndarray:
    """Return the (x, y, z) coordinates of a anti-clockwise circle with radius r centered at (x0, y0, z_plane)
    as a function of time t and frequency f."""

    x = r * np.cos(2 * np.pi * f * t) + x0
    y = r * np.sin(2 * np.pi * f * t) + y0
    return np.array([x, y, z_plane])


def line(p1: np.ndarray, p2: np.ndarray, f: float, t: float) -> np.ndarray:
    """Return the (x, y, z) coordinates of a line between points p1 and p2
    as a function of time t and frequency f."""
    return p1 + (p2 - p1) * f * t


def spiralZ(
    r: float, h: float, k: float, f: float, z_axis: float, t: float
) -> np.ndarray:
    """Return the (x, y, z) coordinates of a spiral with radius r centered at (h, k, z_axis)
    as a function of time t and frequency f."""
    x = r * np.cos(2 * np.pi * f * t) + h
    y = r * np.sin(2 * np.pi * f * t) + k
    z = z_axis + 0.1 * t
    return np.array([x, y, z])


def spiralX(
    r: float, h: float, k: float, f: float, x_axis: float, t: float
) -> np.ndarray:
    """Return the (x, y, z) coordinates of a spiral with radius r centered at (x_axis, h, k)
    as a function of time t and frequency f."""
    y = r * np.cos(2 * np.pi * f * t) + h
    z = r * np.sin(2 * np.pi * f * t) + k
    x = x_axis + 0.1 * t
    return np.array([x, y, z])


def spiralY(
    r: float, h: float, k: float, f: float, y_axis: float, t: float
) -> np.ndarray:
    """Return the (x, y, z) coordinates of a spiral with radius r centered at (h, y_axis, k)
    as a function of time t and frequency f."""
    x = r * np.cos(2 * np.pi * f * t) + h
    z = r * np.sin(2 * np.pi * f * t) + k
    y = y_axis + 0.1 * t
    return np.array([x, y, z])
