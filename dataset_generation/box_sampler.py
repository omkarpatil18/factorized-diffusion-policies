import numpy as np


CUBE_DIM = 0.3
X_BOUNDS = [0.3, 0.6]
Y_BOUNDS = [-0.15, 0.15]
Z_BOUNDS = [0.3, 0.6]


# Define samplers for sampling from a box
class BoxSampler:
    x_bounds = X_BOUNDS
    y_bounds = Y_BOUNDS
    z_bounds = Z_BOUNDS

    @classmethod
    def sample_pos(cls):
        pass

    @classmethod
    def sample_ori(cls):
        pass


class Sampler3D(BoxSampler):
    @classmethod
    def sample_pos(cls, *args, **kwargs):
        x = np.random.uniform(*cls.x_bounds)
        y = np.random.uniform(*cls.y_bounds)
        z = np.random.uniform(*cls.z_bounds)
        return np.array([x, y, z])


class Sampler2D(BoxSampler):
    @classmethod
    def sample_pos(cls, key):
        if "x" in key:  # sample from yz plane
            x = cls.x_bounds[0]
            y = np.random.uniform(*cls.y_bounds)
            z = np.random.uniform(*cls.z_bounds)
        elif "y" in key:  # sample from xz plane
            x = np.random.uniform(*cls.x_bounds)
            y = cls.y_bounds[0]
            z = np.random.uniform(*cls.z_bounds)
        else:  # sample from xy plane
            x = np.random.uniform(*cls.x_bounds)
            y = np.random.uniform(*cls.y_bounds)
            z = cls.z_bounds[0]
        return np.array([x, y, z])


class Sampler2DRev(BoxSampler):
    @classmethod
    def sample_pos(cls, key):
        x = cls.x_bounds[1] - 0.025
        y = 0
        z = (cls.z_bounds[0] + cls.z_bounds[1]) / 2
        return np.array([x, y, z])


class Sampler2DLXY(BoxSampler):
    @classmethod
    def sample_pos(cls, key):
        x = cls.x_bounds[0]
        y = -0.02
        z = np.random.uniform(*cls.z_bounds)
        return np.array([x, y, z])
