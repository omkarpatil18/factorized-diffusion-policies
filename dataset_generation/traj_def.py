from box_sampler import Sampler2D, Sampler3D

# Points
POINT = {
    "key": "point",
    "sampler": Sampler3D,
    "f": 1,
}

# Lines
LINE_X = {
    "key": "line_x",
    "sampler": Sampler2D,
    "f": 0.5,
    "dir_vec": [1, 0, 0],
}
LINE_Y = {
    "key": "line_y",
    "sampler": Sampler2D,
    "f": 0.5,
    "dir_vec": [0, 1, 0],
}
LINE_Z = {
    "key": "line_z",
    "sampler": Sampler2D,
    "f": 0.5,
    "dir_vec": [0, 0, 1],
}

# Diagonals
LINE_XY = {
    "key": "line_xy",
    "sampler": Sampler3D,
    "f": 0.5,
    "dir_vec": [1, 1, 0],
}
LINE_YZ = {
    "key": "line_yz",
    "sampler": Sampler3D,
    "f": 0.5,
    "dir_vec": [0, 1, 1],
}
LINE_XZ = {
    "key": "line_xz",
    "sampler": Sampler3D,
    "f": 0.5,
    "dir_vec": [1, 0, 1],
}

# Circles
CIRCLE_X = {
    "key": "circle_x",
    "sampler": Sampler3D,
    "f": 1,
    "r": 0.05,
}
CIRCLE_Y = {
    "key": "circle_y",
    "sampler": Sampler3D,
    "f": 1,
    "r": 0.05,
}
CIRCLE_Z = {
    "key": "circle_z",
    "sampler": Sampler3D,
    "f": 1,
    "r": 0.05,
}

# 2D Springs
SPRING_YZ = {
    "key": "spring_yz",
    "sampler": Sampler3D,
    "f": 1,
    "r": 0.05,
}
SPRING_XZ = {
    "key": "spring_xz",
    "sampler": Sampler3D,
    "f": 1,
    "r": 0.05,
}
SPRING_XY = {
    "key": "spring_xy",
    "sampler": Sampler3D,
    "f": 1,
    "r": 0.05,
}


# Spirals
SPIRAL_X = {
    "key": "spiral_x",
    "sampler": Sampler2D,
    "f": 0.5,
    "r": 0.05,
}
SPIRAL_Y = {
    "key": "spiral_y",
    "sampler": Sampler2D,
    "f": 0.5,
    "r": 0.05,
}

SPIRAL_Z = {
    "key": "spiral_z",
    "sampler": Sampler2D,
    "f": 0.5,
    "r": 0.05,
}
