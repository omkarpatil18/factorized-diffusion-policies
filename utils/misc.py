import os
import random
import torch
import numpy as np

# HOME = "/home/omkar/"
HOME = "/home/local/ASUAD/opatil3/"
DATA_DIR = os.path.join(HOME, "datasets/compositional_dance")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")
