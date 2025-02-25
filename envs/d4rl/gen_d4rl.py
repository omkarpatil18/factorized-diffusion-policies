import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from scripts.convert_d4rl import convert_d4rl
from scripts.split_train_val import split_train_val_from_hdf5
from utils.misc import DATA_DIR

# for agent in ["hammer", "pen", "relocate", "door"]:
#     for dataset in ["human", "expert", "cloned"]:
#         env_name = "%s-%s-v1" % (agent, dataset)

#         # generate the ds
#         convert_d4rl(env_name, DATA_DIR)

#         # split the ds
#         ds_path = os.path.join(
#             DATA_DIR, "d4rl", "converted", f"{env_name.replace('-', '_')}.hdf5"
#         )
#         split_train_val_from_hdf5(hdf5_path=ds_path)

#         # rename the ds
#         new_ds_path = ds_path.replace("_v1", "").replace("_v2", "")
#         os.rename(ds_path, new_ds_path)


# for agent in ["antmaze"]:
#     for dataset in ["umaze", "medium-diverse", "large-diverse"]:
#         env_name = "%s-%s-v2" % (agent, dataset)

#         # generate the ds
#         convert_d4rl(env_name, DATA_DIR)

#         # split the ds
#         ds_path = os.path.join(
#             DATA_DIR, "d4rl", "converted", f"{env_name.replace('-', '_')}.hdf5"
#         )
#         split_train_val_from_hdf5(hdf5_path=ds_path)

#         # rename the ds
#         new_ds_path = ds_path.replace("-v1", "").replace("-v2", "")
#         os.rename(ds_path, new_ds_path)
