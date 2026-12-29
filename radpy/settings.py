import os
import torch as tch

# The default data type of all floating-point fields
DTYPE = tch.float64

_REPOSITORY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path of the atomic database that the tests use.  The environment variable
# RADPY_ATOMIC_DATA sets it.  Without the variable, it is the database in the
# repository
ATOMIC_DATA_PATH = os.environ.get("RADPY_ATOMIC_DATA") or os.path.join(
    _REPOSITORY_DIR, "examples", "atomic_data", "atomic_cmfgen.h5")

def _InitialDevice():
    name = os.environ.get("RADPY_DEVICE")
    if name:
        return tch.device(name)
    return tch.device("cuda:0" if tch.cuda.is_available() else "cpu")

# The default device of a new mesh.  The environment variable RADPY_DEVICE
# sets it.  Without the variable, it is the first CUDA device, or the host
# when CUDA is not available
DEVICE = _InitialDevice()

def SetDevice(device):
    """Set the default device of each mesh that is made after this call."""
    global DEVICE
    DEVICE = tch.device(device)

def ResolveDevice(device=None):
    """Return `device` as a torch device, or the default device for None."""
    return DEVICE if device is None else tch.device(device)
