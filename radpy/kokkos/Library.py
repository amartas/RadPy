import atexit
import contextlib
import ctypes
import os
import torch as tch
from .. import settings as stg

_library = None
_kokkos_device = None
_device_streams = {}

def LibraryPath():
    """
    Path of libradpy.so.  The environment variable RADPY_LIBRARY replaces
    the default path radpy/kokkos/lib/libradpy.so.
    """
    path = os.environ.get("RADPY_LIBRARY")
    if path:
        return path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib", "libradpy.so")

def IsAvailable():
    """True when the library file exists and CUDA is available."""
    return tch.cuda.is_available() and os.path.isfile(LibraryPath())

def Lib(device=None):
    """
    Load libradpy.so and initialize Kokkos on the first call.

    Parameters
    ----------
    device : torch device, optional
        The device that Kokkos uses for its default instance.  Only the
        first call uses this argument.  The default is the default device of
        radpy.settings.

    Returns
    -------
    ctypes.CDLL
    """
    global _library, _kokkos_device
    if _library is not None:
        return _library
    path = LibraryPath()
    if not os.path.isfile(path):
        raise RuntimeError(
            f"The Kokkos library {path} does not exist.  Build it with the command "
            "`radpy-build`, or set RADPY_LIBRARY to the path of a library.")
    device = stg.ResolveDevice(device)
    if device.type != "cuda":
        raise RuntimeError(
            f"The Kokkos library needs a CUDA device, but the device is {device}.")
    library = ctypes.CDLL(path)
    library.radpy_init.argtypes = [ctypes.c_int]
    library.radpy_init.restype = ctypes.c_int
    library.radpy_finalize.argtypes = []
    library.radpy_finalize.restype = None
    library.radpy_last_error.argtypes = []
    library.radpy_last_error.restype = ctypes.c_char_p
    library.radpy_work_float_is_f64.argtypes = []
    library.radpy_work_float_is_f64.restype = ctypes.c_int
    index = device.index if device.index is not None else tch.cuda.current_device()
    if library.radpy_init(index) != 0:
        raise RuntimeError(f"radpy_init failed: {library.radpy_last_error().decode()}")
    atexit.register(library.radpy_finalize)
    _library = library
    _kokkos_device = tch.device("cuda", index)
    return _library

def Check(return_code, name):
    """Raise an error with the message of the library for a negative code."""
    if return_code < 0:
        raise RuntimeError(f"{name} failed: {Lib().radpy_last_error().decode()}")
    return return_code

def StreamHandle(stream):
    """The CUDA stream of a torch stream in the form that the library reads."""
    return ctypes.c_void_p(stream.cuda_stream)

@contextlib.contextmanager
def KernelStream(device):
    """
    Context that gives the stream handle for a kernel call on `device`.

    The default Kokkos instance is on the device of the first Lib call.  A
    kernel on that device uses the current torch stream, so CUDA puts the
    kernel and the torch operations in sequence.  A kernel on a different
    device needs a stream of that device.  The context makes that stream the
    current torch stream and waits for the stream when it closes.
    """
    Lib(device)
    device = tch.device(device)
    index = device.index if device.index is not None else tch.cuda.current_device()
    current = tch.cuda.current_stream(device)
    if index == _kokkos_device.index or current.cuda_stream != 0:
        yield StreamHandle(current)
        return
    stream = _device_streams.get(index)
    if stream is None:
        stream = _device_streams[index] = tch.cuda.Stream(device=device)
    tch.cuda.synchronize(device)
    with tch.cuda.stream(stream):
        yield StreamHandle(stream)
    stream.synchronize()

class PointerKeeper:
    """
    Makes typed device pointers from tensors and keeps the tensors alive for
    the time of one kernel call.
    """

    def __init__(self):
        self.tensors = []

    def __call__(self, tensor, dtype):
        """
        Pointer to the data of `tensor` as a contiguous tensor of `dtype`.
        The call makes a copy only when the tensor has a different data type
        or is not contiguous.  None gives a null pointer.
        """
        if tensor is None:
            return None
        if tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self.tensors.append(tensor)
        return tensor.data_ptr()
