import ctypes
from ..kokkos import Library

# ctypes interface to the Kokkos kernel of the temperature of radiative
# equilibrium.  The structure has the fields of radpy_state.h in the same
# sequence

_VOID_P, _I64, _F64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double

class StateTemperatureArgs(ctypes.Structure):
    _fields_ = [("alpha_abs", _VOID_P), ("nu_edges", _VOID_P), ("E_absorbed", _VOID_P),
                ("log_T_low", _VOID_P), ("log_T_high", _VOID_P),
                ("n_cells", _I64), ("n_bins", _I64),
                ("h_planck", _F64), ("kB", _F64),
                ("planck_total_coefficient", _F64), ("planck_series_switch", _F64),
                ("planck_normalization", _F64),
                ("T_min", _F64), ("T_max", _F64),
                ("max_iter", _I64),
                ("x_tolerance", _F64), ("residual_tolerance", _F64),
                ("boundary_tolerance", _F64),
                ("log_T", _VOID_P), ("flags", _VOID_P), ("diagnostics", _VOID_P)]

_ready = False

def Temperature(args, device):
    """
    Call the temperature root kernel on `device`.  Returns the largest
    number of iterations of a cell.
    """
    global _ready
    library = Library.Lib(device)
    if not _ready:
        library.state_temperature.argtypes = [ctypes.POINTER(StateTemperatureArgs),
                                              ctypes.POINTER(_I64), _VOID_P]
        library.state_temperature.restype = ctypes.c_int
        _ready = True
    n_iterations = _I64(0)
    with Library.KernelStream(device) as stream:
        Library.Check(library.state_temperature(ctypes.byref(args),
                                                ctypes.byref(n_iterations), stream),
                      "state_temperature")
    return int(n_iterations.value)
