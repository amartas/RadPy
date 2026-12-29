import ctypes
from ..kokkos import Library

# ctypes interface to the Kokkos kernels of the partition functions and of
# the electron density root.  The structures have the fields of
# radpy_atomic.h in the same sequence

_VOID_P, _I64, _I32, _F64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double

class AtomicPartitionArgs(ctypes.Structure):
    _fields_ = [("level_energy", _VOID_P), ("level_weight", _VOID_P),
                ("level_ion_potential", _VOID_P), ("level_core_charge", _VOID_P),
                ("ion_level_start", _VOID_P), ("level_ion", _VOID_P),
                ("T_gas", _VOID_P), ("number_density", _VOID_P), ("n_e", _VOID_P),
                ("holtsmark_beta", _VOID_P), ("holtsmark_Q", _VOID_P),
                ("n_holtsmark", _I64),
                ("n_cells", _I64), ("n_ions", _I64), ("n_levels", _I64),
                ("ev2erg", _F64), ("kB", _F64), ("e_charge", _F64), ("Ry", _F64),
                ("a_bohr", _F64), ("holtsmark_field_coefficient", _F64),
                ("want_levels", _I32),
                ("partition_function", _VOID_P), ("level_population", _VOID_P)]

class AtomicElectronDensityArgs(ctypes.Structure):
    _fields_ = [("T_gas", _VOID_P), ("n_element", _VOID_P),
                ("partition_function", _VOID_P), ("ion_of_stage", _VOID_P),
                ("stage_potential", _VOID_P), ("stage_allowed", _VOID_P),
                ("log_n_e_low", _VOID_P), ("log_n_e_high", _VOID_P),
                ("n_cells", _I64), ("n_elements", _I64), ("n_stages", _I64),
                ("n_ions", _I64),
                ("h_planck", _F64), ("m_e", _F64), ("kB", _F64),
                ("max_iter", _I64),
                ("x_tolerance", _F64), ("residual_tolerance", _F64),
                ("boundary_tolerance", _F64),
                ("log_n_e", _VOID_P), ("flags", _VOID_P), ("diagnostics", _VOID_P)]

_ready = False

def Lib(device):
    """The library with the argument types of the atomic kernels."""
    global _ready
    library = Library.Lib(device)
    if not _ready:
        library.atomic_partition.argtypes = [ctypes.POINTER(AtomicPartitionArgs), _VOID_P]
        library.atomic_partition.restype = ctypes.c_int
        library.atomic_electron_density.argtypes = [
            ctypes.POINTER(AtomicElectronDensityArgs), ctypes.POINTER(_I64), _VOID_P]
        library.atomic_electron_density.restype = ctypes.c_int
        _ready = True
    return library

def Partition(args, device):
    """Call the partition function kernel on `device`."""
    library = Lib(device)
    with Library.KernelStream(device) as stream:
        Library.Check(library.atomic_partition(ctypes.byref(args), stream),
                      "atomic_partition")

def ElectronDensity(args, device):
    """
    Call the electron density kernel on `device`.  Returns the largest
    number of iterations of a cell.
    """
    library = Lib(device)
    n_iterations = _I64(0)
    with Library.KernelStream(device) as stream:
        Library.Check(library.atomic_electron_density(
            ctypes.byref(args), ctypes.byref(n_iterations), stream),
            "atomic_electron_density")
    return int(n_iterations.value)
