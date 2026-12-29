import ctypes
from ...kokkos import Library

# ctypes interface to the Kokkos kernel of the Sobolev opacity.  The
# structure has the fields of radpy_opacity.h in the same sequence

_VOID_P, _I64, _I32, _F64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double

class OpacitySobolevArgs(ctypes.Structure):
    _fields_ = [("line_nu", _VOID_P), ("line_cross_section", _VOID_P),
                ("line_element", _VOID_P), ("line_stage", _VOID_P),
                ("line_lower_level", _VOID_P), ("line_lower_weight", _VOID_P),
                ("bin_line_start", _VOID_P), ("n_lines", _I64),
                ("line_upper", _VOID_P), ("upper_line_start", _VOID_P),
                ("upper_lines", _VOID_P), ("n_upper", _I64),
                ("line_A", _VOID_P), ("upper_weight", _VOID_P), ("upper_level", _VOID_P),
                ("line_collision_row", _VOID_P), ("collision_strength", _VOID_P),
                ("collision_log10_T", _VOID_P), ("n_collision_T", _I64),
                ("gaunt_log_y", _VOID_P), ("gaunt_log_P_neutral", _VOID_P),
                ("gaunt_log_P_ion", _VOID_P), ("n_gaunt", _I64),
                ("gaunt_y_low", _F64), ("gaunt_y_high", _F64),
                ("bethe_coefficient", _F64), ("collision_strength_floor", _F64),
                ("sqrt3_over_2pi", _F64), ("euler_gamma", _F64),
                ("gaunt_P_high_neutral", _F64), ("gaunt_P_high_ion", _F64),
                ("collision_rate_coefficient", _F64),
                ("oscillator_per_cross_section", _F64), ("Ry", _F64),
                ("n_element", _VOID_P), ("ion_fraction", _VOID_P),
                ("level_population", _VOID_P), ("T_gas", _VOID_P), ("n_e", _VOID_P),
                ("dnu", _VOID_P),
                ("n_cells", _I64), ("n_elements", _I64), ("n_stages", _I64),
                ("n_levels", _I64), ("n_bins", _I64),
                ("h_planck", _F64), ("kB", _F64), ("c_light", _F64),
                ("t_expansion", _F64),
                ("epsilon_mode", _I32), ("epsilon_constant", _F64),
                ("deexcitation_probability", _VOID_P),
                ("alpha_abs", _VOID_P), ("alpha_scat", _VOID_P)]

_ready = False

def Sobolev(args, device):
    """Call the Sobolev opacity kernel on `device`."""
    global _ready
    library = Library.Lib(device)
    if not _ready:
        library.opacity_sobolev.argtypes = [ctypes.POINTER(OpacitySobolevArgs), _VOID_P]
        library.opacity_sobolev.restype = ctypes.c_int
        _ready = True
    with Library.KernelStream(device) as stream:
        Library.Check(library.opacity_sobolev(ctypes.byref(args), stream),
                      "opacity_sobolev")
