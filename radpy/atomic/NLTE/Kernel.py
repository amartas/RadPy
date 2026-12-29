import ctypes
from ...kokkos import Library

# ctypes interface to the Kokkos kernels of the NLTE rate equations.  The
# structures have the fields of radpy_nlte.h in the same sequence

_VOID_P, _I64, _I32, _F64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double

class NlteLineArgs(ctypes.Structure):
    _fields_ = [("lower_state", _VOID_P), ("upper_state", _VOID_P),
                ("entry_excitation", _VOID_P), ("entry_deexcitation", _VOID_P),
                ("n_lines", _I64),
                ("occupation", _VOID_P), ("n_cells", _I64), ("n_states", _I64),
                ("rate", _VOID_P), ("n_entries", _I64),
                ("source", _VOID_P)]

class NlteRadiativeLineArgs(ctypes.Structure):
    _fields_ = [("lines", NlteLineArgs),
                ("line_A", _VOID_P), ("line_B_ul", _VOID_P), ("line_weight_ratio", _VOID_P),
                ("line_tau_coefficient", _VOID_P), ("population", _VOID_P),
                ("J_line", _VOID_P), ("line_J_column", _VOID_P), ("cell_J_row", _VOID_P),
                ("n_J_columns", _I64), ("t_expansion", _F64)]

class NlteCollisionalLineArgs(ctypes.Structure):
    _fields_ = [("lines", NlteLineArgs),
                ("line_energy", _VOID_P), ("line_lower_weight", _VOID_P),
                ("line_upper_weight", _VOID_P), ("line_regemorter_coefficient", _VOID_P),
                ("line_kind", _VOID_P), ("collision_strength", _VOID_P),
                ("n_collision_T", _I64),
                ("cell_collision_node", _VOID_P), ("cell_collision_weight", _VOID_P),
                ("kT", _VOID_P), ("sqrt_T", _VOID_P), ("n_e", _VOID_P),
                ("gaunt_log_y", _VOID_P), ("gaunt_log_P_neutral", _VOID_P),
                ("gaunt_log_P_ion", _VOID_P), ("n_gaunt", _I64),
                ("gaunt_y_low", _F64), ("gaunt_y_high", _F64),
                ("sqrt3_over_2pi", _F64), ("euler_gamma", _F64),
                ("gaunt_P_high_neutral", _F64), ("gaunt_P_high_ion", _F64),
                ("collision_strength_floor", _F64), ("collision_rate_coefficient", _F64),
                ("axelrod_coefficient", _F64),
                ("subtract_all_pairs", _I32)]

class NlteAllPairsArgs(ctypes.Structure):
    _fields_ = [("occupation", _VOID_P), ("n_cells", _I64), ("n_states", _I64),
                ("rate", _VOID_P), ("n_entries", _I64),
                ("state_block_start", _VOID_P), ("state_stage_first_state", _VOID_P),
                ("state_stage_n_states", _VOID_P), ("state_weight", _VOID_P),
                ("state_energy", _VOID_P), ("kT", _VOID_P), ("rate_coefficient", _VOID_P)]

class NlteStageSolveArgs(ctypes.Structure):
    _fields_ = [("rate", _VOID_P), ("source", _VOID_P), ("n_element", _VOID_P),
                ("n_cells", _I64), ("n_entries", _I64), ("n_stages", _I64),
                ("n_elements", _I64), ("n_states", _I64),
                ("n_factor_entries", _I64), ("n_states_stage_max", _I64),
                ("stage_block_start", _VOID_P), ("stage_factor_start", _VOID_P),
                ("stage_n_states", _VOID_P), ("stage_first_state", _VOID_P),
                ("stage_element_first_stage", _VOID_P), ("stage_element_n_stages", _VOID_P),
                ("element_first_stage", _VOID_P), ("element_n_stages", _VOID_P),
                ("element_first_state", _VOID_P), ("element_n_states", _VOID_P),
                ("closed_tolerance", _F64), ("lost_fraction", _F64),
                ("inverse_loss", _VOID_P), ("factors", _VOID_P), ("pivots", _VOID_P),
                ("ionization_rate", _VOID_P), ("recombination_rate", _VOID_P),
                ("stage_is_reduced", _VOID_P), ("stage_population", _VOID_P),
                ("source_to_next_stage", _VOID_P), ("stage_population_particular", _VOID_P),
                ("population", _VOID_P), ("population_particular", _VOID_P),
                ("failed", _VOID_P)]

class NlteSpencerFanoArgs(ctypes.Structure):
    _fields_ = [("energy", _VOID_P), ("segment_width", _VOID_P), ("trapezoid_weight", _VOID_P),
                ("source_above", _VOID_P), ("loss_function", _VOID_P),
                ("n_cells", _I64), ("n_energy", _I64), ("n_ions", _I64), ("n_share", _I64),
                ("ionization_potential", _VOID_P), ("energy_available", _VOID_P),
                ("ionization_sigma", _VOID_P), ("secondary_cdf", _VOID_P),
                ("share_plus_one", _VOID_P), ("log10_share", _VOID_P), ("n_ion", _VOID_P),
                ("n_bins", _I64), ("bin_energy", _VOID_P), ("bin_sigma", _VOID_P),
                ("window_top_segment", _VOID_P), ("window_top_weight", _VOID_P),
                ("window_bottom_segment", _VOID_P), ("window_bottom_weight", _VOID_P),
                ("first_segment_weight", _VOID_P), ("first_segment_weight_above", _VOID_P),
                ("n_points_per_launch", _I64), ("ionization_kernel", _VOID_P),
                ("degradation_spectrum", _VOID_P), ("bin_cumulative", _VOID_P)]

_KERNELS = (("nlte_radiative_line_rates", NlteRadiativeLineArgs),
            ("nlte_collisional_line_rates", NlteCollisionalLineArgs),
            ("nlte_all_pairs_rates", NlteAllPairsArgs),
            ("nlte_stage_solve", NlteStageSolveArgs),
            ("nlte_spencer_fano", NlteSpencerFanoArgs))
_ready = False

def _Call(name, args, device):
    """Call the kernel `name` of the library on `device`."""
    global _ready
    library = Library.Lib(device)
    if not _ready:
        for kernel_name, structure in _KERNELS:
            kernel = getattr(library, kernel_name)
            kernel.argtypes = [ctypes.POINTER(structure), _VOID_P]
            kernel.restype = ctypes.c_int
        _ready = True
    with Library.KernelStream(device) as stream:
        Library.Check(getattr(library, name)(ctypes.byref(args), stream), name)

def RadiativeLineRates(args, device):
    """Add the radiative rates of the lines to the stage blocks."""
    _Call("nlte_radiative_line_rates", args, device)

def CollisionalLineRates(args, device):
    """Add the rates of the electron collisions of the lines to the stage blocks."""
    _Call("nlte_collisional_line_rates", args, device)

def AllPairsRates(args, device):
    """Add the electron collisions between all pairs of levels to the stage blocks."""
    _Call("nlte_all_pairs_rates", args, device)

def StageSolve(args, device):
    """Solve the rate equations of each (cell, element)."""
    _Call("nlte_stage_solve", args, device)

def SpencerFano(args, device):
    """Solve the degradation spectrum of the fast electrons in each cell."""
    _Call("nlte_spencer_fano", args, device)
