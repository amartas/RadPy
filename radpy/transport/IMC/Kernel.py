import contextlib
import ctypes
import torch as tch
from ...kokkos import Library
from .Packets import STANDARD_FIELDS, RESONANCE_LINE

# ctypes interface to the IMC kernel.  The structures have the fields of
# radpy_imc.h in the same sequence

_VOID_P, _I64, _I32, _F64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double

BORDER_CODES = {"open": 0, "absorb": 1, "reflect": 2}
# A face that is not a border of the mesh and has no border condition.  It is
# one of these faces:
# - a point
# - an axis
# - an azimuth face of a mesh with a full circle of azimuth cells
BORDER_NONE = 3
# Largest number of faces of a cell
N_FACES = 6
# Number of random number streams of one packet in one substep, without and
# with the downbranching
N_RANDOM_STREAMS = 9
N_RANDOM_STREAMS_DOWNBRANCHING = 11
# Kinds of a line selection
LINE_SCATTERING = 0
LINE_EMISSION = 1
# Largest number of bytes in one row of a packet field (three 64-bit floats)
_ROW_BYTES = 24

# The standard fields, and then the fields that a packet table has only for
# some features.  The pointer of a field that a table does not have is NULL
OPTIONAL_FIELDS = (RESONANCE_LINE,)

class ImcPackets(ctypes.Structure):
    _fields_ = [(spec.name, _VOID_P) for spec in STANDARD_FIELDS + OPTIONAL_FIELDS]

class ImcLineSelection(ctypes.Structure):
    _fields_ = ([(name, _VOID_P) for name in ("segment_start", "super_start", "block_start",
                                              "super_weight", "block_weight")]
                + [(name, _I64) for name in ("n_super", "n_blocks")])

class ImcTables(ctypes.Structure):
    _fields_ = ([(name, _VOID_P) for name in (
                    "J_nu_tally", "E_absorbed_tally", "E_gamma_tally", "E_border_tally",
                    "J_blue_tally",
                    "alpha_abs", "alpha_scat", "emission_cumulative", "emission_total",
                    "fleck_factor", "gamma_compton", "gamma_photoelectric", "nu_edges",
                    "geometry_values_0", "geometry_values_1", "geometry_values_2",
                    "kn_cos_table", "kn_log_x",
                    "resonance_row_start", "resonance_nu", "resonance_chi",
                    "resonance_epsilon", "resonance_line",
                    "line_nu", "line_nu_f32", "line_kappa", "line_lower_level",
                    "line_upper_level", "line_weight_ratio", "line_upper",
                    "branch_line", "branch_lower_level", "branch_upper_level",
                    "branch_weight_ratio", "branch_kappa",
                    "branch_A_nu", "level_density", "line_scatter_fraction")]
                + [("scatter_selection", ImcLineSelection),
                   ("emission_selection", ImcLineSelection)]
                + [(name, _I64) for name in ("n_cells", "n_bins", "n_kn_x", "n_kn_u",
                                             "geometry_size_0", "geometry_size_1",
                                             "geometry_size_2", "n_levels", "n_upper")]
                + [("border_condition", _I32 * N_FACES)]
                + [(name, _I32) for name in ("geometry", "homologous", "r_0_is_zero",
                                             "has_gamma", "line_resonance",
                                             "line_downbranching")]
                + [(name, _F64) for name in ("c_light", "t_expansion", "r_0", "nu_to_MeV",
                                             "m_e_MeV", "t_eps")])

class ImcLineArgs(ctypes.Structure):
    _fields_ = ([(name, _VOID_P) for name in (
                    "line_nu", "line_nu_f32", "line_kappa", "line_lower_level",
                    "line_upper_level", "line_weight_ratio", "line_upper",
                    "bin_line_start", "branch_lower_level", "branch_upper_level",
                    "branch_weight_ratio", "branch_kappa",
                    "branch_A_nu", "level_density", "line_scatter_fraction",
                    "line_epsilon", "nu_edges", "alpha_abs", "alpha_scat", "alpha_abs_line",
                    "alpha_scat_line")]
                + [(name, _I64) for name in ("n_cells", "n_bins", "n_lines", "n_levels",
                                             "n_upper")]
                + [(name, _F64) for name in ("c_light", "t_expansion", "resonance_tau_min")]
                + [(name, _VOID_P) for name in ("alpha_abs_transport", "alpha_scat_transport",
                                                "resonance_count")])

class ImcLineResonances(ctypes.Structure):
    _fields_ = [(name, _VOID_P) for name in ("bin_resonance_start", "nu", "chi", "epsilon",
                                             "line")]

class ImcScratch(ctypes.Structure):
    _fields_ = [("new_position", _VOID_P), ("is_live", _VOID_P), ("field_copy", _VOID_P),
                ("capacity", _I64)]

class ImcPool(ctypes.Structure):
    _fields_ = [("tables", ctypes.POINTER(ImcTables)), ("packets", ctypes.POINTER(ImcPackets)),
                ("scratch", ctypes.POINTER(ImcScratch)), ("n_packets", _I64),
                ("random_seed", _I64), ("stream", _VOID_P)]

class ImcPoolResult(ctypes.Structure):
    _fields_ = [("n_substeps", _I64), ("n_active", _I64), ("has_gamma", _I32)]

_ready = False

def Lib(device):
    """The library with the argument types of the IMC functions."""
    global _ready
    library = Library.Lib(device)
    if not _ready:
        library.imc_substep.argtypes = [ctypes.POINTER(ImcTables), ctypes.POINTER(ImcPackets),
                                        _I64, _I64, _I64, _VOID_P, _VOID_P]
        library.imc_substep.restype = ctypes.c_int
        library.imc_compact.argtypes = [ctypes.POINTER(ImcPackets), ctypes.POINTER(ImcScratch),
                                        _I64, _F64, _VOID_P]
        library.imc_compact.restype = _I64
        library.imc_propagate.argtypes = [_I64, ctypes.POINTER(ImcPool),
                                          ctypes.POINTER(ImcPoolResult), _F64, _F64, _I64, _I64]
        library.imc_propagate.restype = ctypes.c_int
        library.imc_line_transport_opacity.argtypes = [ctypes.POINTER(ImcLineArgs), _VOID_P]
        library.imc_line_transport_opacity.restype = ctypes.c_int
        library.imc_line_resonances.argtypes = [ctypes.POINTER(ImcLineArgs),
                                                ctypes.POINTER(ImcLineResonances), _VOID_P]
        library.imc_line_resonances.restype = ctypes.c_int
        library.imc_line_selection_weights.argtypes = [ctypes.POINTER(ImcLineArgs),
                                                       ctypes.POINTER(ImcLineSelection),
                                                       _I32, _VOID_P]
        library.imc_line_selection_weights.restype = ctypes.c_int
        _ready = True
    return library

def PacketStruct(packets):
    """
    The ImcPackets structure with the pointers to the fields of a Packets
    table that the kernel uses.  The table must stay alive for the time of
    the kernel call.
    """
    struct = ImcPackets()
    for spec in STANDARD_FIELDS + OPTIONAL_FIELDS:
        field = packets.fields.get(spec.name)
        if field is None:
            if spec in STANDARD_FIELDS:
                raise KeyError(f"The packets have no field '{spec.name}'.")
            continue
        if field.dtype != spec.dtype:
            raise TypeError(f"The packet field {spec.name} has the data type {field.dtype}, "
                            f"but the kernel needs {spec.dtype}.")
        if not field.is_contiguous():
            raise ValueError(f"The packet field {spec.name} must be contiguous.")
        setattr(struct, spec.name, field.data_ptr() if field.numel() > 0 else None)
    return struct

def Scratch(n_packets, device):
    """
    Work memory of the compaction from the torch allocator.  The library
    allocates no device memory, because memory that torch holds in its cache
    is not available to a second allocator.

    Returns
    -------
    tensors : tuple
        The tensors, which must stay alive for the time of the kernel call.
    struct : ImcScratch
    """
    capacity = max(int(n_packets), 1)
    new_position = tch.empty(capacity, dtype=tch.int64, device=device)
    is_live = tch.empty(capacity, dtype=tch.int8, device=device)
    field_copy = tch.empty(capacity * _ROW_BYTES, dtype=tch.uint8, device=device)
    struct = ImcScratch(new_position.data_ptr(), is_live.data_ptr(), field_copy.data_ptr(),
                        capacity)
    return (new_position, is_live, field_copy), struct

def Substep(tables, packets, n_packets, random_seed, substep_index, supplied_random=None):
    """
    One substep of the first `n_packets` rows.

    Parameters
    ----------
    tables : ImcTables
    packets : Packets
    random_seed, substep_index : int
        The Philox key of the substep is random_seed + substep_index.
    supplied_random : tch.Tensor, optional
        (n_streams, n_packets) 64-bit random numbers that replace the Philox
        generator.  n_streams is N_RANDOM_STREAMS, or
        N_RANDOM_STREAMS_DOWNBRANCHING for tables with the downbranching.
    """
    if n_packets <= 0:
        return
    device = packets.device
    library = Lib(device)
    pointer = None
    if supplied_random is not None:
        n_streams = (N_RANDOM_STREAMS_DOWNBRANCHING if tables.line_downbranching
                     else N_RANDOM_STREAMS)
        if (supplied_random.dtype != tch.float64 or not supplied_random.is_contiguous()
                or supplied_random.numel() != n_streams * n_packets):
            raise ValueError(f"supplied_random must be a contiguous 64-bit tensor with "
                             f"{n_streams} * n_packets numbers.")
        pointer = ctypes.c_void_p(supplied_random.data_ptr())
    struct = PacketStruct(packets)
    with Library.KernelStream(device) as stream:
        Library.Check(library.imc_substep(ctypes.byref(tables), ctypes.byref(struct),
                                          int(n_packets), int(random_seed), int(substep_index),
                                          pointer, stream), "imc_substep")

def Compact(packets, n_active, t_eps):
    """
    Put the live packets of the first `n_active` rows at the start of the
    table.  Returns the number of live packets.
    """
    device = packets.device
    library = Lib(device)
    tensors, scratch = Scratch(n_active, device)
    struct = PacketStruct(packets)
    with Library.KernelStream(device) as stream:
        return int(Library.Check(library.imc_compact(ctypes.byref(struct), ctypes.byref(scratch),
                                                     int(n_active), float(t_eps), stream),
                                 "imc_compact"))

def Propagate(jobs, dt, t_start, max_substeps, compact_every):
    """
    Move the packets of each job through the time step.

    Parameters
    ----------
    jobs : list of tuple
        (tables, packets, random_seed, stream) for each pool.  `stream` is a
        torch CUDA stream of the device of the packets, or None for the
        current stream.
    dt : float
        Length of the time step [s].
    t_start : float
        Time at the start of the step [s].

    Returns
    -------
    list of tuple
        (n_substeps, n_active) for each job.
    """
    n_jobs = len(jobs)
    if n_jobs == 0:
        return []
    library = Lib(jobs[0][1].device)
    pools = (ImcPool * n_jobs)()
    results = (ImcPoolResult * n_jobs)()
    keep = []
    with contextlib.ExitStack() as stack:
        for k, (tables, packets, random_seed, stream) in enumerate(jobs):
            struct = PacketStruct(packets)
            tensors, scratch = Scratch(packets.n, packets.device)
            keep.extend((struct, tensors, scratch))
            pools[k].tables = ctypes.pointer(tables)
            pools[k].packets = ctypes.pointer(struct)
            pools[k].scratch = ctypes.pointer(scratch)
            pools[k].n_packets = packets.n
            pools[k].random_seed = int(random_seed)
            if stream is None:
                handle = stack.enter_context(Library.KernelStream(packets.device))
            else:
                handle = Library.StreamHandle(stream)
            pools[k].stream = handle.value
        Library.Check(library.imc_propagate(n_jobs, pools, results, float(dt), float(t_start),
                                            int(max_substeps), int(compact_every)),
                      "imc_propagate")
    return [(int(results[k].n_substeps), int(results[k].n_active)) for k in range(n_jobs)]

def LineTransportOpacity(args, device):
    """
    Fill the opacity for the transport and the number of resonances of each
    (cell, bin) pair (the outputs of the ImcLineArgs structure `args`).
    """
    library = Lib(device)
    with Library.KernelStream(device) as stream:
        Library.Check(library.imc_line_transport_opacity(ctypes.byref(args), stream),
                      "imc_line_transport_opacity")

def LineResonances(args, resonances, device):
    """Fill the resonance table `resonances` (an ImcLineResonances structure)."""
    library = Lib(device)
    with Library.KernelStream(device) as stream:
        Library.Check(library.imc_line_resonances(ctypes.byref(args), ctypes.byref(resonances),
                                                  stream), "imc_line_resonances")

def LineSelectionWeights(args, selection, kind, device):
    """
    Fill the weight sums of the line selection `selection` (an
    ImcLineSelection structure) of the kind LINE_SCATTERING or LINE_EMISSION.
    """
    library = Lib(device)
    with Library.KernelStream(device) as stream:
        Library.Check(library.imc_line_selection_weights(
            ctypes.byref(args), ctypes.byref(selection), int(kind), stream),
            "imc_line_selection_weights")
