import contextlib
import ctypes
import torch as tch
from ...kokkos import Library
from ..PacketKernel import TransportPackets, TransportScratch, PacketStruct, Scratch

# ctypes interface to the DDMC kernel.  The structures have the fields of
# radpy_ddmc.h in the same sequence.  The structures of the packets and of
# the compaction memory are in PacketKernel.py

_VOID_P, _I64, _I32, _F64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_double

# How a packet left the diffusion pass (the values of the exit kind)
EXIT_NONE = 0
EXIT_FACE = 1
EXIT_DOPPLER = 2
EXIT_SCATTER = 3
EXIT_STRAY = 4
EXIT_ESCAPE = 5
EXIT_ABSORBED = 6
EXIT_NAMES = ("none", "face", "doppler", "scatter", "stray", "escape", "absorbed")
# Number of random number streams of one packet in one substep, and in the
# exit transforms
N_SUBSTEP_STREAMS = 7
N_EXIT_STREAMS = 7
# Number of the values in a row of the rate table after the leak rates:
# 1. Doppler shift
# 2. effective scattering
# 3. absorption
# 4. absorption that heats the gas
N_RATES_AFTER_LEAKS = 4

class DdmcTables(ctypes.Structure):
    _fields_ = ([(name, _VOID_P) for name in (
                    "J_nu_tally", "J_lump_tally", "E_absorbed_tally", "E_path_absorbed_tally",
                    "E_border_tally", "rates", "in_region", "in_lump", "neighbor",
                    "border_condition", "lump_leak_cumulative", "lump_doppler_cumulative",
                    "lump_scatter_cumulative", "emission_cumulative", "nu_edges",
                    "expansion_rate", "geometry_values_0", "geometry_values_1")]
                + [(name, _I64) for name in ("n_cells", "n_bins")]
                + [(name, _I32) for name in ("n_faces", "geometry", "homologous",
                                             "r_0_is_zero", "census_moves")]
                + [(name, _F64) for name in ("c_light", "t_expansion", "r_0", "t_eps")])

class DdmcExits(ctypes.Structure):
    _fields_ = [("exit_kind", _VOID_P), ("exit_face", _VOID_P)]

class DdmcPool(ctypes.Structure):
    _fields_ = [("tables", ctypes.POINTER(DdmcTables)),
                ("packets", ctypes.POINTER(TransportPackets)),
                ("exits", ctypes.POINTER(DdmcExits)),
                ("scratch", ctypes.POINTER(TransportScratch)), ("n_packets", _I64),
                ("random_seed", _I64), ("stream", _VOID_P)]

class DdmcPoolResult(ctypes.Structure):
    _fields_ = [("n_substeps", _I64), ("n_active", _I64), ("stopped_at_limit", _I32),
                ("drained", _I32)]

class Exits:
    """
    The work arrays of a diffusion pass, with one row for each packet.

    Attributes
    ----------
    exit_kind : tch.Tensor
        (N,) 8-bit integers, one of the EXIT_* values.
    exit_face : tch.Tensor
        (N,) 8-bit integers.  Face number of the cell that the packet left
        through, for EXIT_FACE and EXIT_ESCAPE.
    struct : DdmcExits
    """

    def __init__(self, n_packets, device):
        self.exit_kind = tch.zeros(max(int(n_packets), 1), dtype=tch.int8, device=device)
        self.exit_face = tch.zeros(max(int(n_packets), 1), dtype=tch.int8, device=device)
        self.struct = DdmcExits(self.exit_kind.data_ptr(), self.exit_face.data_ptr())

_ready = False

def Lib(device):
    """The library with the argument types of the DDMC functions."""
    global _ready
    library = Library.Lib(device)
    if not _ready:
        tables_p = ctypes.POINTER(DdmcTables)
        packets_p = ctypes.POINTER(TransportPackets)
        exits_p = ctypes.POINTER(DdmcExits)
        library.ddmc_entry.argtypes = [tables_p, packets_p, _I64, _VOID_P]
        library.ddmc_entry.restype = ctypes.c_int
        library.ddmc_substep.argtypes = [tables_p, packets_p, exits_p, _I64, _I64, _I64,
                                         _VOID_P, _VOID_P]
        library.ddmc_substep.restype = ctypes.c_int
        library.ddmc_exit.argtypes = [tables_p, packets_p, exits_p, _I64, _F64, _F64, _I64,
                                      _VOID_P, _VOID_P]
        library.ddmc_exit.restype = ctypes.c_int
        library.ddmc_compact.argtypes = [packets_p, exits_p, ctypes.POINTER(TransportScratch),
                                         _I64, _F64, _VOID_P]
        library.ddmc_compact.restype = _I64
        library.ddmc_propagate.argtypes = [_I64, ctypes.POINTER(DdmcPool),
                                           ctypes.POINTER(DdmcPoolResult), _F64, _F64, _I64,
                                           _I64, _I64]
        library.ddmc_propagate.restype = ctypes.c_int
        library.diffusion_densmore_coefficient.argtypes = [_I64, _VOID_P, _VOID_P, _VOID_P,
                                                           _VOID_P, _F64, _VOID_P]
        library.diffusion_densmore_coefficient.restype = ctypes.c_int
        _ready = True
    return library

def _RandomPointer(supplied_random, n_streams, n_packets):
    if supplied_random is None:
        return None
    if (supplied_random.dtype != tch.float64 or not supplied_random.is_contiguous()
            or supplied_random.numel() != n_streams * n_packets):
        raise ValueError(f"supplied_random must be a contiguous 64-bit tensor with "
                         f"{n_streams} * n_packets numbers.")
    return ctypes.c_void_p(supplied_random.data_ptr())

def Entry(tables, packets):
    """
    The entry transform of all rows of `packets`: the frequency and the
    energy go to the comoving frame.

    Parameters
    ----------
    tables : DdmcTables
    packets : Packets
    """
    if packets.n == 0:
        return
    device = packets.device
    library = Lib(device)
    struct = PacketStruct(packets)
    with Library.KernelStream(device) as stream:
        Library.Check(library.ddmc_entry(ctypes.byref(tables), ctypes.byref(struct),
                                         packets.n, stream), "ddmc_entry")

def Substep(tables, packets, exits, n_packets, random_seed, substep_index,
            supplied_random=None):
    """
    One substep of the first `n_packets` rows.

    Parameters
    ----------
    tables : DdmcTables
    packets : Packets
    exits : Exits
    random_seed, substep_index : int
        The Philox key of the substep is random_seed + substep_index.
    supplied_random : tch.Tensor, optional
        (N_SUBSTEP_STREAMS, n_packets) 64-bit random numbers that replace
        the Philox generator.
    """
    if n_packets <= 0:
        return
    device = packets.device
    library = Lib(device)
    pointer = _RandomPointer(supplied_random, N_SUBSTEP_STREAMS, n_packets)
    struct = PacketStruct(packets)
    with Library.KernelStream(device) as stream:
        Library.Check(library.ddmc_substep(
            ctypes.byref(tables), ctypes.byref(struct), ctypes.byref(exits.struct),
            int(n_packets), int(random_seed), int(substep_index), pointer, stream),
            "ddmc_substep")

def Exit(tables, packets, exits, dt, t_start, random_seed, supplied_random=None):
    """
    The transforms of all rows of `packets` at the end of a pass: each
    packet gets a position, a direction, and the lab frame values.

    Parameters
    ----------
    tables : DdmcTables
    packets : Packets
    exits : Exits
    dt : float
        Length of the time step [s].
    t_start : float
        Time at the start of the step [s].
    random_seed : int
    supplied_random : tch.Tensor, optional
        (N_EXIT_STREAMS, n_packets) 64-bit random numbers that replace the
        Philox generator.
    """
    if packets.n == 0:
        return
    device = packets.device
    library = Lib(device)
    pointer = _RandomPointer(supplied_random, N_EXIT_STREAMS, packets.n)
    struct = PacketStruct(packets)
    with Library.KernelStream(device) as stream:
        Library.Check(library.ddmc_exit(
            ctypes.byref(tables), ctypes.byref(struct), ctypes.byref(exits.struct),
            packets.n, float(dt), float(t_start), int(random_seed), pointer, stream),
            "ddmc_exit")

def Compact(packets, exits, n_active, t_eps):
    """
    Put the live packets of the first `n_active` rows at the start of the
    table, with the rows of the work arrays.  Returns the number of live
    packets.
    """
    device = packets.device
    library = Lib(device)
    tensors, scratch = Scratch(n_active, device)
    struct = PacketStruct(packets)
    with Library.KernelStream(device) as stream:
        return int(Library.Check(library.ddmc_compact(
            ctypes.byref(struct), ctypes.byref(exits.struct), ctypes.byref(scratch),
            int(n_active), float(t_eps), stream), "ddmc_compact"))

def Propagate(jobs, dt, t_start, max_substeps, compact_every, drain_stop_count):
    """
    One diffusion pass of the packets of each job: the entry transform, the
    substep loop, and the exit transforms.

    Parameters
    ----------
    jobs : list of tuple
        (tables, packets, exits, random_seed, stream) for each pool.
        `stream` is a torch CUDA stream of the device of the packets, or
        None for the current stream.
    dt : float
        Length of the time step [s].
    t_start : float
        Time at the start of the step [s].
    max_substeps, compact_every, drain_stop_count : int

    Returns
    -------
    list of tuple
        (n_substeps, n_active, stopped_at_limit, drained) for each job.
    """
    n_jobs = len(jobs)
    if n_jobs == 0:
        return []
    library = Lib(jobs[0][1].device)
    pools = (DdmcPool * n_jobs)()
    results = (DdmcPoolResult * n_jobs)()
    keep = []
    with contextlib.ExitStack() as stack:
        for k, (tables, packets, exits, random_seed, stream) in enumerate(jobs):
            struct = PacketStruct(packets)
            tensors, scratch = Scratch(packets.n, packets.device)
            keep.extend((struct, tensors, scratch))
            pools[k].tables = ctypes.pointer(tables)
            pools[k].packets = ctypes.pointer(struct)
            pools[k].exits = ctypes.pointer(exits.struct)
            pools[k].scratch = ctypes.pointer(scratch)
            pools[k].n_packets = packets.n
            pools[k].random_seed = int(random_seed)
            if stream is None:
                handle = stack.enter_context(Library.KernelStream(packets.device))
            else:
                handle = Library.StreamHandle(stream)
            pools[k].stream = handle.value
        Library.Check(library.ddmc_propagate(
            n_jobs, pools, results, float(dt), float(t_start), int(max_substeps),
            int(compact_every), int(drain_stop_count)), "ddmc_propagate")
    return [(int(results[k].n_substeps), int(results[k].n_active),
             bool(results[k].stopped_at_limit), bool(results[k].drained))
            for k in range(n_jobs)]

def DensmoreCoefficient(width, alpha_abs, alpha_scat, fleck_factor, extrapolation_distance):
    """
    The coefficient of the diffusion boundary condition from the function of
    the kernels (diffusion_boundary.hpp), for a test of the Python function
    of the same name.

    Parameters
    ----------
    width, alpha_abs, alpha_scat, fleck_factor : tch.Tensor
        (N,) values.
    extrapolation_distance : float

    Returns
    -------
    tch.Tensor
        (N,) 64-bit coefficients in host memory.
    """
    library = Lib(None)
    arguments = [tch.as_tensor(values, dtype=tch.float64, device="cpu").contiguous()
                 for values in (width, alpha_abs, alpha_scat, fleck_factor)]
    n_values = int(arguments[0].numel())
    coefficient = tch.empty(n_values, dtype=tch.float64)
    Library.Check(library.diffusion_densmore_coefficient(
        n_values, *(values.data_ptr() for values in arguments),
        float(extrapolation_distance), coefficient.data_ptr()),
        "diffusion_densmore_coefficient")
    return coefficient
