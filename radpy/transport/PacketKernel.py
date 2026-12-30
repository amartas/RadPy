import ctypes
import torch as tch
from .Packets import STANDARD_FIELDS, RESONANCE_LINE, DIFFUSION_PENDING

# ctypes structures and codes that the packet kernels share.  The structures
# have the fields of radpy_packets.h in the same sequence

_VOID_P, _I64 = ctypes.c_void_p, ctypes.c_int64

BORDER_CODES = {"open": 0, "absorb": 1, "reflect": 2}
# A face that is not a border of the mesh and has no border condition.  It is
# one of these faces:
# - a point
# - an axis
# - an azimuth face of a mesh with a full circle of azimuth cells
BORDER_NONE = 3
# Largest number of faces that can be a border of the mesh
N_FACES = 6
# Largest number of bytes in one row of a packet field (three 64-bit floats)
_ROW_BYTES = 24

# The standard fields, and then the fields that a packet table has only for
# some features.  The pointer of a field that a table does not have is NULL
OPTIONAL_FIELDS = (RESONANCE_LINE, DIFFUSION_PENDING)

class TransportPackets(ctypes.Structure):
    _fields_ = [(spec.name, _VOID_P) for spec in STANDARD_FIELDS + OPTIONAL_FIELDS]

class TransportScratch(ctypes.Structure):
    _fields_ = [("new_position", _VOID_P), ("is_live", _VOID_P), ("field_copy", _VOID_P),
                ("capacity", _I64)]

def PacketStruct(packets):
    """
    The TransportPackets structure with the pointers to the fields of a
    Packets table that the kernels use.  The table must stay alive for the
    time of the kernel call.
    """
    struct = TransportPackets()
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
    struct : TransportScratch
    """
    capacity = max(int(n_packets), 1)
    new_position = tch.empty(capacity, dtype=tch.int64, device=device)
    is_live = tch.empty(capacity, dtype=tch.int8, device=device)
    field_copy = tch.empty(capacity * _ROW_BYTES, dtype=tch.uint8, device=device)
    struct = TransportScratch(new_position.data_ptr(), is_live.data_ptr(),
                              field_copy.data_ptr(), capacity)
    return (new_position, is_live, field_copy), struct
