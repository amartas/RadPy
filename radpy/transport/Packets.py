from dataclasses import dataclass
import torch as tch
from .. import settings as stg

@dataclass(frozen=True)
class PacketFieldSpec:
    """
    Definition of a field with one row for each packet.

    Attributes
    ----------
    name : str
    dtype : tch.dtype
    shape : tuple
        Shape of one row.  () is one number for each packet.
    fill : float
        Value of the field for a new packet.
    description : str
    """
    name: str
    dtype: tch.dtype
    shape: tuple = ()
    fill: float = 0.0
    description: str = ""

# The fields that the packet kernels read and write.  The sequence and the
# data types are those of the TransportPackets structure of radpy_packets.h
STANDARD_FIELDS = (
    PacketFieldSpec("X", tch.float64, (3,), description="position in the lab frame [cm]"),
    PacketFieldSpec("D", tch.float64, (3,), description="unit direction in the lab frame"),
    PacketFieldSpec("nu", tch.float32, description="frequency in the lab frame [Hz]"),
    PacketFieldSpec("E", tch.float64, description="energy in the lab frame [erg]"),
    PacketFieldSpec("idx", tch.int32, fill=-1,
                    description="cell index, -1 after a border absorbed the packet, "
                                "-2 after the escape"),
    PacketFieldSpec("tau_remaining", tch.float32,
                    description="optical depth to the next interaction"),
    PacketFieldSpec("t_remaining", tch.float32,
                    description="time that remains in the time step [s]"),
    PacketFieldSpec("t_escape", tch.float32, fill=float("nan"),
                    description="observer time of the escape [s], NaN before the escape"),
    PacketFieldSpec("gamma", tch.bool, description="True for a gamma-ray packet"),
)

# Field of the line resonances.  The IMC operator adds it through the packet
# field maker when it uses line resonances.  The kernel reads and writes the
# field, and it is an optional field of the TransportPackets structure
RESONANCE_LINE = PacketFieldSpec(
    "resonance_line", tch.int32, fill=-1,
    description="index of the line of the resonance that the packet crossed last, or "
                "that emitted the packet, -1 for none")

# Mark of a packet that entered a region of the mesh that a different method
# moves, and that waits for the operator of that region.  An operator that
# uses two transport methods in one step adds the field.  The kernels read
# and write the field, and it is an optional field of the TransportPackets
# structure
DIFFUSION_PENDING = PacketFieldSpec(
    "diffusion_pending", tch.bool,
    description="True for a packet that entered the diffusion region and waits for "
                "the diffusion operator")

class Packets:
    """
    Table with one row for each packet.

    The fields are attributes, for example packets.X and packets.nu.  The
    packet field maker (Require) adds a field for a feature that needs more
    data for each packet, with the same rule as the field maker of the mesh.

    Parameters
    ----------
    n_packets : int
        Number of packets.
    device : torch device, optional
    specs : iterable of PacketFieldSpec, optional
        The fields.  The default is STANDARD_FIELDS.
    """

    def __init__(self, n_packets, device=None, specs=STANDARD_FIELDS):
        device = stg.ResolveDevice(device)
        object.__setattr__(self, "specs", {spec.name: spec for spec in specs})
        object.__setattr__(self, "fields", {})
        for spec in specs:
            self.fields[spec.name] = tch.full((int(n_packets),) + tuple(spec.shape), spec.fill,
                                              device=device, dtype=spec.dtype)

    @classmethod
    def _FromFields(cls, specs, fields):
        packets = object.__new__(cls)
        object.__setattr__(packets, "specs", dict(specs))
        object.__setattr__(packets, "fields", fields)
        return packets

    def __getattr__(self, name):
        fields = self.__dict__.get("fields")
        if fields is not None and name in fields:
            return fields[name]
        raise AttributeError(f"The packets have no field '{name}'.")

    def __setattr__(self, name, value):
        if name not in self.fields:
            raise AttributeError(f"The packets have no field '{name}'.  Add a field "
                                 f"with Require.")
        if isinstance(value, tch.Tensor):
            self.fields[name].copy_(value)
        else:
            self.fields[name].fill_(value)

    @property
    def n(self):
        return int(self.fields["X"].shape[0])

    @property
    def device(self):
        return self.fields["X"].device

    def Require(self, spec):
        """
        The packet field maker.  It adds the field if it does not exist.  A
        field that exists with a different data type or shape gives an error.
        """
        existing = self.specs.get(spec.name)
        if existing is None:
            self.specs[spec.name] = spec
            self.fields[spec.name] = tch.full((self.n,) + tuple(spec.shape), spec.fill,
                                              device=self.device, dtype=spec.dtype)
        elif existing.dtype != spec.dtype or tuple(existing.shape) != tuple(spec.shape):
            raise ValueError(
                f"The packet field '{spec.name}' exists with the data type "
                f"{existing.dtype} and the shape {tuple(existing.shape)}.  The request "
                f"has {spec.dtype} and {tuple(spec.shape)}.")
        return self.fields[spec.name]

    def Select(self, rows):
        """
        The packets of the selected rows.

        Parameters
        ----------
        rows : tch.Tensor
            A bool mask or an index tensor.
        """
        # One conversion of the mask to indices is faster than a mask
        # operation on each field
        index = rows.nonzero().squeeze(1) if rows.dtype == tch.bool else rows
        return Packets._FromFields(
            self.specs, {name: field.index_select(0, index)
                         for name, field in self.fields.items()})

    def Slice(self, start, stop, step=None):
        """A view of the rows start:stop:step."""
        return Packets._FromFields(
            self.specs, {name: field[start:stop:step] for name, field in self.fields.items()})

    def To(self, device, non_blocking=False):
        """The packets on a different device."""
        return Packets._FromFields(
            self.specs, {name: field.to(device, non_blocking=non_blocking)
                         for name, field in self.fields.items()})

    def Contiguous(self):
        return Packets._FromFields(
            self.specs, {name: field.contiguous() for name, field in self.fields.items()})

    def CopyFrom(self, other):
        """Copy the rows of `other` into the rows of this table."""
        for name, field in self.fields.items():
            field.copy_(other.fields[name])

    def Bytes(self):
        return sum(field.numel() * field.element_size() for field in self.fields.values())

    def EnergySum(self):
        """Sum of the packet energies in the lab frame [erg]."""
        return float(self.fields["E"].sum())

def CatPackets(parts, device=None):
    """
    One Packets table with the rows of all tables in `parts`.

    Parameters
    ----------
    parts : list of Packets
    device : torch device, optional
        Device of the result.  The default is the device of the first table.

    Returns
    -------
    Packets or None
        None when `parts` is empty.
    """
    if not parts:
        return None
    device = tch.device(device) if device is not None else parts[0].device
    parts = [part for part in parts if part.n > 0] or parts[:1]
    specs = parts[0].specs
    for part in parts[1:]:
        if set(part.specs) != set(specs):
            raise ValueError("The packet tables have different fields.")
    if len(parts) == 1:
        return parts[0] if parts[0].device == device else parts[0].To(device)
    return Packets._FromFields(
        specs, {name: tch.cat([part.fields[name].to(device) for part in parts])
                for name in specs})

class PacketPool:
    """
    One Packets table (a shard) for each transport device.

    A shard has its own CUDA stream when the pool has two or more shards, so
    the kernels of the shards run at the same time.  Only the kernels use
    these streams.  All torch operations on the packets use the default
    stream of their device, because CUDA gives no sequence to work on two
    streams: a torch operation on a shard stream and a second operation on
    the default stream can read memory before the data is there.

    Parameters
    ----------
    devices : list of torch devices
        The transport devices.
    storage_device : torch device, optional
        The device that holds the packets between two transport calls.  The
        default is each transport device.  Only a pool with one shard can
        use a different storage device (packet batches).
    """

    def __init__(self, devices, storage_device=None):
        devices = [tch.device(device) for device in devices]
        if not devices:
            raise ValueError("The packet pool needs one or more devices.")
        self.devices = devices
        self.multi = len(devices) > 1
        if self.multi and storage_device is not None:
            raise ValueError("A pool with two or more shards holds its packets on the "
                             "transport devices.")
        self.storage_devices = ([tch.device(storage_device)] if storage_device is not None
                                else list(devices))
        self.shards = [Packets(0, device=device) for device in self.storage_devices]
        self.streams = [tch.cuda.Stream(device=device)
                        if (self.multi and device.type == "cuda") else None
                        for device in devices]
        self.extra_specs = []

    @property
    def n_shards(self):
        return len(self.shards)

    @property
    def n(self):
        return sum(shard.n for shard in self.shards)

    def __len__(self):
        return self.n

    def Sync(self):
        """Wait for the work of all streams of the transport devices."""
        if not self.multi:
            return
        for device in set(self.devices):
            if device.type == "cuda":
                tch.cuda.synchronize(device)

    def Require(self, spec):
        """Add a packet field to all shards (see Packets.Require)."""
        for shard in self.shards:
            shard.Require(spec)
        if spec.name not in [extra.name for extra in self.extra_specs]:
            self.extra_specs.append(spec)

    def Append(self, packets):
        """
        Add packets to the pool.  With two or more shards, the packet i goes
        to the shard i mod n_shards.  Thus each shard gets the same
        distribution of cells, and no device holds all packets.
        """
        if packets is None or packets.n == 0:
            return
        for spec in self.extra_specs:
            packets.Require(spec)
        n_shards = self.n_shards
        for k in range(n_shards):
            part = packets if n_shards == 1 else packets.Slice(k, None, n_shards).Contiguous()
            self.shards[k] = CatPackets([self.shards[k], part.To(self.storage_devices[k])],
                                        device=self.storage_devices[k])
        self.Sync()

    def Gather(self, device=None):
        """One Packets table with the packets of all shards."""
        self.Sync()
        return CatPackets(list(self.shards), device=device or self.storage_devices[0])

    def RefreshTime(self, dt):
        """
        Give each packet in the mesh the time budget of a new time step.  No
        packet waits for an operator at the start of a step, so the function
        also sets the mark diffusion_pending to False.
        """
        for shard in self.shards:
            if shard.n == 0:
                continue
            in_mesh = (shard.idx >= 0) & tch.isnan(shard.t_escape)
            shard.t_remaining = tch.where(in_mesh, tch.full_like(shard.t_remaining, float(dt)),
                                          shard.t_remaining)
        self.ClearPending()

    def PendingCount(self):
        """Number of the packets with the mark diffusion_pending."""
        return sum(int(shard.fields[DIFFUSION_PENDING.name].sum()) for shard in self.shards
                   if shard.n > 0 and DIFFUSION_PENDING.name in shard.fields)

    def ClearPending(self):
        """Set the mark diffusion_pending of each packet to False."""
        for shard in self.shards:
            if shard.n > 0 and DIFFUSION_PENDING.name in shard.fields:
                shard.fields[DIFFUSION_PENDING.name].fill_(False)

    def Bytes(self):
        return sum(shard.Bytes() for shard in self.shards)

    def EnergySum(self):
        """Sum of the energies of all packets in the lab frame [erg]."""
        return sum(shard.EnergySum() for shard in self.shards if shard.n > 0)
