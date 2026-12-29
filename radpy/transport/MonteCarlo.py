import torch as tch
from ..Operator import Operator
from ..Sim import StoreSpec
from ..mesh import StandardFields as fld
from . import PacketKernel
from .Emit import EmissionTable, EmitSource
from .Estimators import WriteEstimators
from .Mirrors import DeviceMirrors
from .Observer import Observer
from .Packets import PacketPool
from .tracking import TrackerFor

# The frame of a transport step with packets.  These parts of a step do not
# depend on the method that moves the packets:
# - the stores of the Sim container
# - the time budget of the packets
# - the cell of each packet on the mesh as it is now
# - the packets of the sources
# - the tallies and the estimators
# - the escaped packets and the border energy
#
# An operator that moves packets (IMC, DDMC) is a MonteCarloTransport.  An
# operator that uses two methods in one step calls BeginStep and EndStep of
# one of its operators, and the two methods add to the same tallies.
#
# Contract between the packet transport operators: between two transport
# calls, each packet in sim.packets is a row in the lab frame with a
# position, a direction, and a cell.  A different operator can thus move the
# packets in the next step

class PacketRate:
    """
    Number of packets of a source as a rate: packets for each second of the
    time step.  Each step gets one packet or more.
    """

    def __init__(self, packets_per_second):
        self.packets_per_second = float(packets_per_second)

    def Count(self, dt):
        return max(1, int(round(self.packets_per_second * float(dt))))

class BorderEnergy:
    """
    Energy that the "absorb" borders of the mesh removed.

    Attributes
    ----------
    total : dict
        Energy for each border name since the start of the run [erg].
    last_step : dict
        Energy for each border name in the last transport step [erg].
    """

    def __init__(self, border_names):
        self.total = {name: 0.0 for name in border_names}
        self.last_step = {name: 0.0 for name in border_names}

class StepTallies:
    """
    The tallies of one transport step on one transport device.

    Attributes
    ----------
    J_nu : tch.Tensor
        (n_cells, n_bins) sum of E * path * Doppler^2 of the packet paths in
        each cell and comoving bin [erg cm].
    E_absorbed : tch.Tensor
        (n_cells,) energy that the gas absorbed [erg].
    E_gamma : tch.Tensor
        (n_cells,) energy that gamma-ray packets deposited [erg].
    E_border : tch.Tensor
        (N_FACES,) energy that each border face absorbed [erg].
    J_blue : tch.Tensor or None
        The tally of the radiation that arrives at each line resonance.  An
        operator that moves packets through each line makes this tally,
        because its length is the number of the resonances of the step.
    """

    def __init__(self, mesh, device):
        def Zeros(*shape):
            return tch.zeros(shape, device=device, dtype=tch.float64)

        self.J_nu = Zeros(mesh.n_cells, mesh.spectrum.n_bins)
        self.E_absorbed = Zeros(mesh.n_cells)
        self.E_gamma = Zeros(mesh.n_cells)
        self.E_border = Zeros(PacketKernel.N_FACES)
        self.J_blue = None

class TransportStep:
    """
    The data of one transport step, which BeginStep makes and EndStep reads.

    Attributes
    ----------
    dt : float
        Length of the time step [s].
    tracker : module
        The tracking module of the mesh class.
    packets : PacketPool
        sim.packets.
    observer : Observer
        sim.observer.
    border_energy : BorderEnergy
        sim.border_energy.
    emission_table : EmissionTable
        Frequency distribution of the thermal emission of each cell.
    has_gamma : bool
        A gamma-ray packet can exist in this step.
    tallies : list of StepTallies
        The tallies of each transport device, in the sequence of
        packets.devices.
    E_border_relocation : list of float
        Energy that each border face absorbed from the packets that the
        motion of the mesh put behind that border [erg].
    line_tables : object or None
        The line tables of the step on the home device of the mesh, from an
        operator that moves packets through each line.
    """

    def __init__(self, dt, tracker, packets, observer, border_energy):
        self.dt = float(dt)
        self.tracker = tracker
        self.packets = packets
        self.observer = observer
        self.border_energy = border_energy
        self.emission_table = None
        self.has_gamma = False
        self.tallies = []
        self.E_border_relocation = [0.0] * PacketKernel.N_FACES
        self.line_tables = None

class MonteCarloTransport(Operator):
    """
    Base class of the transport operators that move packets.

    The class holds the frame of a transport step.  BeginStep does the work
    before the packets move, and EndStep does the work after it.  A subclass
    supplies the method that moves the packets between the two calls.

    Parameters
    ----------
    n_packets : dict, optional
        Number of packets for each source name.  A value is an int (packets
        for each time step) or a PacketRate (packets for each second).
    devices : list of torch devices, optional
        The transport devices.  The first device must be the home device of
        the mesh.  The default is the home device only.
    batch_size : int
        If more than zero, the packets stay in host memory and go to the
        device in batches of this size.
    relativity : bool
        If False, all frame transforms use zero velocity.  The mesh can
        still move.

    Notes
    -----
    Reads:

    - opacity.alpha_abs
    - opacity.alpha_scat
    - opacity.emissivity
    - the source fields

    Writes:

    - radiation.J_nu
    - radiation.E_absorbed
    - radiation.E_gamma_deposited
    - radiation.gamma_deposition_rate
    - radiation.T_rad

    Stores of the Sim container:

    - sim.packets (PacketPool)
    - sim.observer (Observer, with one time bin for all times if the user
      attached none)
    - sim.border_energy (BorderEnergy)
    """
    reads = (fld.ALPHA_ABS, fld.ALPHA_SCAT, fld.EMISSIVITY)
    writes = (fld.J_NU, fld.E_ABSORBED, fld.E_GAMMA_DEPOSITED, fld.GAMMA_DEPOSITION_RATE,
              fld.T_RAD)

    def __init__(self, n_packets=None, devices=None, batch_size=0, relativity=True):
        self.n_packets = dict(n_packets or {})
        self.devices = None if devices is None else [tch.device(device) for device in devices]
        self.batch_size = int(batch_size)
        self.relativity = bool(relativity)
        self.mirrors = DeviceMirrors()

    def Prepare(self, mesh):
        if mesh.spectrum is None:
            raise ValueError("The packet transport needs a frequency grid "
                             "(mesh.AttachSpectrum).")
        if mesh.flow.kind not in ("static", "homologous"):
            raise ValueError(f"The packet transport has no code for a {mesh.flow.kind} "
                             f"flow.")
        for name in (fld.ALPHA_ABS, fld.ALPHA_SCAT, fld.EMISSIVITY):
            if not mesh.Has(name):
                raise ValueError(f"The packet transport needs the field {name.path}.  "
                                 f"Compute the opacity before the first transport step.")
        super().Prepare(mesh)

    def TransportDevices(self, mesh):
        devices = self.devices or [mesh.device]
        if devices[0] != mesh.device:
            raise ValueError(f"The first transport device must be the home device of "
                             f"the mesh ({mesh.device}), but it is {devices[0]}.")
        return devices

    def _MakePool(self, sim):
        devices = self.TransportDevices(sim.mesh)
        if self.batch_size > 0 and len(devices) == 1:
            return PacketPool(devices, storage_device="cpu")
        return PacketPool(devices)

    def UsesVelocity(self, mesh):
        """True when the frame transforms use the flow velocity."""
        return self.relativity and mesh.flow.kind == "homologous"

    def PacketCount(self, source_name, dt):
        """Number of packets of a source for a time step of the length dt."""
        if source_name not in self.n_packets:
            raise KeyError(f"n_packets of the {type(self).__name__} operator has no entry "
                           f"for the source '{source_name}'.")
        value = self.n_packets[source_name]
        return value.Count(dt) if isinstance(value, PacketRate) else int(value)

    def BorderConditions(self, mesh, tracker):
        """Kernel code of the border condition of each face number."""
        codes = [PacketKernel.BORDER_NONE] * PacketKernel.N_FACES
        for face, border_name in enumerate(tracker.FACE_BORDERS):
            if border_name in mesh.borders:
                codes[face] = PacketKernel.BORDER_CODES[mesh.borders[border_name]]
        return codes

    def PacketFields(self):
        """
        The packet fields that the operator needs in addition to the
        standard fields (PacketFieldSpec objects).
        """
        return ()

    def _Relocate(self, mesh, tracker, shard, E_border, relocation_gate=None):
        """
        Find the cell of each packet of a shard on the mesh as it is now.

        A packet that is behind a border of the mesh gets the condition of
        that border:

        - "open": the packet escapes.
        - "absorb": the border removes the packet.
        - "reflect": the packet stays in the nearest cell with a direction
          into the mesh.
        """
        if shard.n == 0:
            return
        mesh_here = self.mirrors.Mesh(mesh, shard.device)
        in_mesh = (shard.idx >= 0) & tch.isnan(shard.t_escape)
        cell, face = tracker.Locate(mesh_here, shard.X)
        if relocation_gate is not None:
            cell = relocation_gate(mesh_here, shard, in_mesh, cell)
        outside = in_mesh & (cell < 0)
        if bool(outside.any()):
            codes = self.BorderConditions(mesh, tracker)
            nearest_cell = tracker.NearestCell(mesh_here, shard.X)
            for face_number in range(len(tracker.FACE_BORDERS)):
                rows = (outside & (face == face_number)).nonzero().squeeze(1)
                if rows.numel() == 0:
                    continue
                code = codes[face_number]
                if code == PacketKernel.BORDER_CODES["open"]:
                    cell[rows] = -2
                    shard.t_escape[rows] = float(mesh.t)
                    shard.t_remaining[rows] = 0.0
                elif code == PacketKernel.BORDER_CODES["absorb"]:
                    cell[rows] = -1
                    E_border[face_number] += float(shard.E[rows].sum())
                else:
                    cell[rows] = nearest_cell[rows]
                    if code == PacketKernel.BORDER_CODES["reflect"]:
                        D = shard.D[rows]
                        normal = tracker.OutwardNormal(mesh_here, shard.X[rows], face[rows])
                        D_dot_normal = (D * normal).sum(dim=1)
                        leaves = D_dot_normal > 0.0
                        shard.D[rows] = tch.where(leaves[:, None],
                                                  D - 2.0 * D_dot_normal[:, None] * normal, D)
        shard.idx = tch.where(in_mesh, cell.to(shard.idx.dtype), shard.idx)

    def _EmitSources(self, sim, tracker, packets, dt, emission_table):
        mesh = sim.mesh
        n_emitted = 0
        for source in mesh.sources.values():
            new_packets = EmitSource(mesh, tracker, source,
                                     self.PacketCount(source.name, dt), dt, emission_table,
                                     self.UsesVelocity(mesh))
            getattr(mesh.source, fld.SourceEnergy(source.name).name).zero_()
            if new_packets is not None:
                n_emitted += new_packets.n
                packets.Append(new_packets)
        sim.Count("n_emitted", n_emitted)

    def _HasGamma(self, mesh, packets):
        if any(source.particle == "gamma" for source in mesh.sources.values()):
            return True
        return any(bool(shard.gamma.any()) for shard in packets.shards if shard.n > 0)

    def _Collect(self, sim, packets, observer):
        """
        Move the escaped packets to the observer and remove the packets that
        a border absorbed.
        """
        n_escaped = 0
        for k, shard in enumerate(packets.shards):
            if shard.n == 0:
                continue
            escaped = (shard.idx == -2) | (~tch.isnan(shard.t_escape))
            in_mesh = (shard.idx >= 0) & (~escaped)
            if bool(in_mesh.all()):
                continue
            escaped_packets = shard.Select(escaped)
            packets.shards[k] = shard.Select(in_mesh)
            n_escaped += escaped_packets.n
            observer.Add(escaped_packets)
        sim.Count("n_escaped", n_escaped)

    def BeginStep(self, sim, dt, relocation_gate=None, packet_fields=()):
        """
        The work of a transport step before the packets move:

        1. Make the stores sim.packets, sim.observer, and sim.border_energy.
        2. Give each packet in sim.packets the time budget dt.
        3. Find the cell of each packet again, because the mesh can move
           between two calls.
        4. Make the packets of each source on the mesh, and set the source
           energy to zero.
        5. Make zero tallies on each transport device.

        Parameters
        ----------
        sim : Sim
        dt : float
            Length of the time step [s].
        relocation_gate : callable, optional
            relocation_gate(mesh, shard, in_mesh, cell) for the packets that
            the motion of the mesh put into a new cell.  `mesh` is the mesh
            or its mirror on the device of the shard, `in_mesh` is the mask
            of the packets in the mesh, and `cell` is the cell of each
            position on the mesh as it is now.  The function can change the
            fields of the shard, and it returns the cell of each packet.
        packet_fields : iterable of PacketFieldSpec
            Packet fields that the caller needs in addition to the fields of
            the operator.

        Returns
        -------
        TransportStep
        """
        mesh = sim.mesh
        dt = float(dt)
        self.Prepare(mesh)
        tracker = TrackerFor(mesh)
        packets = sim.Require(StoreSpec("packets", self._MakePool))
        observer = sim.Require(StoreSpec("observer", lambda sim: Observer(mesh.spectrum)))
        border_energy = sim.Require(StoreSpec(
            "border_energy", lambda sim: BorderEnergy(mesh.borders)))
        step = TransportStep(dt, tracker, packets, observer, border_energy)
        for spec in tuple(self.PacketFields()) + tuple(packet_fields):
            packets.Require(spec)
        packets.RefreshTime(dt)
        for shard in packets.shards:
            self._Relocate(mesh, tracker, shard, step.E_border_relocation, relocation_gate)
        step.emission_table = EmissionTable(mesh)
        self._EmitSources(sim, tracker, packets, dt, step.emission_table)
        step.has_gamma = self._HasGamma(mesh, packets)
        step.tallies = [StepTallies(mesh, device) for device in packets.devices]
        return step

    def EndStep(self, sim, step):
        """
        The work of a transport step after the packets moved:

        1. Move the escaped packets to sim.observer, and remove the packets
           that a border absorbed.
        2. Add the tallies of all transport devices and write the fields of
           the radiation group.
        3. Add the energy that the "absorb" borders removed to
           sim.border_energy.
        """
        mesh = sim.mesh
        self._Collect(sim, step.packets, step.observer)
        home = mesh.device
        WriteEstimators(
            mesh,
            sum(tallies.J_nu.to(home) for tallies in step.tallies),
            sum(tallies.E_absorbed.to(home) for tallies in step.tallies),
            sum(tallies.E_gamma.to(home) for tallies in step.tallies), step.dt)
        E_border_kernel = sum(tallies.E_border.to(home) for tallies in step.tallies).tolist()
        for face, border_name in enumerate(step.tracker.FACE_BORDERS):
            if border_name in step.border_energy.total:
                energy = step.E_border_relocation[face] + E_border_kernel[face]
                step.border_energy.last_step[border_name] = energy
                step.border_energy.total[border_name] += energy
