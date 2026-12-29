import logging
import torch as tch
from ... import constants as cst
from ...Operator import Operator
from ...Sim import StoreSpec
from ...mesh import StandardFields as fld
from ..Observer import Observer
from . import Kernel
from . import KleinNishina as kn
from .Emit import EmissionTable, EmitSource
from .Estimators import WriteEstimators, WriteLineEstimators
from .Lines import BuildLineTables, LineConstants, LINE_FIELDS
from .Mirrors import DeviceMirrors
from .Packets import PacketPool, RESONANCE_LINE
from .tracking import TrackerFor

_log = logging.getLogger("radpy")

# Philox keys of the shards are further apart than the number of substeps of
# a time step, so two shards do not use the same key in one step
SEED_STRIDE = 1 << 24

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

class KernelTables:
    """
    The ImcTables structure for one transport device, with the tensors that
    its pointers refer to.

    Attributes
    ----------
    struct : Kernel.ImcTables
    J_nu_tally : tch.Tensor
        (n_cells, n_bins) sum of E * path * Doppler^2 of the packet paths in
        each cell and comoving bin [erg cm].
    E_absorbed_tally : tch.Tensor
        (n_cells,) energy that the gas absorbed [erg].
    E_gamma_tally : tch.Tensor
        (n_cells,) energy that gamma-ray packets deposited [erg].
    E_border_tally : tch.Tensor
        (N_FACES,) energy that each border face absorbed [erg].
    J_blue_tally : tch.Tensor or None
        The tally of the radiation that arrives at each resonance of the
        line tables, for an operator with line_J_blue.
    """

    def __init__(self, struct, tensors, J_nu_tally, E_absorbed_tally, E_gamma_tally,
                 E_border_tally, line_tables=None, J_blue_tally=None):
        self.struct = struct
        self.tensors = tensors
        self.line_tables = line_tables
        self.J_nu_tally = J_nu_tally
        self.E_absorbed_tally = E_absorbed_tally
        self.E_gamma_tally = E_gamma_tally
        self.E_border_tally = E_border_tally
        self.J_blue_tally = J_blue_tally

class IMC(Operator):
    """
    Implicit Monte Carlo transport (Fleck and Cummings 1971).

    One call imc(sim, dt) moves all packets through the time step dt:

    1. Each packet in sim.packets gets the time budget dt.
    2. The operator finds the cell of each packet again, because the mesh
       can move between two calls.
    3. It makes packets from the energy of each source on the mesh and sets
       the source energy to zero.
    4. The Kokkos kernel moves all packets.
    5. Packets that left through an open border go to sim.observer.
    6. The tallies become the fields of the radiation group.

    Parameters
    ----------
    n_packets : dict
        Number of packets for each source name.  A value is an int (packets
        for each time step) or a PacketRate (packets for each second).
    devices : list of torch devices, optional
        The transport devices.  The first device must be the home device of
        the mesh.  The default is the home device only.
    batch_size : int
        If more than zero, the packets stay in host memory and go to the
        device in batches of this size.
    relativity : bool
        If False, all frame transforms use zero velocity:

        - The Doppler factor is one.
        - The directions have no aberration.
        - The frequencies do not change along the path.

        The mesh can still move.
    max_substeps : int
        Limit of the number of kernel substeps in one call.
    compact_every : int
        Number of substeps between two compactions of the packet arrays.
    t_eps_max, t_eps_fraction : float
        A packet with less time than min(t_eps_max, t_eps_fraction * dt) is
        at the end of its step.
    line_resonance : bool
        If True, each line of a cell with a Sobolev optical depth of
        line_resonance_tau_min or more is a resonance.  A packet interacts
        with a resonance at the position where its comoving frequency is the
        rest frequency of the line, with the probability 1 - exp(-tau).  The
        weaker lines stay in the opacity of their frequency bin.  If False,
        all lines are in the opacity of their bin.
    line_resonance_tau_min : float
        The limit of the Sobolev optical depth for line_resonance.
    line_downbranching : bool
        If True, a packet that scatters on a line can leave in a different
        line of the same upper level (fluorescence).  The upper level emits
        the packet in the branch j with the probability
        A_j nu_j beta_j / sum_k (A_k nu_k beta_k), where beta is the escape
        probability of a line (Lucy 1999).  If False, a packet that scatters
        on a line keeps its comoving frequency.
    line_J_blue : bool
        If True, the operator writes radiation.J_blue: the mean intensity at
        the blue edge of each line, which is the radiation that arrives at
        the line before the line changes it.  An operator that solves the
        rate equations of the levels needs this field.  For each resonance,
        the field is the estimate from the packets that arrive at the
        resonance.  For each other line, it is J_nu of the frequency bin of
        the line.  This option needs line_resonance.  The field has one
        value for each cell and line.

    Notes
    -----
    Reads:

    - opacity.alpha_abs
    - opacity.alpha_scat
    - opacity.emissivity
    - the source fields
    - gas.fleck_factor if the field exists (zero if not)
    - the gamma-ray coefficients of the opacity group if a gamma-ray packet
      exists

    With line_resonance or line_downbranching, it also reads the table of
    the lines, which is the coordinate of the mesh axis "lines", and the
    fields of the bound-bound opacity:

    - opacity.alpha_abs_line
    - opacity.alpha_scat_line
    - opacity.level_number_density
    - opacity.line_epsilon

    Writes:

    - radiation.J_nu
    - radiation.E_absorbed
    - radiation.E_gamma_deposited
    - radiation.gamma_deposition_rate
    - radiation.T_rad
    - radiation.J_blue (only with line_J_blue)

    Stores of the Sim container:

    - sim.packets (PacketPool)
    - sim.observer (Observer, with one time bin for all times if the user
      attached none)
    - sim.border_energy (BorderEnergy)

    With line_resonance, the packets get the field resonance_line.
    """
    reads = (fld.ALPHA_ABS, fld.ALPHA_SCAT, fld.EMISSIVITY)
    writes = (fld.J_NU, fld.E_ABSORBED, fld.E_GAMMA_DEPOSITED, fld.GAMMA_DEPOSITION_RATE,
              fld.T_RAD)

    def __init__(self, n_packets, devices=None, batch_size=0, relativity=True,
                 max_substeps=100000, compact_every=128, t_eps_max=1e-9,
                 t_eps_fraction=1e-6, line_resonance=False, line_resonance_tau_min=0.01,
                 line_downbranching=False, line_J_blue=False):
        if not isinstance(n_packets, dict):
            raise TypeError("n_packets must be a dict that gives the number of packets "
                            "for each source name.")
        self.n_packets = dict(n_packets)
        self.devices = None if devices is None else [tch.device(device) for device in devices]
        self.batch_size = int(batch_size)
        self.relativity = bool(relativity)
        self.max_substeps = int(max_substeps)
        self.compact_every = int(compact_every)
        self.t_eps_max = float(t_eps_max)
        self.t_eps_fraction = float(t_eps_fraction)
        self.line_resonance = bool(line_resonance)
        self.line_resonance_tau_min = float(line_resonance_tau_min)
        self.line_downbranching = bool(line_downbranching)
        self.line_J_blue = bool(line_J_blue)
        if self.line_resonance and not self.line_resonance_tau_min > 0.0:
            raise ValueError(f"line_resonance_tau_min must be more than zero, but it is "
                             f"{line_resonance_tau_min}.")
        if self.line_J_blue and not self.line_resonance:
            raise ValueError("line_J_blue needs line_resonance = True.  The estimate of "
                             "J_blue comes from the packets that arrive at a resonance.")
        self.uses_lines = self.line_resonance or self.line_downbranching
        if self.uses_lines:
            self.reads = type(self).reads + LINE_FIELDS
        if self.line_J_blue:
            self.writes = type(self).writes + (fld.J_BLUE,)
        self.mirrors = DeviceMirrors()
        self._kn_tables = {}
        self._line_constants = {}

    def Prepare(self, mesh):
        if mesh.spectrum is None:
            raise ValueError("The IMC transport needs a frequency grid "
                             "(mesh.AttachSpectrum).")
        if mesh.flow.kind not in ("static", "homologous"):
            raise ValueError(f"The IMC kernel has no code for a {mesh.flow.kind} flow.")
        for name in (fld.ALPHA_ABS, fld.ALPHA_SCAT, fld.EMISSIVITY):
            if not mesh.Has(name):
                raise ValueError(f"The IMC transport needs the field {name.path}.  "
                                 f"Compute the opacity before the first transport step.")
        if self.uses_lines:
            if "lines" not in mesh.axes or not all(mesh.Has(spec) for spec in LINE_FIELDS):
                raise ValueError(
                    "The line transport (line_resonance and line_downbranching) needs "
                    "the fields of a bound-bound opacity, for example BoundBound_Sobolev.  "
                    "Compute the opacity before the first transport step.")
            if self.line_resonance and not self.UsesVelocity(mesh):
                raise ValueError(
                    "line_resonance needs a homologous mesh and relativity = True.  A "
                    "packet arrives at a resonance through the drift of its comoving "
                    "frequency, and the frequency does not drift without a velocity.")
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
            raise KeyError(f"n_packets of the IMC operator has no entry for the source "
                           f"'{source_name}'.")
        value = self.n_packets[source_name]
        return value.Count(dt) if isinstance(value, PacketRate) else int(value)

    def BorderConditions(self, mesh, tracker):
        """Kernel code of the border condition of each face number."""
        codes = [Kernel.BORDER_NONE] * Kernel.N_FACES
        for face, border_name in enumerate(tracker.FACE_BORDERS):
            if border_name in mesh.borders:
                codes[face] = Kernel.BORDER_CODES[mesh.borders[border_name]]
        return codes

    def LineConstantsOn(self, mesh, device):
        """
        The constants of the lines of the mesh for the kernel on `device`.
        The operator makes them one time for each line table and device.
        """
        line_table = mesh.axes["lines"].coordinate
        key = (id(line_table), tch.device(device))
        entry = self._line_constants.get(key)
        if entry is None or entry[0] is not line_table:
            entry = self._line_constants[key] = (line_table, LineConstants(line_table, device))
        return entry[1]

    def BuildLineTables(self, mesh):
        """
        The line tables of a transport step on the home device of the mesh,
        or None when the operator uses no line transport.
        """
        if not self.uses_lines:
            return None
        return BuildLineTables(
            mesh, self.LineConstantsOn(mesh, mesh.device),
            resonance_tau_min=self.line_resonance_tau_min if self.line_resonance else None,
            downbranching=self.line_downbranching)

    def _KleinNishinaTable(self, device):
        table = self._kn_tables.get(device)
        if table is None:
            table = self._kn_tables[device] = kn.BuildScatterTable(device=device,
                                                                   dtype=tch.float64)
        return table

    def BuildKernelTables(self, mesh, device, dt, emission_table, has_gamma,
                          line_tables=None):
        """
        The tables of the kernel for one transport device, with zero tallies.

        Parameters
        ----------
        device : torch device
        dt : float
            Length of the time step [s].
        emission_table : EmissionTable
        has_gamma : bool
            A gamma-ray packet can exist, so the kernel needs the gamma-ray
            coefficients.
        line_tables : LineTables, optional
            The line tables of the step on the home device of the mesh
            (BuildLineTables).

        Returns
        -------
        KernelTables
        """
        device = tch.device(device)
        tracker = TrackerFor(mesh)
        n_cells, n_bins = mesh.n_cells, mesh.spectrum.n_bins
        tensors = []

        def Pointer(tensor):
            tensor = self.mirrors.Tensor(tensor, device)
            if tensor.dtype != tch.float64:
                tensor = tensor.to(tch.float64)
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            tensors.append(tensor)
            return tensor.data_ptr()

        def Zeros(*shape):
            return tch.zeros(shape, device=device, dtype=tch.float64)

        J_nu_tally = Zeros(n_cells, n_bins)
        E_absorbed_tally = Zeros(n_cells)
        E_gamma_tally = Zeros(n_cells)
        E_border_tally = Zeros(Kernel.N_FACES)
        kernel_tables = Kernel.ImcTables()
        kernel_tables.J_nu_tally = J_nu_tally.data_ptr()
        kernel_tables.E_absorbed_tally = E_absorbed_tally.data_ptr()
        kernel_tables.E_gamma_tally = E_gamma_tally.data_ptr()
        kernel_tables.E_border_tally = E_border_tally.data_ptr()
        kernel_tables.alpha_abs = Pointer(mesh.opacity.alpha_abs)
        kernel_tables.alpha_scat = Pointer(mesh.opacity.alpha_scat)
        kernel_tables.emission_cumulative = Pointer(emission_table.cumulative)
        kernel_tables.emission_total = Pointer(emission_table.total)
        kernel_tables.fleck_factor = Pointer(mesh.gas.fleck_factor if mesh.Has(fld.FLECK_FACTOR)
                                 else Zeros(n_cells))
        if has_gamma:
            for spec in (fld.GAMMA_COMPTON_COEFFICIENT, fld.GAMMA_PHOTOELECTRIC_COEFFICIENT):
                if not mesh.Has(spec):
                    raise ValueError(
                        f"A gamma-ray packet needs the field {spec.path}.  Call the "
                        f"GammaRay opacity operator before the transport step.")
            kernel_tables.gamma_compton = Pointer(mesh.opacity.gamma_compton_coefficient)
            kernel_tables.gamma_photoelectric = Pointer(
                mesh.opacity.gamma_photoelectric_coefficient)
        else:
            kernel_tables.gamma_compton = Pointer(Zeros(n_cells))
            kernel_tables.gamma_photoelectric = Pointer(Zeros(n_cells))
        kernel_tables.nu_edges = Pointer(mesh.spectrum.nu_edges)
        geometry_values, geometry_sizes = tracker.KernelGeometry(mesh, device)
        (kernel_tables.geometry_values_0, kernel_tables.geometry_values_1,
         kernel_tables.geometry_values_2) = (Pointer(values) for values in geometry_values)
        kn_cos_table, kn_log_x = self._KleinNishinaTable(device)
        kernel_tables.kn_cos_table = Pointer(kn_cos_table)
        kernel_tables.kn_log_x = Pointer(kn_log_x)
        kernel_tables.n_cells, kernel_tables.n_bins = n_cells, n_bins
        kernel_tables.n_kn_x, kernel_tables.n_kn_u = (int(size) for size in kn_cos_table.shape)
        (kernel_tables.geometry_size_0, kernel_tables.geometry_size_1,
         kernel_tables.geometry_size_2) = (int(size) for size in geometry_sizes)
        for face, code in enumerate(self.BorderConditions(mesh, tracker)):
            kernel_tables.border_condition[face] = code
        kernel_tables.geometry = tracker.GEOMETRY
        uses_velocity = self.UsesVelocity(mesh)
        kernel_tables.homologous = int(uses_velocity)
        kernel_tables.r_0_is_zero = int(uses_velocity and mesh.flow.r_0 == 0.0)
        kernel_tables.has_gamma = int(bool(has_gamma))
        kernel_tables.c_light = cst.c_light
        kernel_tables.t_expansion = float(mesh.t)
        kernel_tables.r_0 = float(mesh.flow.r_0) if uses_velocity else 0.0
        kernel_tables.nu_to_MeV = cst.h_planck / cst.MeV2erg
        kernel_tables.m_e_MeV = cst.m_e_MeV
        kernel_tables.t_eps = min(self.t_eps_max, self.t_eps_fraction * float(dt))
        J_blue_tally = None
        if line_tables is not None:
            if device != mesh.device:
                line_tables = line_tables.To(device, self.LineConstantsOn(mesh, device))
            # With resonances, this replaces alpha_abs and alpha_scat with the
            # opacity that does not include the resonances
            line_tables.SetPointers(kernel_tables, mesh.AxisSize("levels"))
            if self.line_J_blue and line_tables.has_resonances:
                # A tally has one row or more, so its pointer is valid
                J_blue_tally = Zeros(max(line_tables.n_resonances, 1))
                kernel_tables.J_blue_tally = J_blue_tally.data_ptr()
        return KernelTables(kernel_tables, tensors, J_nu_tally, E_absorbed_tally, E_gamma_tally,
                            E_border_tally, line_tables, J_blue_tally)

    def _Relocate(self, mesh, tracker, shard, E_border):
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
        outside = in_mesh & (cell < 0)
        if bool(outside.any()):
            codes = self.BorderConditions(mesh, tracker)
            nearest_cell = tracker.NearestCell(mesh_here, shard.X)
            for face_number in range(len(tracker.FACE_BORDERS)):
                rows = (outside & (face == face_number)).nonzero().squeeze(1)
                if rows.numel() == 0:
                    continue
                code = codes[face_number]
                if code == Kernel.BORDER_CODES["open"]:
                    cell[rows] = -2
                    shard.t_escape[rows] = float(mesh.t)
                    shard.t_remaining[rows] = 0.0
                elif code == Kernel.BORDER_CODES["absorb"]:
                    cell[rows] = -1
                    E_border[face_number] += float(shard.E[rows].sum())
                else:
                    cell[rows] = nearest_cell[rows]
                    if code == Kernel.BORDER_CODES["reflect"]:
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

    def _Propagate(self, sim, packets, tables, dt):
        """Run the kernel for all shards.  Returns the largest substep count."""
        mesh = sim.mesh
        seed = int(tch.randint(0, 2 ** 30, (1,), device="cpu"))
        n_substeps = 0
        if self.batch_size > 0 and not packets.multi:
            # The packets are in host memory.  Each batch goes to the device
            # for the full time step and then returns
            shard = packets.shards[0]
            device = packets.devices[0]
            for start in range(0, shard.n, self.batch_size):
                host_rows = shard.Slice(start, min(start + self.batch_size, shard.n))
                batch = host_rows.To(device).Contiguous()
                result = Kernel.Propagate(
                    [(tables[0].struct, batch, seed + start // self.batch_size, None)],
                    dt, mesh.t, self.max_substeps, self.compact_every)
                host_rows.CopyFrom(batch)
                n_substeps = max(n_substeps, self._CheckSubsteps(result[0]))
            return n_substeps
        jobs = []
        for k, shard in enumerate(packets.shards):
            if shard.n == 0:
                continue
            packets.shards[k] = shard = shard.Contiguous()
            jobs.append((tables[k].struct, shard, seed + k * SEED_STRIDE, packets.streams[k]))
        # CUDA gives no sequence to work on two streams.  All torch work is on
        # the default stream of its device, and only the kernels use the
        # streams of the shards.  Thus the default streams must be idle before
        # the kernels start, and the kernel call returns after the last
        # kernel of each shard
        packets.Sync()
        for result in Kernel.Propagate(jobs, dt, mesh.t, self.max_substeps, self.compact_every):
            n_substeps = max(n_substeps, self._CheckSubsteps(result))
        packets.Sync()
        return n_substeps

    def _CheckSubsteps(self, result):
        n_substeps, n_active = result
        if n_substeps >= self.max_substeps and n_active > 0:
            _log.warning(f"The IMC transport stopped at max_substeps = {self.max_substeps} "
                         f"with {n_active} packets that have time in the step.")
        return n_substeps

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

    def __call__(self, sim, dt):
        """
        Move the radiation of the Sim container through the time step dt.

        Parameters
        ----------
        sim : Sim
        dt : float
            Length of the time step [s].
        """
        mesh = sim.mesh
        dt = float(dt)
        self.Prepare(mesh)
        tracker = TrackerFor(mesh)
        packets = sim.Require(StoreSpec("packets", self._MakePool))
        observer = sim.Require(StoreSpec("observer", lambda sim: Observer(mesh.spectrum)))
        border_energy = sim.Require(StoreSpec(
            "border_energy", lambda sim: BorderEnergy(mesh.borders)))
        with sim.Timer("imc"), tch.no_grad():
            E_border = [0.0] * Kernel.N_FACES
            if self.line_resonance:
                packets.Require(RESONANCE_LINE)
            packets.RefreshTime(dt)
            for shard in packets.shards:
                self._Relocate(mesh, tracker, shard, E_border)
            emission_table = EmissionTable(mesh)
            self._EmitSources(sim, tracker, packets, dt, emission_table)
            has_gamma = self._HasGamma(mesh, packets)
            line_tables = self.BuildLineTables(mesh)
            tables = [self.BuildKernelTables(mesh, device, dt, emission_table, has_gamma,
                                             line_tables)
                      for device in packets.devices]
            n_substeps = self._Propagate(sim, packets, tables, dt)
            self._Collect(sim, packets, observer)
            home = mesh.device
            WriteEstimators(
                mesh,
                sum(table.J_nu_tally.to(home) for table in tables),
                sum(table.E_absorbed_tally.to(home) for table in tables),
                sum(table.E_gamma_tally.to(home) for table in tables), dt)
            if self.line_J_blue:
                WriteLineEstimators(
                    mesh, line_tables,
                    sum(table.J_blue_tally.to(home) for table in tables), dt)
            E_border_kernel = sum(table.E_border_tally.to(home) for table in tables).tolist()
            for face, border_name in enumerate(tracker.FACE_BORDERS):
                if border_name in border_energy.total:
                    energy = E_border[face] + E_border_kernel[face]
                    border_energy.last_step[border_name] = energy
                    border_energy.total[border_name] += energy
        sim.Count("n_imc_substeps", n_substeps)
        return n_substeps
