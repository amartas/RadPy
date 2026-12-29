import logging
import torch as tch
from ... import constants as cst
from ...mesh import StandardFields as fld
from ..Estimators import WriteLineEstimators
from ..MonteCarlo import MonteCarloTransport, StepTallies
from ..Packets import RESONANCE_LINE
from ..tracking import TrackerFor
from . import Interface
from . import Kernel
from . import KleinNishina as kn
from .Lines import BuildLineTables, LineConstants, LINE_FIELDS

_log = logging.getLogger("radpy")

# Philox keys of the shards are further apart than the number of substeps of
# a time step, so two shards do not use the same key in one step
SEED_STRIDE = 1 << 24

class KernelTables:
    """
    The ImcTables structure for one transport device, with the tensors that
    its pointers refer to.

    Attributes
    ----------
    struct : Kernel.ImcTables
    tallies : StepTallies
        The tallies that the kernel adds to.
    J_nu_tally, E_absorbed_tally, E_gamma_tally, E_border_tally : tch.Tensor
        The tensors of `tallies`.
    J_blue_tally : tch.Tensor or None
        The tally of the radiation that arrives at each resonance of the
        line tables, for an operator with line_J_blue.
    line_tables : LineTables or None
        The line tables on the device of the structure.
    """

    def __init__(self, struct, tensors, tallies, line_tables=None):
        self.struct = struct
        self.tensors = tensors
        self.tallies = tallies
        self.line_tables = line_tables
        self.J_nu_tally = tallies.J_nu
        self.E_absorbed_tally = tallies.E_absorbed
        self.E_gamma_tally = tallies.E_gamma
        self.E_border_tally = tallies.E_border
        self.J_blue_tally = tallies.J_blue

class IMC(MonteCarloTransport):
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

    The steps 1 to 3 are BeginStep, and the steps 5 and 6 are EndStep
    (MonteCarloTransport).  Step 4 is BuildStepTables, which makes the tables
    of the kernel for each transport device, and Propagate.  An operator that
    uses IMC for a part of the radiation calls these stages.  It gives the
    part of the mesh that a diffusion method moves as a DiffusionInterface
    object (BuildStepTables, RelocationGate) and as a region (EndStep).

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

    def __init__(self, n_packets, devices=None, batch_size=0, relativity=True,
                 max_substeps=100000, compact_every=128, t_eps_max=1e-9,
                 t_eps_fraction=1e-6, line_resonance=False, line_resonance_tau_min=0.01,
                 line_downbranching=False, line_J_blue=False):
        if not isinstance(n_packets, dict):
            raise TypeError("n_packets must be a dict that gives the number of packets "
                            "for each source name.")
        super().__init__(n_packets, devices=devices, batch_size=batch_size,
                         relativity=relativity)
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
        self._kn_tables = {}
        self._line_constants = {}

    def Prepare(self, mesh):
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

    def PacketFields(self):
        return (RESONANCE_LINE,) if self.line_resonance else ()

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
                          line_tables=None, tallies=None, interface=None):
        """
        The tables of the kernel for one transport device.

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
        tallies : StepTallies, optional
            The tallies of the step on `device`, to which the kernel adds.
            The default is new tallies with zero in each entry.
        interface : DiffusionInterface, optional
            The region of the mesh that a diffusion method moves.  The
            kernel then gives the mark diffusion_pending to a packet that
            enters the region, and does not move a packet with the mark.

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

        if tallies is None:
            tallies = StepTallies(mesh, device)
        kernel_tables = Kernel.ImcTables()
        kernel_tables.J_nu_tally = tallies.J_nu.data_ptr()
        kernel_tables.E_absorbed_tally = tallies.E_absorbed.data_ptr()
        kernel_tables.E_gamma_tally = tallies.E_gamma.data_ptr()
        kernel_tables.E_border_tally = tallies.E_border.data_ptr()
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
        if interface is not None:
            Interface.CheckInterface(mesh, tracker)

            def PointerInt8(tensor):
                tensor = self.mirrors.Tensor(tensor, device).to(tch.int8).contiguous()
                tensors.append(tensor)
                return tensor.data_ptr()

            Interface.SetPointers(kernel_tables, mesh, interface, Pointer, PointerInt8)
        if line_tables is not None:
            if device != mesh.device:
                line_tables = line_tables.To(device, self.LineConstantsOn(mesh, device))
            # With resonances, this replaces alpha_abs and alpha_scat with the
            # opacity that does not include the resonances
            line_tables.SetPointers(kernel_tables, mesh.AxisSize("levels"))
            if self.line_J_blue and line_tables.has_resonances:
                if tallies.J_blue is None:
                    # A tally has one row or more, so its pointer is valid
                    tallies.J_blue = Zeros(max(line_tables.n_resonances, 1))
                kernel_tables.J_blue_tally = tallies.J_blue.data_ptr()
        return KernelTables(kernel_tables, tensors, tallies, line_tables)

    def BuildStepTables(self, mesh, step, interface=None):
        """
        The tables of the kernel for each transport device of a step, with
        the tallies of the step.  The function also makes the line tables of
        the step (step.line_tables).

        Parameters
        ----------
        mesh : Mesh
        step : TransportStep
        interface : DiffusionInterface, optional
            The region of the mesh that a diffusion method moves (see
            BuildKernelTables).

        Returns
        -------
        list of KernelTables
            In the sequence of step.packets.devices.
        """
        step.line_tables = self.BuildLineTables(mesh)
        return [self.BuildKernelTables(mesh, device, step.dt, step.emission_table,
                                       step.has_gamma, step.line_tables, tallies, interface)
                for device, tallies in zip(step.packets.devices, step.tallies)]

    def RelocationGate(self, mesh, interface):
        """
        The function for the argument relocation_gate of BeginStep: it
        applies the boundary condition of the region of `interface` to the
        packets that the motion of the mesh put into a new cell
        (Interface.GateRelocations).
        """
        Interface.CheckInterface(mesh, TrackerFor(mesh))
        uses_velocity = self.UsesVelocity(mesh)

        def Gate(mesh_here, shard, in_mesh, cell):
            return Interface.GateRelocations(mesh, mesh_here, shard, in_mesh, cell, interface,
                                             self.mirrors, uses_velocity)

        return Gate

    def Propagate(self, sim, step, tables, stop_count=0):
        """
        Run the kernel for all shards until each packet is at the end of its
        time in the step, or has the mark diffusion_pending.  Each call uses
        a new random seed.

        Parameters
        ----------
        sim : Sim
        step : TransportStep
        tables : list of KernelTables
            The tables of each transport device (BuildStepTables).
        stop_count : int
            If more than zero, the call stops when this number of packets or
            fewer still move.  The packets that still move keep their time.
            An operator that moves packets with two methods uses this, so a
            pass of the second method does not wait for a few slow packets.

        Returns
        -------
        int
            The largest number of substeps of a shard.
        """
        mesh = sim.mesh
        packets, dt = step.packets, step.dt
        seed = int(tch.randint(0, 2 ** 30, (1,), device="cpu"))
        n_substeps = 0
        if self.batch_size > 0 and not packets.multi:
            # The packets are in host memory.  Each batch goes to the device
            # for the full time step and then returns
            shard = packets.shards[0]
            device = packets.devices[0]
            n_batches = max(1, -(-shard.n // self.batch_size))
            stop_count_batch = max(1, stop_count // n_batches) if stop_count > 0 else 0
            for start in range(0, shard.n, self.batch_size):
                host_rows = shard.Slice(start, min(start + self.batch_size, shard.n))
                batch = host_rows.To(device).Contiguous()
                result = Kernel.Propagate(
                    [(tables[0].struct, batch, seed + start // self.batch_size, None)],
                    dt, mesh.t, self.max_substeps, self.compact_every, stop_count_batch)
                host_rows.CopyFrom(batch)
                n_substeps = max(n_substeps, self._CheckSubsteps(result[0], stop_count_batch))
            return n_substeps
        stop_count_shard = max(1, stop_count // packets.n_shards) if stop_count > 0 else 0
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
        for result in Kernel.Propagate(jobs, dt, mesh.t, self.max_substeps, self.compact_every,
                                       stop_count_shard):
            n_substeps = max(n_substeps, self._CheckSubsteps(result, stop_count_shard))
        packets.Sync()
        return n_substeps

    def _CheckSubsteps(self, result, stop_count=0):
        n_substeps, n_active = result
        if n_substeps >= self.max_substeps and n_active > stop_count:
            _log.warning(f"The IMC transport stopped at max_substeps = {self.max_substeps} "
                         f"with {n_active} packets that have time in the step.")
        return n_substeps

    def EndStep(self, sim, step, region=None):
        """
        The work of a transport step after the packets moved (see
        MonteCarloTransport.EndStep).  With line_J_blue, the function also
        writes radiation.J_blue from the line tables of the step.

        Parameters
        ----------
        sim : Sim
        step : TransportStep
        region : tch.Tensor, optional
            (n_cells, n_bins) bool, True for a pair that a diffusion method
            moved.  A packet in such a pair does not arrive at the line
            resonances, so a line whose bin is in the region of a cell gets
            J_nu of that bin.
        """
        super().EndStep(sim, step)
        if self.line_J_blue:
            home = sim.mesh.device
            WriteLineEstimators(
                sim.mesh, step.line_tables,
                sum(tallies.J_blue.to(home) for tallies in step.tallies), step.dt, region)

    def __call__(self, sim, dt):
        """
        Move the radiation of the Sim container through the time step dt.

        Parameters
        ----------
        sim : Sim
        dt : float
            Length of the time step [s].
        """
        with sim.Timer("imc"), tch.no_grad():
            step = self.BeginStep(sim, dt)
            tables = self.BuildStepTables(sim.mesh, step)
            n_substeps = self.Propagate(sim, step, tables)
            self.EndStep(sim, step)
        sim.Count("n_imc_substeps", n_substeps)
        return n_substeps
