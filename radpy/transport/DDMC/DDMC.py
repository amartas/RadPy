import logging
import torch as tch
from ...mesh import StandardFields as fld
from ...utils import Relativity as rel
from ..Emit import FlowVelocity
from ..MonteCarlo import MonteCarloTransport
from ..Packets import CatPackets, DIFFUSION_PENDING
from . import Kernel
from .Tables import AllPairs, KernelTables, RegionTables
from .geometry import GeometryFor

_log = logging.getLogger("radpy")

# Philox keys of the shards and of the packet batches are further apart than
# the number of substeps of a pass, so two of them do not use the same key
SEED_STRIDE = 1 << 24
# The keys of the diffusion passes are above the keys of all other packet
# kernels, so two transport methods do not use the same key in one step
SEED_OFFSET = 1 << 41

class DDMC(MonteCarloTransport):
    """
    Discrete Diffusion Monte Carlo transport (Densmore et al. 2007), with
    frequency groups and a lump of the opaque groups of each cell (Wollaeger
    and van Rossum 2014).

    A packet in the diffusion region has no position and no direction.  It
    has a cell, a comoving frequency, and a comoving energy, and it moves
    between cells and frequency bins in events.  The region is a set of
    (cell, bin) pairs.  The method is correct where the gas is opaque.

    One call ddmc(sim, dt) moves all packets through the time step dt by
    diffusion, with all pairs of the mesh in the region:

    1. Each packet in sim.packets gets the time budget dt, and the operator
       finds its cell again.
    2. It makes packets from the energy of each source on the mesh.
    3. The Kokkos kernel moves all packets.
    4. Each packet gets a position, a direction, and the lab frame values
       again (the census).  Packets that left through an open border go to
       sim.observer.
    5. The tallies become the fields of the radiation group.

    An operator that uses DDMC for a part of the mesh calls the stages
    BuildTables, Split, Pass, and Return between BeginStep and EndStep.

    On a homologous mesh, the census moves each packet with the flow through
    dt, because a packet in the region moves with the gas.  The time loop
    must thus call mesh.Advance(dt) with the same dt after the transport
    call.  Each packet is then in the cell that the transport gave it.

    Parameters
    ----------
    n_packets : dict, optional
        Number of packets for each source name.  A value is an int (packets
        for each time step) or a PacketRate (packets for each second).  Only
        a call ddmc(sim, dt) needs this argument.
    devices : list of torch devices, optional
        The transport devices.  The first device must be the home device of
        the mesh.  The default is the home device only.
    batch_size : int
        If more than zero, the packets stay in host memory and go to the
        device in batches of this size.
    relativity : bool
        If False, all frame transforms use zero velocity, and the radiation
        in the region has no Doppler shift and no expansion loss.  The mesh
        can still move, and the census moves the packets with it.
    tau_lump : float
        A pair of the region is in the lump of its cell when its absorption
        optical depth, alpha_abs * width, is this value or more.
    max_substeps : int
        Limit of the number of kernel substeps in one pass.
    compact_every : int
        Number of substeps between two compactions of the packet arrays.
    t_eps_max, t_eps_fraction : float
        A packet with less time than min(t_eps_max, t_eps_fraction * dt) is
        at the end of its step.
    drain_stop_count : int
        A pass ends when this number of packets or fewer have time in the
        step at a compaction.  These packets go to the census.  Without
        this rule, a few packets with a very large number of events hold the
        pass.

    Notes
    -----
    Reads:

    - opacity.alpha_abs
    - opacity.alpha_scat
    - opacity.emissivity
    - gas.T_gas
    - the source fields
    - gas.fleck_factor if the field exists (zero if not)

    Writes:

    - radiation.J_nu
    - radiation.E_absorbed
    - radiation.E_gamma_deposited (zero)
    - radiation.gamma_deposition_rate (zero)
    - radiation.T_rad

    Stores of the Sim container:

    - sim.packets (PacketPool)
    - sim.observer (Observer, with one time bin for all times if the user
      attached none)
    - sim.border_energy (BorderEnergy)

    The operator has no gamma-ray transport.  A call ddmc(sim, dt) gives an
    error for a gamma-ray source.
    """
    reads = MonteCarloTransport.reads + (fld.T_GAS,)

    def __init__(self, n_packets=None, devices=None, batch_size=0, relativity=True,
                 tau_lump=1.0, max_substeps=1000000, compact_every=128, t_eps_max=1e-9,
                 t_eps_fraction=1e-6, drain_stop_count=10):
        super().__init__(n_packets, devices=devices, batch_size=batch_size,
                         relativity=relativity)
        self.tau_lump = float(tau_lump)
        self.max_substeps = int(max_substeps)
        self.compact_every = int(compact_every)
        self.t_eps_max = float(t_eps_max)
        self.t_eps_fraction = float(t_eps_fraction)
        self.drain_stop_count = int(drain_stop_count)
        if self.compact_every < 1:
            raise ValueError(f"compact_every must be 1 or more, but it is {compact_every}.")

    def Prepare(self, mesh):
        GeometryFor(mesh)
        if not mesh.Has(fld.T_GAS):
            raise ValueError("The DDMC transport needs the field gas.T_gas.  The spectrum "
                             "of the radiation in a frequency bin has the Planck shape at "
                             "this temperature.")
        super().Prepare(mesh)

    def RegionWidth(self, mesh):
        """
        (n_cells,) length of each cell for the optical depth tests of the
        region and of the lump [cm].
        """
        return GeometryFor(mesh).RegionWidth(mesh)

    def InnerSpeed(self, mesh):
        """
        (n_cells,) speed of each cell for a speed limit of the region
        [cm s^-1].
        """
        return GeometryFor(mesh).InnerSpeed(mesh)

    def BuildTables(self, mesh, step, region=None, path_absorbed_tally=False):
        """
        The tables of the kernel for each transport device of a step, with
        the tallies of the step.

        Parameters
        ----------
        mesh : Mesh
        step : TransportStep
        region : tch.Tensor, optional
            (n_cells, n_bins) bool, True for a pair of the diffusion region.
            The default is all pairs.
        path_absorbed_tally : bool
            Make the tally of E * path * absorption for each device.

        Returns
        -------
        list of KernelTables
            In the sequence of step.packets.devices.
        """
        geometry = GeometryFor(mesh)
        uses_velocity = self.UsesVelocity(mesh)
        all_pairs = region is None
        region_tables = RegionTables(
            mesh, geometry, AllPairs(mesh) if all_pairs else region, self.tau_lump,
            step.emission_table, self.BorderConditions(mesh, geometry), uses_velocity)
        t_eps = min(self.t_eps_max, self.t_eps_fraction * step.dt)
        tables = []
        for device, tallies in zip(step.packets.devices, step.tallies):
            kernel_tables = KernelTables(region_tables, mesh, geometry, device, tallies, step.dt,
                                         t_eps, uses_velocity, path_absorbed_tally)
            kernel_tables.region_tables = region_tables
            kernel_tables.all_pairs = all_pairs
            kernel_tables.mesh = self.mirrors.Mesh(mesh, device)
            kernel_tables.nu_edges = self.mirrors.Tensor(mesh.spectrum.nu_edges, device)
            tables.append(kernel_tables)
        return tables

    def _InRegion(self, kernel_tables, X, D, nu, idx):
        """
        (N,) True for a packet whose (cell, comoving bin) pair is in the
        region.  All arguments are on the device of the tables.
        """
        mesh_here = kernel_tables.mesh
        velocity = FlowVelocity(mesh_here, X, self.UsesVelocity(mesh_here))
        # The comoving frequency goes to the data type of the packet frequency
        # before the bin search, as in the entry transform of the kernel.  A
        # search in 64 bits can give the bin above for a frequency near an edge
        nu_cmf = (nu.to(tch.float64) * rel.DopplerFactor(D, velocity)).to(nu.dtype)
        n_bins = kernel_tables.in_region.shape[1]
        bin_index = (tch.bucketize(nu_cmf.to(tch.float64), kernel_tables.nu_edges) - 1).clamp(
            0, n_bins - 1)
        return kernel_tables.in_region[idx.clamp_min(0).long(), bin_index]

    def _Admitted(self, shard, kernel_tables, pending_only):
        """(N,) mask of the packets of a shard that a pass moves."""
        admitted = (shard.idx >= 0) & tch.isnan(shard.t_escape) & (~shard.gamma)
        if pending_only:
            admitted = admitted & shard.fields[DIFFUSION_PENDING.name]
        if kernel_tables.all_pairs:
            return admitted
        device = kernel_tables.device
        if shard.device == device:
            return admitted & self._InRegion(kernel_tables, shard.X, shard.D, shard.nu,
                                             shard.idx)
        # The shard is in host memory.  The positions go to the device in
        # batches, so the device does not hold all positions at one time
        in_region = tch.zeros_like(admitted)
        batch_size = self.batch_size if self.batch_size > 0 else shard.n
        for start in range(0, shard.n, batch_size):
            rows = slice(start, min(start + batch_size, shard.n))
            in_region[rows] = self._InRegion(
                kernel_tables, shard.X[rows].to(device), shard.D[rows].to(device),
                shard.nu[rows].to(device), shard.idx[rows].to(device)).to(shard.device)
        return admitted & in_region

    def Split(self, step, tables, pending_only=False):
        """
        Remove from the pool the packets that a pass moves, and return them.

        A pass moves each packet in the mesh whose (cell, comoving bin) pair
        is in the region.  It does not move a gamma-ray packet.

        Parameters
        ----------
        step : TransportStep
        tables : list of KernelTables
            The tables of each transport device (BuildTables).
        pending_only : bool
            Take only the packets with the mark diffusion_pending.

        Returns
        -------
        list of Packets
            The packets from each shard, in the lab frame.

        Notes
        -----
        After the call, the mark diffusion_pending of each packet is False,
        in the pool and in the result.
        """
        packets = step.packets
        admitted_packets = []
        for k, shard in enumerate(packets.shards):
            if shard.n == 0:
                admitted_packets.append(shard)
                continue
            admitted = self._Admitted(shard, tables[k], pending_only)
            n_admitted = int(admitted.sum())
            if n_admitted == shard.n:
                part, packets.shards[k] = shard, shard.Slice(0, 0)
            elif n_admitted == 0:
                part = shard.Slice(0, 0)
            else:
                part, packets.shards[k] = shard.Select(admitted), shard.Select(~admitted)
            # The split is the answer to each mark.  A packet with the mark
            # whose pair is not in the region stays in the pool without the
            # mark, and the transport method of the pool moves it again
            for packets_part in (part, packets.shards[k]):
                if DIFFUSION_PENDING.name in packets_part.fields and packets_part.n > 0:
                    packets_part.fields[DIFFUSION_PENDING.name].fill_(False)
            admitted_packets.append(part)
        return admitted_packets

    def _Sort(self, moved, exits, counters):
        """
        Divide the packets of a pass by their result.

        Returns
        -------
        returned : Packets
            The packets that left the region or the mesh.
        census : Packets
            The packets that stayed in the region to the end of the step.
        """
        exit_kind = exits.exit_kind[:moved.n]
        counts = tch.bincount(exit_kind.long(), minlength=len(Kernel.EXIT_NAMES)).tolist()
        for name, count in zip(Kernel.EXIT_NAMES, counts):
            counters["n_" + ("census" if name == "none" else name)] += count
        stays = exit_kind == Kernel.EXIT_NONE
        # A packet that a border absorbed has the cell -1, and the pool does
        # not get it back.  The border tally has its energy
        returns = (~stays) & (moved.idx != -1)
        if counts[Kernel.EXIT_NONE] == moved.n:
            return moved.Slice(0, 0), moved
        return moved.Select(returns), moved.Select(stays)

    def Pass(self, sim, step, tables, admitted_packets):
        """
        One diffusion pass: the entry transform, the substep loop, and the
        exit transforms of the packets from Split.

        Parameters
        ----------
        sim : Sim
        step : TransportStep
        tables : list of KernelTables
            The tables of each transport device (BuildTables).
        admitted_packets : list of Packets
            The packets from each shard (Split).

        Returns
        -------
        returned_packets : list of Packets
            For each shard, the packets that go back to the pool: the
            packets that left the region with time in the step, and the
            packets that escaped.
        census_packets : list of Packets
            For each shard, the packets that stayed in the region to the end
            of the step.  They have no time in the step.
        counters : dict
            Number of the packets of the pass ("n_admitted"), of each result
            ("n_census", "n_face", "n_doppler", "n_scatter", "n_stray",
            "n_escape", "n_absorbed"), and the largest number of substeps of
            a shard ("n_substeps").
        """
        mesh = sim.mesh
        packets, dt = step.packets, step.dt
        seed = SEED_OFFSET + int(tch.randint(0, 2 ** 30, (1,), device="cpu"))
        counters = {"n_" + ("census" if name == "none" else name): 0
                    for name in Kernel.EXIT_NAMES}
        counters["n_admitted"] = sum(part.n for part in admitted_packets)
        counters["n_substeps"] = 0
        returned_packets = [part.Slice(0, 0) for part in admitted_packets]
        census_packets = [part.Slice(0, 0) for part in admitted_packets]
        if counters["n_admitted"] == 0:
            return returned_packets, census_packets, counters

        def Run(jobs):
            results = Kernel.Propagate(jobs, dt, mesh.t, self.max_substeps, self.compact_every,
                                       self.drain_stop_count)
            for n_substeps, n_active, stopped_at_limit, drained in results:
                counters["n_substeps"] = max(counters["n_substeps"], n_substeps)
                if stopped_at_limit and n_active > 0:
                    _log.warning(
                        f"The DDMC transport stopped at max_substeps = {self.max_substeps} "
                        f"with {n_active} packets that have time in the step.  These "
                        f"packets go to the census.")

        host_device = admitted_packets[0].device
        if not packets.multi and host_device != packets.devices[0]:
            # The packets are in host memory.  Each batch goes to the device
            # for the full pass and then returns
            device = packets.devices[0]
            part = admitted_packets[0]
            batch_size = self.batch_size if self.batch_size > 0 else part.n
            returned_parts, census_parts = [], []
            for batch_number, start in enumerate(range(0, part.n, batch_size)):
                moved = part.Slice(start, min(start + batch_size, part.n)).To(
                    device).Contiguous()
                exits = Kernel.Exits(moved.n, device)
                Run([(tables[0].struct, moved, exits, seed + batch_number * SEED_STRIDE, None)])
                tables[0].SpreadLump()
                returned, census = self._Sort(moved, exits, counters)
                returned_parts.append(returned.To(host_device))
                census_parts.append(census.To(host_device))
            returned_packets[0] = CatPackets(returned_parts, device=host_device)
            census_packets[0] = CatPackets(census_parts, device=host_device)
            return returned_packets, census_packets, counters

        jobs, job_shards = [], []
        for k, part in enumerate(admitted_packets):
            if part.n == 0:
                continue
            moved = part.Contiguous()
            exits = Kernel.Exits(moved.n, moved.device)
            jobs.append((tables[k].struct, moved, exits, seed + k * SEED_STRIDE,
                         packets.streams[k]))
            job_shards.append(k)
        # All torch work is on the default stream of its device, and only the
        # kernels use the streams of the shards.  The default streams must be
        # idle before the kernels start
        packets.Sync()
        Run(jobs)
        packets.Sync()
        for k, (_, moved, exits, _, _) in zip(job_shards, jobs):
            tables[k].SpreadLump()
            returned_packets[k], census_packets[k] = self._Sort(moved, exits, counters)
        return returned_packets, census_packets, counters

    def Return(self, step, packet_parts):
        """
        Put packets back into the pool.

        Parameters
        ----------
        step : TransportStep
        packet_parts : list of Packets
            The packets for each shard, from Pass.
        """
        packets = step.packets
        for k, part in enumerate(packet_parts):
            if part.n > 0:
                packets.shards[k] = CatPackets([packets.shards[k], part],
                                               device=packets.storage_devices[k])

    def _CheckNoGamma(self, sim):
        mesh = sim.mesh
        has_gamma = any(source.particle == "gamma" for source in mesh.sources.values())
        if not has_gamma and sim.Has("packets"):
            has_gamma = any(bool(shard.gamma.any()) for shard in sim.packets.shards
                            if shard.n > 0)
        if has_gamma:
            raise ValueError(
                "The DDMC operator has no gamma-ray transport, but a source emits "
                "gamma-ray packets or sim.packets holds a gamma-ray packet.  Use the HMC "
                "operator, which moves the gamma-ray packets with IMC.")

    def __call__(self, sim, dt):
        """
        Move the radiation of the Sim container through the time step dt by
        diffusion.  All pairs of the mesh are in the region.

        Parameters
        ----------
        sim : Sim
        dt : float
            Length of the time step [s].

        Returns
        -------
        int
            The largest number of substeps of a shard.
        """
        with sim.Timer("ddmc"), tch.no_grad():
            self._CheckNoGamma(sim)
            step = self.BeginStep(sim, dt)
            tables = self.BuildTables(sim.mesh, step)
            admitted_packets = self.Split(step, tables)
            returned_packets, census_packets, counters = self.Pass(sim, step, tables,
                                                                   admitted_packets)
            self.Return(step, returned_packets)
            self.Return(step, census_packets)
            self.EndStep(sim, step)
        sim.Count("n_ddmc_substeps", counters["n_substeps"])
        sim.Count("n_ddmc_census", counters["n_census"])
        sim.Count("n_ddmc_stray", counters["n_stray"])
        return counters["n_substeps"]
