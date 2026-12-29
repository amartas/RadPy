import logging
import math
import torch as tch
from ...Operator import Operator
from ...mesh import StandardFields as fld
from ..Diffusion import DiffusionInterface, SourceFraction
from ..Packets import CatPackets, DIFFUSION_PENDING

_log = logging.getLogger("radpy")

# Names of the results of a diffusion pass, for the counters of the Sim
# container
_EXIT_COUNTERS = ("face", "doppler", "scatter", "stray", "escape", "absorbed", "census")

class HMC(Operator):
    """
    Hybrid Monte Carlo transport: Discrete Diffusion Monte Carlo (DDMC)
    where the gas is opaque, and Implicit Monte Carlo (IMC) in all other
    places (Wollaeger et al. 2013, Wollaeger and van Rossum 2014).

    The diffusion region is a set of (cell, bin) pairs, where the bin is
    the bin of the comoving frequency.  The operator computes the region at
    the start of each call and writes it to transport.diffusion_region.  A
    pair is in the region when its optical depth,
    (alpha_abs + alpha_scat) * cell width, is tau_ddmc or more.

    One call hmc(sim, dt) moves all packets through the time step dt:

    1. The frame of the IMC operator gives each packet the time budget dt,
       finds its cell again, and makes the packets of the sources.
    2. The DDMC operator takes each packet whose pair is in the region and
       moves it.  A packet that leaves the region goes back to the pool with
       the time that it has left.
    3. The IMC operator moves the packets of the pool.  A packet that enters
       the region gets the mark diffusion_pending and waits.
    4. The DDMC operator takes the packets with the mark, and the steps 2
       and 3 repeat until no packet has the mark.
    5. The escaped packets go to sim.observer, and the tallies of the two
       methods become the fields of the radiation group.

    On a homologous mesh, the DDMC operator moves the packets of the region
    with the flow through dt at the end of the step.  The time loop must
    thus call mesh.Advance(dt) with the same dt after the transport call.

    Parameters
    ----------
    imc : IMC
        The operator for the pairs that are not in the region.  HMC uses the
        step frame of this operator, with its n_packets, devices,
        batch_size, and relativity.
    ddmc : DDMC
        The operator for the pairs of the region.  HMC copies devices,
        batch_size, and relativity from `imc` to this operator, so the two
        methods use the same values.
    tau_ddmc : float
        A pair is in the region when its optical depth is this value or
        more.
    tau_spatial : float
        The IMC operator gives a packet to the region only in a pair with
        this optical depth or more.  A packet that enters a pair of the
        region with a smaller optical depth continues as an IMC packet in
        this step.  The value must be tau_ddmc or more.  A value of
        approximately 2 * tau_ddmc is recommended: with a value near
        tau_ddmc, packets that leak from the outermost cells of the region
        go back into the region in each round, and the radiation energy
        density at the edge of the region is too large.
    imc_v_min : float
        A cell is not in the region when the speed of its inner border is
        this value or more [cm s^-1].
    tau_planck_min : float
        A cell is not in the region when its mean absorption optical depth,
        with the spectrum of its source function as the weight, is less
        than this value.
    max_rounds : int
        Limit of the number of rounds (steps 2 and 3) in one call.
    imc_stop_count : int
        If more than zero, an IMC pass stops when this number of packets or
        fewer still move, so the next DDMC pass does not wait for a few slow
        packets.

    Notes
    -----
    Reads: the fields of the two operators.

    Writes:

    - transport.diffusion_region
    - the fields of the radiation group that the IMC operator writes

    Stores of the Sim container: sim.packets, sim.observer, and
    sim.border_energy (the step frame of the IMC operator).

    The packets get the field diffusion_pending.

    Counters of sim.stats, as sums of all calls:

    - n_hmc_rounds
    - n_ddmc_packets: packets that the DDMC passes moved
    - n_ddmc_face, n_ddmc_doppler, n_ddmc_scatter, n_ddmc_stray: packets
      that left the region through a face, a Doppler shift, an effective
      scattering, or because the kernel found them outside of the region
    - n_ddmc_escape, n_ddmc_absorbed: packets of the region that left the
      mesh through an open border or that a border absorbed
    - n_ddmc_census: packets that stayed in the region to the end of a step
    - n_ddmc_substeps, n_imc_substeps
    - t_ddmc, t_imc, t_hmc: wall times [s]

    sim.stats["n_diffusion_cells"] is the number of cells with a pair in the
    region in the last call.
    """

    def __init__(self, imc, ddmc, tau_ddmc=5.0, tau_spatial=10.0, imc_v_min=math.inf,
                 tau_planck_min=0.0, max_rounds=10000, imc_stop_count=0):
        self.imc = imc
        self.ddmc = ddmc
        self.tau_ddmc = float(tau_ddmc)
        self.tau_spatial = float(tau_spatial)
        self.imc_v_min = float(imc_v_min)
        self.tau_planck_min = float(tau_planck_min)
        self.max_rounds = int(max_rounds)
        self.imc_stop_count = int(imc_stop_count)
        if self.tau_spatial < self.tau_ddmc:
            raise ValueError(f"tau_spatial must be tau_ddmc ({tau_ddmc}) or more, but it is "
                             f"{tau_spatial}.")
        if ddmc.tau_lump > self.tau_ddmc:
            raise ValueError(f"tau_lump of the DDMC operator must be tau_ddmc ({tau_ddmc}) or "
                             f"less, but it is {ddmc.tau_lump}.")
        if self.max_rounds < 1:
            raise ValueError(f"max_rounds must be 1 or more, but it is {max_rounds}.")
        if self.tau_spatial < 1.5 * self.tau_ddmc:
            _log.warning(
                f"tau_spatial ({tau_spatial}) is less than 1.5 * tau_ddmc ({tau_ddmc}).  "
                f"Packets that leak from the edge of the diffusion region can go back into "
                f"the region in each round, and the radiation energy density at the edge "
                f"is then too large.  A value of approximately 2 * tau_ddmc is recommended.")
        ddmc.devices = imc.devices
        ddmc.batch_size = imc.batch_size
        ddmc.relativity = imc.relativity
        self.reads = tuple(dict.fromkeys(tuple(imc.reads) + tuple(ddmc.reads)))
        self.writes = tuple(dict.fromkeys(tuple(imc.writes) + (fld.DIFFUSION_REGION,)))

    def Prepare(self, mesh):
        self.imc.Prepare(mesh)
        self.ddmc.Prepare(mesh)
        mesh.Require(fld.DIFFUSION_REGION, owner=type(self).__name__, access="write")

    def Region(self, mesh):
        """
        (n_cells, n_bins) bool, True for a pair of the diffusion region.

        Notes
        -----
        The opacity of the test is opacity.alpha_abs and opacity.alpha_scat
        of the mesh, with all lines.
        """
        alpha_abs = mesh.opacity.alpha_abs
        width = self.ddmc.RegionWidth(mesh)
        region = (alpha_abs + mesh.opacity.alpha_scat) * width[:, None] >= self.tau_ddmc
        if self.imc_v_min < math.inf:
            region = region & (self.ddmc.InnerSpeed(mesh) < self.imc_v_min)[:, None]
        if self.tau_planck_min > 0.0:
            source_fraction = SourceFraction(mesh)
            alpha_abs_mean = ((source_fraction * alpha_abs).sum(dim=1)
                              / source_fraction.sum(dim=1).clamp_min(1e-300))
            region = region & (alpha_abs_mean * width >= self.tau_planck_min)[:, None]
        return region

    def _Rounds(self, sim, step, imc_tables, ddmc_tables, counters):
        """
        The rounds of a step: a DDMC pass on the packets of the region, and
        then an IMC pass on the pool.  A round after the first takes only
        the packets with the mark diffusion_pending.

        Returns
        -------
        list of list of Packets
            For each shard, the packets that stayed in the region to the end
            of the step.  They wait outside of the pool, so the IMC passes
            do no work for them.
        """
        imc, ddmc = self.imc, self.ddmc
        packets = step.packets
        census_parts = [[] for _ in packets.shards]

        def MoveAllPackets():
            # An IMC pass with a stop count leaves packets that still have
            # time.  When no packet waits for the region, one more pass
            # without the stop count moves them
            if self.imc_stop_count > 0:
                with sim.Timer("imc"):
                    counters["n_imc_substeps"] += imc.Propagate(sim, step, imc_tables)

        n_pending = -1
        for round_number in range(self.max_rounds):
            counters["n_hmc_rounds"] += 1
            admitted_packets = ddmc.Split(step, ddmc_tables, pending_only=round_number > 0)
            n_admitted = sum(part.n for part in admitted_packets)
            if n_admitted > 0:
                with sim.Timer("ddmc"):
                    returned_packets, census_packets, pass_counters = ddmc.Pass(
                        sim, step, ddmc_tables, admitted_packets)
                ddmc.Return(step, returned_packets)
                for k, part in enumerate(census_packets):
                    if part.n > 0:
                        census_parts[k].append(part)
                counters["n_ddmc_packets"] += pass_counters["n_admitted"]
                counters["n_ddmc_substeps"] += pass_counters["n_substeps"]
                for name in _EXIT_COUNTERS:
                    counters["n_ddmc_" + name] += pass_counters["n_" + name]
            with sim.Timer("imc"):
                counters["n_imc_substeps"] += imc.Propagate(sim, step, imc_tables,
                                                            self.imc_stop_count)
            if packets.n == 0:
                return census_parts
            n_pending_before = n_pending
            n_pending = packets.PendingCount()
            if n_pending == 0:
                MoveAllPackets()
                n_pending = packets.PendingCount()
            if n_pending == 0:
                return census_parts
            if round_number > 0 and n_admitted == 0 and n_pending == n_pending_before:
                _log.warning(
                    f"The HMC transport has {n_pending} packets that wait for the diffusion "
                    f"region, but the DDMC operator did not take a packet in this round.  "
                    f"These packets keep time that they did not use.")
                MoveAllPackets()
                packets.ClearPending()
                return census_parts
        _log.warning(
            f"The HMC transport stopped at max_rounds = {self.max_rounds} with {n_pending} "
            f"packets that wait for the diffusion region.  These packets keep time that "
            f"they did not use.")
        MoveAllPackets()
        packets.ClearPending()
        return census_parts

    def __call__(self, sim, dt):
        """
        Move the radiation of the Sim container through the time step dt.

        Parameters
        ----------
        sim : Sim
        dt : float
            Length of the time step [s].

        Returns
        -------
        int
            Number of rounds.
        """
        mesh = sim.mesh
        imc, ddmc = self.imc, self.ddmc
        counters = dict.fromkeys(
            ("n_hmc_rounds", "n_ddmc_packets", "n_ddmc_substeps", "n_imc_substeps")
            + tuple("n_ddmc_" + name for name in _EXIT_COUNTERS), 0)
        with sim.Timer("hmc"), tch.no_grad():
            self.Prepare(mesh)
            region = self.Region(mesh)
            mesh.transport.diffusion_region = region
            has_region = bool(region.any())
            sim.stats["n_diffusion_cells"] = int(region.any(dim=1).sum())
            interface, relocation_gate = None, None
            if has_region:
                interface = DiffusionInterface(region, self.tau_spatial)
                relocation_gate = imc.RelocationGate(mesh, interface)
            step = imc.BeginStep(sim, dt, relocation_gate=relocation_gate,
                                 packet_fields=(DIFFUSION_PENDING,))
            imc_tables = imc.BuildStepTables(mesh, step, interface)
            if has_region:
                ddmc_tables = ddmc.BuildTables(mesh, step, region)
                census_parts = self._Rounds(sim, step, imc_tables, ddmc_tables, counters)
                ddmc.Return(step, [
                    CatPackets(parts, device=step.packets.storage_devices[k]) if parts
                    else step.packets.shards[k].Slice(0, 0)
                    for k, parts in enumerate(census_parts)])
            else:
                # Without a region, the step is one IMC pass without the
                # interface
                counters["n_hmc_rounds"] = 1
                with sim.Timer("imc"):
                    counters["n_imc_substeps"] = imc.Propagate(sim, step, imc_tables)
            imc.EndStep(sim, step, region if has_region else None)
        for name, value in counters.items():
            sim.Count(name, value)
        return counters["n_hmc_rounds"]
