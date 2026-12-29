import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.transport import (DensmoreCoefficient, DiffusionInterface, Packets, DIFFUSION_PENDING,
                             tracking)
from radpy.transport.IMC import Interface, Kernel
from radpy.utils import Relativity, Sampling
from tests.support import (GraySphere, UniformPackets, ShellPackets, SimWithPackets,
                           AtomicDataPath, needs_library, needs_atomic_data)

# The interface of the IMC operator to a diffusion region, and the HMC
# operator

pytestmark = needs_library

FLECK_FACTOR = 0.4
TAU_REGION_CELL = 12.0

def _TwoCells(region_cell, flow="static", tau_gate=10.0):
    """
    A sphere of two shells.  One shell is the diffusion region, with the
    optical depth TAU_REGION_CELL in each bin.  The other shell has no
    opacity, so a packet in it moves on a straight line to a face.

    Returns
    -------
    mesh : Spherical1D
    interface : DiffusionInterface
    """
    t = 10.0 * cst.day2s if flow == "homologous" else None
    scale = 0.5e9 * t if flow == "homologous" else 1.0
    mesh = rp.mesh.Spherical1D(np.array([0.0, 1.0, 2.0]) * scale, flow=flow, t=t)
    # Two wide bins: the comoving frequency of a packet stays in its bin
    mesh.AttachSpectrum(rp.SpectrumGrid(1.0e13, 1.0e17, 2))
    mesh.Require([fields.T_GAS, fields.FLECK_FACTOR, fields.ALPHA_ABS, fields.ALPHA_SCAT,
                  fields.EMISSIVITY])
    mesh.gas.T_gas = 1.0e4
    mesh.gas.fleck_factor = FLECK_FACTOR
    mesh.opacity.alpha_abs[region_cell] = 0.25 * TAU_REGION_CELL / scale
    mesh.opacity.alpha_scat[region_cell] = 0.75 * TAU_REGION_CELL / scale
    region = tch.zeros((2, 2), dtype=tch.bool, device=mesh.device)
    region[region_cell] = True
    return mesh, DiffusionInterface(region, tau_gate)

def _PacketsToFace(mesh, region_cell, n_packets, dt):
    """
    Packets in the shell that is not the region, on straight lines to the
    face between the two shells.

    Returns
    -------
    packets : Packets
    mu_face : tch.Tensor
        (N,) cosine of the angle between the direction and the radial
        direction at the crossing point, in the lab frame.
    """
    device = mesh.device
    r_face = float(mesh.geometry.r_borders[1])
    radial = Sampling.IsotropicDirections(n_packets, device=device)
    # The packets of the inner shell move out, and those of the outer shell
    # move in
    sign = 1.0 if region_cell == 1 else -1.0
    # With a cosine of 0.1 or more, the start position of each packet is on
    # the side of the face that is not the region
    mu_face = sign * (0.1 + 0.9 * tch.rand(n_packets, device=device, dtype=tch.float64))
    reference = tch.zeros_like(radial)
    reference.scatter_(1, radial.abs().argmin(dim=1, keepdim=True), 1.0)
    e1 = tch.nn.functional.normalize(tch.linalg.cross(radial, reference), dim=1)
    e2 = tch.linalg.cross(radial, e1)
    azimuth = 2.0 * math.pi * tch.rand(n_packets, device=device, dtype=tch.float64)
    sin_face = tch.sqrt(1.0 - mu_face ** 2)
    D = mu_face[:, None] * radial + sin_face[:, None] * (
        tch.cos(azimuth)[:, None] * e1 + tch.sin(azimuth)[:, None] * e2)
    packets = Packets(n_packets, device=device)
    packets.X = r_face * radial - 0.1 * r_face * D
    packets.D = D
    packets.nu = 3.0e15
    packets.E = 1.0
    packets.idx = 1 - region_cell
    packets.tau_remaining = 1.0e3
    packets.t_remaining = dt
    return packets, mu_face

def _InterfaceStep(mesh, interface, packets, dt, relativity=True):
    """The step objects of an IMC operator with the interface and no DDMC."""
    sim = SimWithPackets(mesh, packets)
    imc = rp.transport.IMC(n_packets={}, relativity=relativity)
    step = imc.BeginStep(sim, dt, packet_fields=(DIFFUSION_PENDING,))
    tables = imc.BuildStepTables(mesh, step, interface)
    return sim, imc, step, tables

# Packets that go to a face of the region get the mark with the probability
# coefficient * (1 + 1.5 mu).  The other packets go back into their cell with
# the cosine law, and their comoving energy does not change
@pytest.mark.parametrize("flow, region_cell", [("static", 1), ("static", 0), ("homologous", 1),
                                               ("homologous", 0)])
def test_entry_probability_and_reflection(flow, region_cell):
    n_packets = 400000
    mesh, interface = _TwoCells(region_cell, flow)
    r_face = float(mesh.geometry.r_borders[1])
    dt = 10.0 * r_face / cst.c_light
    packets, mu_face = _PacketsToFace(mesh, region_cell, n_packets, dt)
    _, _, step, tables = _InterfaceStep(mesh, interface, packets, dt)
    shard = step.packets.shards[0]
    D_start, E_start = shard.D.clone(), shard.E.clone()
    Kernel.Substep(tables[0].struct, shard, n_packets, 1234, 0)
    pending = shard.diffusion_pending
    # Each packet went to the face in this substep
    assert bool((shard.idx[pending] == region_cell).all())
    assert bool((shard.idx[~pending] == 1 - region_cell).all())
    assert abs(float(shard.t_remaining.max()) / dt - (1.0 - 0.01)) < 1e-4

    # The entry probability
    width = float(mesh.geometry.r_borders[2 if region_cell == 1 else 1]
                  - mesh.geometry.r_borders[1 if region_cell == 1 else 0])
    alpha_abs = mesh.opacity.alpha_abs[region_cell, 1]
    alpha_scat = mesh.opacity.alpha_scat[region_cell, 1]
    coefficient = float(DensmoreCoefficient(tch.tensor(width, device=mesh.device), alpha_abs,
                                            alpha_scat, FLECK_FACTOR))
    U = (r_face / mesh.t) / cst.c_light if flow == "homologous" else 0.0
    mu_cmf = (mu_face - U) / (1.0 - mu_face * U)
    probability = coefficient * (1.0 + 1.5 * mu_cmf.abs())
    # The probabilities are far from zero and from one, so the test finds an
    # error in the dependence on the direction
    assert 0.05 < float(probability.min()) and float(probability.max()) < 0.95
    n_mu_bins = 10
    mu_bin = ((mu_face.abs() - 0.1) / 0.9 * n_mu_bins).long().clamp(0, n_mu_bins - 1)
    n_entered = tch.zeros(n_mu_bins, dtype=tch.float64, device=mesh.device).index_add_(
        0, mu_bin, pending.double())
    expected = tch.zeros_like(n_entered).index_add_(0, mu_bin, probability)
    variance = tch.zeros_like(n_entered).index_add_(0, mu_bin, probability * (1.0 - probability))
    chi_square = float(((n_entered - expected) ** 2 / variance).sum())
    print(f"{flow}, region cell {region_cell}: chi-square {chi_square:.1f} for {n_mu_bins} "
          f"bins, entered fraction {float(pending.double().mean()):.4f}")
    # The 99.9 percent point of the chi-square distribution with 10 degrees
    # of freedom is 29.6
    assert chi_square < 29.6

    # A packet that enters against the flow gets the energy factor
    E_factor = shard.E[pending] / E_start[pending]
    if U > 0.0 and region_cell == 0:
        assert tch.allclose(E_factor, Interface.EntryEnergyFactor(mu_cmf[pending], tch.tensor(
            U, device=mesh.device, dtype=tch.float64)), rtol=1e-12)
        assert float((E_factor - 1.0).abs().max()) > 1e-3
    else:
        assert tch.allclose(E_factor, tch.ones_like(E_factor), rtol=1e-12)
    assert tch.equal(shard.D[pending], D_start[pending])

    # A reflected packet is in its cell immediately at the face
    reflected = ~pending
    radius = tch.linalg.vector_norm(shard.X[reflected], dim=1)
    depth = (radius - r_face) * (1.0 if region_cell == 0 else -1.0) / r_face
    assert float(depth.min()) > 0.0 and float(depth.max()) < 1e-8
    # The cosine law about the normal in the comoving frame, away from the
    # region: the mean cosine is 2 / 3 and the mean of its square is 1 / 2
    radial = shard.X[reflected] / radius[:, None]
    mu_lab = (shard.D[reflected] * radial).sum(dim=1)
    mu_reflect = (mu_lab - U) / (1.0 - mu_lab * U) * (-1.0 if region_cell == 1 else 1.0)
    assert float(mu_reflect.min()) >= 0.0
    assert abs(float(mu_reflect.mean()) - 2.0 / 3.0) < 4.0 * 0.2357 / math.sqrt(mu_reflect.numel())
    assert abs(float((mu_reflect ** 2).mean()) - 0.5) < 4.0 * 0.2887 / math.sqrt(
        mu_reflect.numel())
    # The comoving energy and frequency do not change
    velocity = mesh.flow.VelocityAt(shard.X[reflected], mesh.t)
    doppler_before = Relativity.DopplerFactor(D_start[reflected], velocity)
    doppler_after = Relativity.DopplerFactor(shard.D[reflected], velocity)
    assert tch.allclose(shard.E[reflected] * doppler_after, E_start[reflected] * doppler_before,
                        rtol=1e-8)
    assert tch.allclose(shard.nu[reflected].double() * doppler_after,
                        3.0e15 * doppler_before, rtol=1e-6)
    if U > 0.0:
        assert float((shard.E[reflected] - 1.0).abs().max()) > 1e-3

# A pair of the region with an optical depth below the gate value lets all
# packets through with no mark
def test_pair_below_the_gate_value():
    n_packets = 20000
    mesh, interface = _TwoCells(1, tau_gate=1.5 * TAU_REGION_CELL)
    dt = 10.0 / cst.c_light
    packets, _ = _PacketsToFace(mesh, 1, n_packets, dt)
    _, _, step, tables = _InterfaceStep(mesh, interface, packets, dt)
    shard = step.packets.shards[0]
    Kernel.Substep(tables[0].struct, shard, n_packets, 1234, 0)
    assert not bool(shard.diffusion_pending.any())
    assert bool((shard.idx == 1).all())
    # An interaction in the pair also gives no mark
    shard.tau_remaining = 1.0e-9
    Kernel.Substep(tables[0].struct, shard, n_packets, 1234, 1)
    assert not bool(shard.diffusion_pending.any())

# An interaction in a pair of the region sets the mark, and a packet with the
# mark keeps its position and its time
def test_interaction_in_the_region_sets_the_mark():
    n_packets = 40000
    mesh, interface = _TwoCells(1)
    dt = 10.0 / cst.c_light
    # All packets are in the shell that is the region, and each packet has
    # an interaction immediately
    packets = ShellPackets(mesh, n_packets, 1.5, float(n_packets), 3.0e15, dt)
    packets.tau_remaining = 1.0e-9
    sim, imc, step, tables = _InterfaceStep(mesh, interface, packets, dt)
    shard = step.packets.shards[0]
    assert bool((shard.idx == 1).all())
    Kernel.Substep(tables[0].struct, shard, n_packets, 1234, 0)
    # The kernel takes the absorbed energy along the path, so an interaction
    # does not end a packet, and each packet gets the mark
    marked = shard.diffusion_pending.clone()
    assert bool(marked.all()) and bool((shard.idx == 1).all())
    assert float(shard.t_remaining.min()) > 0.999 * dt
    # A packet with the mark does not move in a substep
    state = [tensor.clone() for tensor in (shard.X, shard.D, shard.E, shard.nu,
                                           shard.t_remaining, shard.idx)]
    Kernel.Substep(tables[0].struct, shard, n_packets, 1234, 1)
    for before, after in zip(state, (shard.X, shard.D, shard.E, shard.nu, shard.t_remaining,
                                     shard.idx)):
        assert tch.equal(before, after)
    # The loop of the kernel has no packet to move.  The compaction can
    # change the sequence of the packets
    assert imc.Propagate(sim, step, tables) <= imc.compact_every
    shard = step.packets.shards[0]
    assert step.packets.PendingCount() == int(marked.sum())
    assert tch.equal(tch.sort(state[0][marked][:, 0])[0],
                     tch.sort(shard.X[shard.diffusion_pending][:, 0])[0])
    assert float(shard.t_remaining[shard.diffusion_pending].min()) > 0.999 * dt
    step.packets.ClearPending()
    assert step.packets.PendingCount() == 0

def test_interface_needs_a_mesh_class_with_the_kernel_variant():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=10.0, phi_borders=np.linspace(0.0, np.pi, 3))
    region = tch.ones((mesh.n_cells, mesh.spectrum.n_bins), dtype=tch.bool, device=mesh.device)
    sim = rp.Sim(mesh)
    imc = rp.transport.IMC(n_packets={})
    step = imc.BeginStep(sim, 1.0e-3)
    with pytest.raises(TypeError, match="no interface to a diffusion region"):
        imc.BuildStepTables(mesh, step, DiffusionInterface(region, 10.0))
    with pytest.raises(TypeError, match="no interface to a diffusion region"):
        imc.RelocationGate(mesh, DiffusionInterface(region, 10.0))

def _HalfRegionSphere(n_cells=40, tau_inner=50.0, tau_outer=1.0, kappa_abs_fraction=0.0,
                      flow="static", t=None, r_outer=1.0):
    """
    A sphere whose inner half has the optical depth tau_inner in each cell,
    and whose outer half has tau_outer.
    """
    mesh, _ = GraySphere(n_cells=n_cells, r_outer=r_outer, kappa_scat=1.0, n_bins=20, flow=flow,
                         t=t)
    width = r_outer / n_cells
    tau = np.where(np.arange(n_cells) < n_cells // 2, tau_inner, tau_outer)[:, None]
    mesh.opacity.alpha_scat = np.tile((1.0 - kappa_abs_fraction) * tau / width, (1, 20))
    mesh.opacity.alpha_abs = np.tile(kappa_abs_fraction * tau / width, (1, 20))
    return mesh

# A closed static sphere with pure scattering, whose inner half is the
# diffusion region.  In equilibrium, the radiation energy density is uniform:
# the interface has no net flow of energy
def test_balance_of_the_interface():
    n_cells, n_packets, n_steps = 40, 200000, 30
    mesh = _HalfRegionSphere(n_cells)
    mesh.SetBorder("r_outer", "reflect")
    dt = 5.0 / cst.c_light
    sim = SimWithPackets(mesh, UniformPackets(mesh, n_packets, 1.0, 1.0e15, dt))
    hmc = rp.transport.HMC(rp.transport.IMC(n_packets={}), rp.transport.DDMC())
    J = tch.zeros(n_cells, dtype=tch.float64, device=mesh.device)
    for step in range(n_steps):
        hmc(sim, dt)
        mesh.Advance(dt)
        assert abs(sim.packets.EnergySum() - 1.0) < 1e-10
        if step >= n_steps // 3:
            J += (mesh.radiation.J_nu * mesh.spectrum.dnu[None, :]).sum(dim=1)
    assert bool(mesh.transport.diffusion_region[: n_cells // 2].all())
    assert not bool(mesh.transport.diffusion_region[n_cells // 2:].any())
    volume = mesh.geometry.volume
    inner = slice(0, n_cells // 2)
    outer = slice(n_cells // 2, n_cells)
    J_inner = float((J[inner] * volume[inner]).sum() / volume[inner].sum())
    J_outer = float((J[outer] * volume[outer]).sum() / volume[outer].sum())
    J_edge = float(J[n_cells // 2 - 2: n_cells // 2].mean() / J[outer].mean())
    print(f"energy density, region / other cells: {J_inner / J_outer:.4f}, the two cells at "
          f"the edge of the region / other cells: {J_edge:.4f}, rounds: "
          f"{sim.stats['n_hmc_rounds'] / n_steps:.1f} for each step")
    assert abs(J_inner / J_outer - 1.0) < 0.03
    assert abs(J_edge - 1.0) < 0.05

# The motion of a homologous mesh puts packets that are immediately outside
# of the region into cells of the region.  The fraction that the region takes
# agrees with the formula of the relocation gate
def test_relocation_gate():
    n_cells, n_packets = 40, 200000
    t = 10.0 * cst.day2s
    dt = 0.01 * t
    r_outer = 1.0e9 * t
    # In the time dt, the border of a cell moves through 0.2 of the width of
    # the cell.  With the optical depth 9 for each cell outside of the
    # region, that distance is as much as 1.8 mean free paths
    mesh = _HalfRegionSphere(n_cells, tau_inner=12.0, tau_outer=9.0, flow="homologous", t=t,
                             r_outer=r_outer)
    region = tch.zeros((n_cells, 20), dtype=tch.bool, device=mesh.device)
    region[: n_cells // 2] = True
    interface = DiffusionInterface(region, 10.0)
    edge_cell = n_cells // 2
    # The packets are in the first cell outside of the region, at positions
    # that the inner border of the cell passes in the time dt
    r_edge = float(mesh.geometry.r_inner[edge_cell])
    packets = Packets(n_packets, device=mesh.device)
    radius = r_edge * (1.0 + (dt / t) * (0.02 + 0.96 * tch.rand(n_packets, device=mesh.device,
                                                               dtype=tch.float64)))
    packets.X = Sampling.IsotropicDirections(n_packets, device=mesh.device) * radius[:, None]
    packets.D = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.nu = 1.0e15
    packets.E = 1.0
    packets.idx = edge_cell
    packets.tau_remaining = Sampling.SampleOpticalDepth(n_packets, device=mesh.device)
    sim = SimWithPackets(mesh, packets)
    mesh.Advance(dt)
    # The optical depths of the cells stay the same
    mesh.opacity.alpha_scat *= t / mesh.t
    tracker = tracking.TrackerFor(mesh)
    assert bool((tracker.Locate(mesh, packets.X)[0] == edge_cell - 1).all())
    imc = rp.transport.IMC(n_packets={})
    # The expected probability of each packet, from its state before the gate
    geometry = mesh.geometry
    X, D = packets.X.clone(), packets.D.clone()
    radial = X / radius[:, None]
    velocity = mesh.flow.VelocityAt(X, mesh.t)
    U = (velocity * radial).sum(dim=1) / cst.c_light
    mu_lab = (D * radial).sum(dim=1)
    mu_cmf = (mu_lab - U) / (1.0 - mu_lab * U)
    width_new = geometry.r_outer[edge_cell - 1] - geometry.r_inner[edge_cell - 1]
    coefficient = DensmoreCoefficient(width_new, mesh.opacity.alpha_abs[edge_cell - 1, 0],
                                      mesh.opacity.alpha_scat[edge_cell - 1, 0], 0.0)
    mean_free_path_old = 1.0 / mesh.opacity.alpha_scat[edge_cell, 0]
    n_meetings = ((radius - geometry.r_inner[edge_cell]).abs() / mean_free_path_old).clamp_min(
        1.0)
    assert float(n_meetings.max()) > 1.5
    probability = 1.0 - Interface.MissProbability(coefficient, mu_cmf.abs(), n_meetings)
    step = imc.BeginStep(sim, dt, relocation_gate=imc.RelocationGate(mesh, interface),
                         packet_fields=(DIFFUSION_PENDING,))
    shard = step.packets.shards[0]
    # BeginStep sets the marks to zero before the gate, so the marks are
    # those of the gate
    entered = shard.diffusion_pending
    n_entered = int(entered.sum())
    expected = float(probability.sum())
    deviation = (n_entered - expected) / math.sqrt(float((probability * (1.0 - probability)).sum()))
    print(f"entered: {n_entered}, expected: {expected:.0f}, deviation: {deviation:.2f} sigma")
    assert 0.1 < n_entered / n_packets < 0.9
    assert abs(deviation) < 4.0
    # A packet that entered is in the cell of the region at its position
    assert bool((shard.idx[entered] == edge_cell - 1).all())
    assert tch.equal(shard.X[entered], X[entered])
    # The other packets are in their old cell, immediately at its inner border
    reflected = ~entered
    assert bool((shard.idx[reflected] == edge_cell).all())
    radius_reflected = tch.linalg.vector_norm(shard.X[reflected], dim=1)
    r_face = float(geometry.r_inner[edge_cell])
    assert tch.allclose(radius_reflected, tch.full_like(radius_reflected, r_face * (1.0 + 1e-9)),
                        rtol=1e-12)
    assert bool((tracker.Locate(mesh, shard.X)[0] == shard.idx).all())
    # The gate moves a reflected packet along the radial direction.  The
    # comoving energy and frequency do not change in the frame of the gas at
    # the position of the packet before the gate
    mu_lab_after = (shard.D[reflected] * radial[reflected]).sum(dim=1)
    assert float(mu_lab_after.min()) > 0.0
    frame_factor = (1.0 - mu_lab[reflected] * U[reflected]) / (
        1.0 - mu_lab_after * U[reflected])
    assert tch.allclose(shard.E[reflected], frame_factor, rtol=1e-12)
    assert tch.allclose(shard.nu[reflected].double(), 1.0e15 * frame_factor, rtol=1e-6)
    assert float((shard.E[reflected] - 1.0).abs().max()) > 1e-3

def _CellCounts(sim, n_cells):
    return tch.bincount(sim.packets.shards[0].idx.long(), minlength=n_cells).double()

def _CountDeviations(count_a, count_b, n_min=200):
    """
    Difference of the packet counts of two runs in each cell, in units of
    its standard deviation, for the cells with n_min packets or more.
    """
    has_packets = (count_a + count_b) > n_min
    assert int(has_packets.sum()) >= 10
    return ((count_a - count_b) / tch.sqrt(count_a + count_b))[has_packets]

# Without a region, HMC is IMC
def test_hmc_without_a_region_agrees_with_imc():
    n_cells, n_packets = 40, 200000
    dt = 2.0 / cst.c_light

    def Run(make_operator):
        mesh, _ = GraySphere(n_cells=n_cells, kappa_scat=30.0)
        mesh.SetBorder("r_outer", "reflect")
        sim = SimWithPackets(mesh, ShellPackets(mesh, n_packets, 0.3, 1.0, 1e15, dt))
        operator = make_operator()
        for _ in range(4):
            operator(sim, dt)
            mesh.Advance(dt)
        return sim, mesh

    sim_imc, _ = Run(lambda: rp.transport.IMC(n_packets={}))
    sim_hmc, mesh = Run(lambda: rp.transport.HMC(
        rp.transport.IMC(n_packets={}), rp.transport.DDMC(), tau_ddmc=math.inf,
        tau_spatial=math.inf))
    assert not bool(mesh.transport.diffusion_region.any())
    assert sim_hmc.stats["n_ddmc_packets"] == 0 and sim_hmc.stats["n_diffusion_cells"] == 0
    deviation = _CountDeviations(_CellCounts(sim_imc, n_cells), _CellCounts(sim_hmc, n_cells))
    print(f"deviations: largest {float(deviation.abs().max()):.2f}, root mean square "
          f"{float(deviation.pow(2).mean().sqrt()):.2f}")
    assert float(deviation.abs().max()) < 5.0
    assert float(deviation.pow(2).mean().sqrt()) < 2.0

# With all pairs in the region, HMC is DDMC
def test_hmc_with_all_pairs_in_the_region_agrees_with_ddmc():
    n_cells, cell_width, alpha_scat, n_packets = 150, 2.0, 1.0e3, 300000
    dt, n_steps = 1.0e-6, 50

    def Run(make_operator):
        mesh, _ = GraySphere(n_cells=n_cells, r_outer=n_cells * cell_width,
                             kappa_scat=alpha_scat, density=1.0, T_gas=1.0e3, n_bins=100)
        sim = SimWithPackets(mesh, ShellPackets(mesh, n_packets, 2.5 * cell_width, 1.0e3,
                                                float(mesh.spectrum.nu[50]), dt))
        operator = make_operator()
        for _ in range(n_steps):
            operator(sim, dt)
            mesh.Advance(dt)
        return sim, mesh

    sim_ddmc, _ = Run(lambda: rp.transport.DDMC())
    sim_hmc, mesh = Run(lambda: rp.transport.HMC(rp.transport.IMC(n_packets={}),
                                                 rp.transport.DDMC()))
    assert bool(mesh.transport.diffusion_region.all())
    assert sim_hmc.stats["n_ddmc_packets"] == n_packets * n_steps
    assert sim_hmc.stats["n_ddmc_census"] == n_packets * n_steps
    assert sim_hmc.stats["n_imc_substeps"] == 0
    deviation = _CountDeviations(_CellCounts(sim_ddmc, n_cells), _CellCounts(sim_hmc, n_cells))
    print(f"deviations: largest {float(deviation.abs().max()):.2f}, root mean square "
          f"{float(deviation.pow(2).mean().sqrt()):.2f}")
    assert float(deviation.abs().max()) < 5.0
    assert float(deviation.pow(2).mean().sqrt()) < 2.0

# On a static mesh with a Fleck factor, the source energy is the sum of the
# escaped energy, the energy on the mesh, and the absorbed energy.  The cases
# are one packet pool on the device, a pool in shards, and a pool in host
# memory that goes to the device in batches
@pytest.mark.parametrize("n_shards, batch_size", [(1, 0), (3, 0), (1, 7919)],
                         ids=["one_pool", "shards", "batches"])
def test_energy_with_a_fleck_factor(n_shards, batch_size):
    n_cells, n_packets = 20, 100000
    mesh = _HalfRegionSphere(n_cells, tau_inner=20.0, tau_outer=1.0, kappa_abs_fraction=0.75)
    mesh.Require(fields.FLECK_FACTOR)
    mesh.gas.fleck_factor = np.linspace(0.2, 0.9, n_cells)
    E_emitted = 5.0
    dt = 0.5 / cst.c_light
    sim = SimWithPackets(mesh, UniformPackets(mesh, n_packets, E_emitted, 1e15, dt), n_shards,
                         batch_size)
    hmc = rp.transport.HMC(
        rp.transport.IMC(n_packets={}, batch_size=batch_size,
                         devices=[mesh.device] * n_shards if n_shards > 1 else None),
        rp.transport.DDMC())
    E_absorbed = 0.0
    for _ in range(5):
        hmc(sim, dt)
        mesh.Advance(dt)
        E_absorbed += float(mesh.radiation.E_absorbed.sum())
        balance = sim.packets.EnergySum() + sim.observer.E_escaped + E_absorbed
        assert abs(balance / E_emitted - 1.0) < 1e-9
    assert E_absorbed > 0.3 * E_emitted and sim.observer.E_escaped > 0.0
    assert sim.stats["n_ddmc_packets"] > 0 and sim.stats["n_imc_substeps"] > 0
    assert sim.stats["n_ddmc_face"] > 0
    assert sim.packets.n_shards == n_shards
    assert (sim.packets.shards[0].device.type == "cpu") == (batch_size > 0)
    assert sim.packets.PendingCount() == 0

def test_hmc_constructor_errors(caplog):
    imc = rp.transport.IMC(n_packets={})
    with pytest.raises(ValueError, match="tau_spatial must be tau_ddmc"):
        rp.transport.HMC(imc, rp.transport.DDMC(), tau_ddmc=5.0, tau_spatial=4.0)
    with pytest.raises(ValueError, match="tau_lump of the DDMC operator"):
        rp.transport.HMC(imc, rp.transport.DDMC(tau_lump=6.0), tau_ddmc=5.0, tau_spatial=10.0)
    with caplog.at_level("WARNING", logger="radpy"):
        rp.transport.HMC(imc, rp.transport.DDMC(), tau_ddmc=5.0, tau_spatial=6.0)
    assert "less than 1.5 * tau_ddmc" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="radpy"):
        rp.transport.HMC(imc, rp.transport.DDMC(), tau_ddmc=5.0, tau_spatial=10.0)
    assert caplog.text == ""
    # HMC takes these values from the IMC operator
    imc = rp.transport.IMC(n_packets={}, batch_size=1000, relativity=False)
    ddmc = rp.transport.DDMC()
    rp.transport.HMC(imc, ddmc)
    assert ddmc.batch_size == 1000 and ddmc.relativity is False

# The region policy of the operator, and the region field in a snapshot file
def test_region_policy_and_snapshot(tmp_path):
    n_cells = 40
    t = 10.0 * cst.day2s
    mesh = _HalfRegionSphere(n_cells, tau_inner=12.0, tau_outer=2.0, kappa_abs_fraction=0.5,
                             flow="homologous", t=t, r_outer=1.0e9 * t)
    imc = rp.transport.IMC(n_packets={})
    inner = tch.arange(n_cells, device=mesh.device) < n_cells // 2
    region = rp.transport.HMC(imc, rp.transport.DDMC()).Region(mesh)
    assert tch.equal(region, inner[:, None].expand(n_cells, 20))
    # The speed limit
    v_min = float(mesh.geometry.velocity_borders[10])
    region = rp.transport.HMC(imc, rp.transport.DDMC(), imc_v_min=v_min).Region(mesh)
    assert tch.equal(region.all(dim=1), tch.arange(n_cells, device=mesh.device) < 10)
    # The limit of the mean absorption optical depth: 6 in the inner half
    region = rp.transport.HMC(imc, rp.transport.DDMC(), tau_planck_min=5.0).Region(mesh)
    assert tch.equal(region.all(dim=1), inner)
    region = rp.transport.HMC(imc, rp.transport.DDMC(), tau_planck_min=7.0).Region(mesh)
    assert not bool(region.any())
    # The snapshot output accepts the bool field
    sim = SimWithPackets(mesh, UniformPackets(mesh, 1000, 1.0, 1e15, 1.0))
    rp.transport.HMC(imc, rp.transport.DDMC())(sim, 1.0)
    path = str(tmp_path / "snapshot.h5")
    snapshot = rp.output.Snapshot(path, groups=("gas",), fields=[fields.DIFFUSION_REGION])
    snapshot(mesh)
    stored = rp.output.ReadSnapshot(path)["transport/diffusion_region"]
    assert stored.shape == (1, n_cells, 20)
    assert np.array_equal(stored[0].astype(bool), mesh.transport.diffusion_region.cpu().numpy())

# With line_J_blue, a line whose bin is in the region of a cell gets J_nu of
# that bin
@needs_atomic_data
def test_J_blue_in_the_region():
    composition = rp.Composition(Z=[14, 26], A=[28, 56])
    n_cells, n_bins = 6, 12
    t = 10.0 * cst.day2s
    mesh = rp.mesh.Spherical1D(np.linspace(0.2, 1.0, n_cells + 1) * 1.0e9 * t,
                               flow="homologous", t=t)
    mesh.AttachSpectrum(rp.SpectrumGrid(3.0e14, 4.0e15, n_bins))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS, fields.N_E])
    mesh.gas.mass_fraction = np.full((n_cells, 2), 0.5)
    mesh.gas.density = np.geomspace(3.0e-12, 3.0e-14, n_cells)
    mesh.gas.T_gas = 1.0e4
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    rp.atomic.LTE(atomic_data)(mesh)
    rp.opacity.TotalOpacity([rp.opacity.BoundBound_Sobolev(atomic_data),
                             rp.opacity.ElectronScattering()])(mesh)
    rp.emission.InitialRadiation()(mesh)
    width = (mesh.geometry.r_outer - mesh.geometry.r_inner)[:, None]
    tau = (mesh.opacity.alpha_abs + mesh.opacity.alpha_scat) * width
    # A limit that puts a part of the pairs into the region
    tau_ddmc = float(tau.flatten().sort()[0][tau.numel() // 2])
    hmc = rp.transport.HMC(
        rp.transport.IMC(n_packets={"initial": 100000}, line_resonance=True, line_J_blue=True),
        rp.transport.DDMC(tau_lump=min(1.0, tau_ddmc)), tau_ddmc=tau_ddmc,
        tau_spatial=2.0 * tau_ddmc)
    sim = rp.Sim(mesh)
    hmc(sim, 0.01 * t)
    region = mesh.transport.diffusion_region
    assert 0.2 < float(region.double().mean()) < 0.8
    line_table = mesh.axes["lines"].coordinate
    line_bin = tch.repeat_interleave(tch.arange(n_bins, device=mesh.device),
                                     line_table.bin_line_start.diff())
    J_nu_of_line = mesh.radiation.J_nu[:, line_bin]
    in_region = region[:, line_bin]
    J_blue = mesh.radiation.J_blue
    assert tch.equal(J_blue[in_region], J_nu_of_line[in_region])
    # A resonance outside of the region has the estimate from the packets
    # that arrive at it
    assert bool((J_blue[~in_region] != J_nu_of_line[~in_region]).any())
    assert sim.stats["n_ddmc_packets"] > 0
