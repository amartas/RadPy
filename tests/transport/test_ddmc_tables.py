import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.transport import DensmoreCoefficient, Packets, SourceFraction
from radpy.transport.DDMC import GeometryFor, Kernel
from radpy.utils import Planck as plk
from tests.support import GraySphere, SimWithPackets, needs_library

# The tables and the kernel of the DDMC operator

pytestmark = needs_library

EXTRAPOLATION_DISTANCE = 0.7104
TAU_REGION = 5.0
TAU_LUMP = 1.0
N_CELLS, N_BINS = 4, 6
T_GAS = 1.0e4
FLECK_FACTOR = 0.3
# Optical depths of a cell in each bin.  Each cell has the same values:
# - the bins 0 and 1 are below the limit of the region
# - the bins 2 and 3 are in the region, with scattering
# - the bins 4 and 5 are in the region and in the lump
TAU_ABS = np.array([0.05, 0.05, 0.1, 0.1, 10.0, 30.0])
TAU_SCAT = np.array([0.15, 0.15, 20.0, 40.0, 0.0, 5.0])

def _Mesh(flow="static", r_inner=0.0, tau_abs_factor=1.0):
    """
    A mesh of four shells with the optical depths TAU_ABS and TAU_SCAT in
    each cell and a Kirchhoff emissivity.  The homologous mesh has the
    velocity 1e9 cm/s at its outer border.
    """
    t = 4.0e5 if flow == "homologous" else None
    r_outer = 1.0e9 * t if flow == "homologous" else 8.0
    r_borders = np.linspace(r_inner * r_outer, r_outer, N_CELLS + 1)
    mesh = rp.mesh.Spherical1D(r_borders, flow=flow, t=t)
    mesh.AttachSpectrum(rp.SpectrumGrid(1.0e14, 6.4e15, N_BINS))
    mesh.Require([fields.T_GAS, fields.FLECK_FACTOR, fields.ALPHA_ABS, fields.ALPHA_SCAT,
                  fields.EMISSIVITY])
    width = float(r_borders[1] - r_borders[0])
    mesh.gas.T_gas = T_GAS
    mesh.gas.fleck_factor = FLECK_FACTOR
    mesh.opacity.alpha_abs = np.tile(tau_abs_factor * TAU_ABS / width, (N_CELLS, 1))
    mesh.opacity.alpha_scat = np.tile(TAU_SCAT / width, (N_CELLS, 1))
    planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges, mesh.gas.T_gas)
    mesh.opacity.emissivity = mesh.opacity.alpha_abs * planck / mesh.spectrum.dnu[None, :]
    return mesh

def _Region(mesh):
    """
    The pairs with an optical depth of TAU_REGION or more, without the pair
    (3, 2).  The pair (2, 2) thus has a neighbor pair that is not in the
    region.
    """
    width = (mesh.geometry.r_outer - mesh.geometry.r_inner)[:, None]
    region = (mesh.opacity.alpha_abs + mesh.opacity.alpha_scat) * width >= TAU_REGION
    region[3, 2] = False
    return region

def _Tables(mesh, region=None, relativity=True):
    """The tables of one step for a mesh without packets."""
    sim = rp.Sim(mesh)
    ddmc = rp.transport.DDMC(relativity=relativity, tau_lump=TAU_LUMP)
    step = ddmc.BeginStep(sim, 1.0e-3)
    tables = ddmc.BuildTables(mesh, step, region=region)[0]
    return sim, ddmc, step, tables

def _DensmoreExpected(tau, albedo):
    if albedo <= 1e-12:
        return 2.0 / (1.5 * tau + 3.0 * EXTRAPOLATION_DISTANCE)
    root = math.sqrt(3.0 * albedo)
    eps = (4.0 / 3.0) * root / (1.0 + EXTRAPOLATION_DISTANCE * root)
    beta = 1.5 * albedo * tau ** 2 + math.sqrt(3.0 * albedo * tau ** 2
                                               + 2.25 * albedo ** 2 * tau ** 4)
    return 0.5 * eps * beta / (beta - 0.75 * eps * tau)

def test_densmore_coefficient():
    width = tch.tensor([2.0, 0.5, 3.0, 1.0, 7.0], dtype=tch.float64)
    alpha_abs = tch.tensor([0.5, 4.0, 0.0, 30.0, 2.0], dtype=tch.float64)
    alpha_scat = tch.tensor([3.0, 0.0, 9.0, 1.0, 0.1], dtype=tch.float64)
    zero = tch.zeros_like(width)
    tau = (alpha_abs + alpha_scat) * width
    # A Fleck factor of zero
    no_fleck = DensmoreCoefficient(width, alpha_abs, alpha_scat, zero)
    assert tch.allclose(no_fleck, 2.0 / (1.5 * tau + 3.0 * EXTRAPOLATION_DISTANCE), rtol=1e-14)
    # The general form goes to this value for a small Fleck factor.  The
    # difference decreases as the square root of the Fleck factor
    differences = [float((DensmoreCoefficient(width, alpha_abs, alpha_scat, zero + fleck_factor)
                          / no_fleck - 1.0).abs().max())
                   for fleck_factor in (1e-6, 1e-8, 1e-10)]
    assert differences[0] > differences[1] > differences[2] > 0.0
    assert differences[2] < 2e-4 and differences[1] / differences[2] < 12.0
    # The general form
    fleck_factor = tch.tensor([0.2, 1.0, 0.7, 0.05, 0.9], dtype=tch.float64)
    general = DensmoreCoefficient(width, alpha_abs, alpha_scat, fleck_factor)
    for i in range(width.numel()):
        albedo = float(fleck_factor[i] * alpha_abs[i] / (alpha_abs[i] + alpha_scat[i]))
        assert abs(float(general[i]) / _DensmoreExpected(float(tau[i]), albedo) - 1.0) < 1e-12
    # The function of the kernels
    for values in (zero, zero + 1e-10, fleck_factor):
        from_kernel = Kernel.DensmoreCoefficient(width, alpha_abs, alpha_scat, values,
                                                 EXTRAPOLATION_DISTANCE)
        from_python = DensmoreCoefficient(width, alpha_abs, alpha_scat, values)
        assert tch.allclose(from_kernel, from_python, rtol=1e-12)

def test_kirchhoff_emissivity_gives_the_planck_weights():
    mesh, _ = GraySphere(n_cells=5, kappa_abs=2.0, T_gas=8.0e3, n_bins=30)
    planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges, mesh.gas.T_gas)
    expected = planck / planck.sum(dim=1, keepdim=True)
    assert tch.allclose(SourceFraction(mesh), expected, rtol=1e-12)
    # A cell without a source function uses the Planck fractions
    mesh.opacity.emissivity[2] = 0.0
    planck_fraction = plk.PlanckFractionPerBin(mesh.spectrum.nu_edges, mesh.gas.T_gas)
    assert tch.allclose(SourceFraction(mesh)[2], planck_fraction[2], rtol=1e-12)

# The values of the tables against the formulas, in a loop for each pair
@pytest.mark.parametrize("flow", ["static", "homologous"])
def test_tables_agree_with_the_formulas(flow):
    mesh = _Mesh(flow=flow)
    region = _Region(mesh)
    _, _, _, kernel_tables = _Tables(mesh, region)
    tables = kernel_tables.region_tables
    r_borders = mesh.geometry.r_borders.cpu().numpy()
    width = float(r_borders[1] - r_borders[0])
    alpha_abs = mesh.opacity.alpha_abs.cpu().numpy()
    alpha_scat = mesh.opacity.alpha_scat.cpu().numpy()
    nu_edges = mesh.spectrum.nu_edges.cpu().numpy()
    in_region = region.cpu().numpy()
    planck_fraction = plk.PlanckFractionPerBin(mesh.spectrum.nu_edges,
                                               mesh.gas.T_gas).cpu().numpy()
    source_fraction = planck_fraction / planck_fraction.sum(axis=1, keepdims=True)
    assert np.allclose(tables.source_fraction.cpu().numpy(), source_fraction, rtol=1e-12)

    # Region and lump.  The emission of each cell is in the lump bins to
    # less than 99.9 percent, so the closed-cycle rule does not apply
    assert bool((tables.in_region == region).all())
    in_lump = in_region & (alpha_abs * width >= TAU_LUMP)
    assert bool((tables.in_lump.cpu().numpy() == in_lump).all())
    assert in_lump[:, 4:].all() and not in_lump[:, :4].any()

    drift = (1.0 / mesh.t if flow == "homologous" else 0.0) / cst.c_light
    leak = np.zeros((N_CELLS, N_BINS, 2))
    doppler = np.zeros((N_CELLS, N_BINS))
    for cell in range(N_CELLS):
        cubes_difference = r_borders[cell + 1] ** 3 - r_borders[cell] ** 3
        for bin_index in range(N_BINS):
            if not in_region[cell, bin_index]:
                continue
            tau = (alpha_abs[cell, bin_index] + alpha_scat[cell, bin_index]) * width
            albedo = FLECK_FACTOR * alpha_abs[cell, bin_index] * width / tau
            for face, neighbor in ((0, cell - 1), (1, cell + 1)):
                area_over_volume = 3.0 * r_borders[cell + face] ** 2 / cubes_difference
                if 0 <= neighbor < N_CELLS and in_region[neighbor, bin_index]:
                    tau_neighbor = (alpha_abs[neighbor, bin_index]
                                    + alpha_scat[neighbor, bin_index]) * width
                    leak[cell, bin_index, face] = ((2.0 / 3.0) * area_over_volume
                                                   / (tau + tau_neighbor))
                elif neighbor >= 0:
                    # A neighbor pair that is not in the region, or the open
                    # outer border.  The center has no face area
                    leak[cell, bin_index, face] = (0.5 * area_over_volume
                                                   * _DensmoreExpected(tau, albedo))
            if bin_index > 0:
                h_nu_over_kT = cst.h_planck * nu_edges[bin_index] / (cst.kB * T_GAS)
                edge_density = (15.0 / math.pi ** 4) * h_nu_over_kT ** 4 / math.expm1(h_nu_over_kT)
                doppler[cell, bin_index] = min(
                    edge_density * drift / planck_fraction[cell, bin_index],
                    drift / math.log(nu_edges[bin_index + 1] / nu_edges[bin_index]))
    assert np.allclose(tables.leak.cpu().numpy(), leak, rtol=1e-12, atol=0.0)
    assert np.allclose(tables.doppler.cpu().numpy(), doppler, rtol=1e-12, atol=0.0)
    # The table has the two leak forms: the pair (1, 2) has a neighbor pair
    # in the region, and the pair (2, 2) has a neighbor pair outside of it
    assert leak[1, 2, 1] > 0.0 and leak[2, 2, 1] > 0.0

    # Absorption and emission, and the values of the lump
    source_alpha_abs = source_fraction * alpha_abs
    source_mean_alpha_abs = source_alpha_abs.sum(axis=1)
    emission_fraction = source_alpha_abs / source_mean_alpha_abs[:, None]
    assert np.allclose(tables.emission_fraction.cpu().numpy(), emission_fraction, rtol=1e-12)
    lump_source = (source_fraction * in_lump).sum(axis=1)
    lump_alpha = (source_alpha_abs * in_lump).sum(axis=1) / lump_source
    lump_emission_fraction = (source_alpha_abs * in_lump).sum(axis=1) / source_mean_alpha_abs
    lump_leak = (source_fraction[:, :, None] * leak * in_lump[:, :, None]).sum(axis=1) / (
        lump_source[:, None])
    is_lump_edge = in_lump.copy()
    is_lump_edge[:, 1:] &= ~in_lump[:, :-1]
    lump_doppler = np.zeros(N_CELLS)
    for cell in range(N_CELLS):
        for bin_index in range(N_BINS):
            if is_lump_edge[cell, bin_index]:
                h_nu_over_kT = cst.h_planck * nu_edges[bin_index] / (cst.kB * T_GAS)
                edge_density = (15.0 / math.pi ** 4) * h_nu_over_kT ** 4 / math.expm1(h_nu_over_kT)
                lump_doppler[cell] += (source_fraction[cell, bin_index] * edge_density * drift
                                       / planck_fraction[cell, bin_index]) / lump_source[cell]
    assert np.allclose(tables.lump_alpha.cpu().numpy(), lump_alpha, rtol=1e-12)
    assert np.allclose(tables.lump_emission_fraction.cpu().numpy(), lump_emission_fraction,
                       rtol=1e-12)
    assert np.allclose(tables.lump_leak.cpu().numpy(), lump_leak, rtol=1e-12)
    assert np.allclose(tables.lump_doppler.cpu().numpy(), lump_doppler, rtol=1e-12, atol=0.0)

    # The rows of the kernel: a pair in the lump has the values of the lump
    rates = tables.rates.cpu().numpy().astype(np.float64)
    rate_leak = np.where(in_lump[:, :, None], lump_leak[:, None, :], leak)
    rate_doppler = np.where(in_lump, lump_doppler[:, None], doppler)
    rate_emission_fraction = np.where(in_lump, lump_emission_fraction[:, None],
                                      emission_fraction)
    rate_alpha = np.where(in_lump, lump_alpha[:, None], alpha_abs)
    assert np.allclose(rates[:, :, :2], rate_leak, rtol=1e-6, atol=0.0)
    assert np.allclose(rates[:, :, 2], rate_doppler, rtol=1e-6, atol=0.0)
    assert np.allclose(rates[:, :, 3],
                       (1.0 - rate_emission_fraction) * (1.0 - FLECK_FACTOR) * rate_alpha,
                       rtol=1e-5, atol=0.0)
    assert np.allclose(rates[:, :, 4], rate_alpha, rtol=1e-6)
    assert np.allclose(rates[:, :, 5], FLECK_FACTOR * rate_alpha, rtol=1e-6)

    # Each distribution has the total of its weights
    lump_weights = source_fraction * in_lump
    assert np.allclose(tables.lump_leak_cumulative[:, :, -1].cpu().numpy(),
                       (lump_weights[:, :, None] * leak).sum(axis=1), rtol=1e-12)
    assert np.allclose(tables.lump_doppler_cumulative[:, -1].cpu().numpy(),
                       lump_doppler * lump_source, rtol=1e-12, atol=0.0)
    assert np.allclose(tables.lump_scatter_cumulative[:, -1].cpu().numpy(),
                       (source_alpha_abs * ~in_lump).sum(axis=1), rtol=1e-12)
    assert np.allclose(tables.lump_weight.sum(dim=1).cpu().numpy(), 1.0, rtol=1e-12)
    for cumulative in (tables.lump_leak_cumulative, tables.lump_doppler_cumulative,
                       tables.lump_scatter_cumulative):
        assert bool((cumulative.diff(dim=-1) >= 0.0).all())

def test_closed_cycle_rule():
    # With a larger absorption in the lump bins, 99.9 percent or more of the
    # emission of each cell is in pairs of the region.  All pairs of the
    # region are then in the lump
    mesh = _Mesh()
    mesh.opacity.alpha_abs[:, 4:] *= 1.0e4
    planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges, mesh.gas.T_gas)
    mesh.opacity.emissivity = mesh.opacity.alpha_abs * planck / mesh.spectrum.dnu[None, :]
    region = _Region(mesh)
    _, _, _, kernel_tables = _Tables(mesh, region)
    emission = mesh.opacity.emissivity * mesh.spectrum.dnu[None, :]
    assert float(((emission * region).sum(dim=1) / emission.sum(dim=1)).min()) >= 0.999
    assert bool((kernel_tables.region_tables.in_lump == region).all())
    # A call without a region has all pairs in the region, so all pairs are
    # in the lump
    _, _, _, kernel_tables = _Tables(_Mesh())
    assert bool(kernel_tables.region_tables.in_region.all())
    assert bool(kernel_tables.region_tables.in_lump.all())

def test_border_conditions_of_the_leak():
    # The center of a full sphere has no face area, and an open outer border
    # has the border form of the leak
    mesh = _Mesh()
    _, _, _, kernel_tables = _Tables(mesh, _Region(mesh))
    tables = kernel_tables.region_tables
    assert float(tables.leak[0, :, 0].abs().max()) == 0.0
    assert float(tables.leak[3, 3, 1]) > 0.0
    leak_open = tables.leak[3, :, 1].clone()
    # A border that reflects has a leak of zero
    mesh = _Mesh()
    mesh.SetBorder("r_outer", "reflect")
    _, _, _, kernel_tables = _Tables(mesh, _Region(mesh))
    assert float(kernel_tables.region_tables.leak[3, :, 1].abs().max()) == 0.0
    # A border that absorbs has the leak of an open border
    mesh = _Mesh()
    mesh.SetBorder("r_outer", "absorb")
    _, _, _, kernel_tables = _Tables(mesh, _Region(mesh))
    assert tch.equal(kernel_tables.region_tables.leak[3, :, 1], leak_open)
    # The inner border of a hollow sphere
    for condition, has_leak in (("reflect", False), ("absorb", True)):
        mesh = _Mesh(r_inner=0.2)
        mesh.SetBorder("r_inner", condition)
        _, _, _, kernel_tables = _Tables(mesh, _Region(mesh))
        assert bool(kernel_tables.region_tables.leak[0, 3, 0] > 0.0) == has_leak

def _ComovingPackets(mesh, cells, bins, E=2.0, t_remaining=1.0e-3):
    n_packets = len(cells)
    packets = Packets(n_packets, device=mesh.device)
    packets.idx = tch.as_tensor(cells, device=mesh.device)
    packets.nu = mesh.spectrum.nu[tch.as_tensor(bins, device=mesh.device)]
    packets.E = E
    packets.t_remaining = tch.as_tensor(t_remaining, device=mesh.device).expand(n_packets)
    return packets

def _EventUniform(rates, event):
    """
    A uniform random number that selects an event of a packet with the rate
    row `rates`: "face_0", "face_1", "doppler", or "scatter".
    """
    leak_0, leak_1, doppler, scatter = (float(value) for value in rates[:4])
    total = leak_0 + leak_1 + doppler + scatter
    lower = {"face_0": 0.0, "face_1": leak_0, "doppler": leak_0 + leak_1,
             "scatter": leak_0 + leak_1 + doppler}[event]
    size = {"face_0": leak_0, "face_1": leak_1, "doppler": doppler, "scatter": scatter}[event]
    assert size > 0.0
    return (lower + 0.5 * size) / total

# One substep with supplied random numbers: each kind of event
def test_substep_events():
    mesh = _Mesh(flow="homologous")
    region = _Region(mesh)
    _, _, step, kernel_tables = _Tables(mesh, region)
    tables = kernel_tables.region_tables
    rates = tables.rates.cpu().numpy().astype(np.float64)
    nu_edges = mesh.spectrum.nu_edges.cpu().numpy()
    # (cell, bin, event) of each packet
    cases = [
        (1, 2, "face_1"),   # 0: a leak into a neighbor pair of the region
        (2, 2, "face_1"),   # 1: a leak out of the region
        (1, 3, "doppler"),  # 2: a Doppler shift into a pair of the region
        (1, 2, "doppler"),  # 3: a Doppler shift out of the region
        (1, 2, "scatter"),  # 4: an effective scattering
        (1, 4, "face_1"),   # 5: a leak of a lump packet
        (1, 5, "scatter"),  # 6: an effective scattering of a lump packet
        (1, 4, "doppler"),  # 7: a Doppler shift of a lump packet
        (1, 3, None),       # 8: no event in the time of the packet
        (3, 3, "face_1"),   # 9: a leak across the open border
    ]
    n_packets = len(cases)
    cells = [case[0] for case in cases]
    bins = [case[1] for case in cases]
    # The kernel reads the random numbers in 32 bits.  The time to the event
    # of each packet is -ln(u_time) / (c * sum of the rates)
    u_time = float(np.float32(0.9))
    rate_total = np.array([rates[cell, bin_index, :4].sum() for cell, bin_index, _ in cases])
    dt_event = -math.log(u_time) / (cst.c_light * rate_total)
    assert dt_event.max() < 0.5 * mesh.t
    # The packet 8 has less time than the time to its event
    t_start = np.where([case[2] is None for case in cases], 0.5 * dt_event, 2.0 * dt_event)
    dt_substep = np.minimum(dt_event, t_start)
    E_start = 2.0
    packets = _ComovingPackets(mesh, cells, bins, E=E_start, t_remaining=t_start)
    exits = Kernel.Exits(n_packets, mesh.device)
    supplied_random = tch.full((Kernel.N_SUBSTEP_STREAMS, n_packets), 0.5, dtype=tch.float64,
                               device=mesh.device)
    supplied_random[0] = u_time
    for i, (cell, bin_index, event) in enumerate(cases):
        if event is not None:
            supplied_random[1, i] = _EventUniform(rates[cell, bin_index], event)
    u_scatter_lump, u_scatter_pair, u_doppler_edge, u_in_bin, u_leak_bin = 0.3, 0.7, 0.5, 0.4, 0.6
    for stream, value in ((2, u_scatter_lump), (3, u_scatter_pair), (4, u_doppler_edge),
                          (5, u_in_bin), (6, u_leak_bin)):
        supplied_random[stream] = value
    Kernel.Substep(kernel_tables.struct, packets, exits, n_packets, 0, 0, supplied_random)
    idx = packets.idx.cpu().numpy()
    nu = packets.nu.cpu().numpy().astype(np.float64)
    E = packets.E.cpu().numpy()
    t_remaining = packets.t_remaining.cpu().numpy().astype(np.float64)
    exit_kind = exits.exit_kind.cpu().numpy()
    exit_face = exits.exit_face.cpu().numpy()

    def Bin(frequency):
        return int(np.searchsorted(nu_edges, frequency) - 1)

    # Time, absorption, and expansion loss of each packet
    alpha_deposit = np.array([rates[cell, bin_index, 5] for cell, bin_index, _ in cases])
    path = cst.c_light * dt_substep
    E_deposit = E_start * (1.0 - np.exp(-alpha_deposit * path))
    E_expected = (E_start - E_deposit) * (1.0 - dt_substep / mesh.t)
    assert np.allclose(t_remaining, t_start - dt_substep, rtol=2e-5, atol=1e-6 * t_start.max())
    assert np.allclose(E, E_expected, rtol=2e-5)
    assert E_deposit.min() > 0.0
    E_absorbed = kernel_tables.tallies.E_absorbed.cpu().numpy()
    for cell in range(N_CELLS):
        expected = sum(E_deposit[i] for i in range(n_packets) if cells[i] == cell)
        assert math.isclose(E_absorbed[cell], expected, rel_tol=2e-5, abs_tol=1e-12)
    # The path length estimators.  A lump packet adds to the tally of the lump
    path_effective = (1.0 - np.exp(-alpha_deposit * path)) / alpha_deposit
    J_nu = kernel_tables.tallies.J_nu.cpu().numpy()
    J_lump = kernel_tables.J_lump_tally.cpu().numpy()
    in_lump = tables.in_lump.cpu().numpy()
    J_nu_expected, J_lump_expected = np.zeros_like(J_nu), np.zeros_like(J_lump)
    for i, (cell, bin_index, _) in enumerate(cases):
        if in_lump[cell, bin_index]:
            J_lump_expected[cell] += E_start * path_effective[i]
        else:
            J_nu_expected[cell, bin_index] += E_start * path_effective[i]
    assert np.allclose(J_nu, J_nu_expected, rtol=2e-5)
    assert np.allclose(J_lump, J_lump_expected, rtol=2e-5)
    # The function SpreadLump divides the tally of a lump between its bins
    kernel_tables.SpreadLump()
    J_nu_spread = kernel_tables.tallies.J_nu.cpu().numpy()
    assert np.allclose(J_nu_spread.sum(axis=1), J_nu_expected.sum(axis=1) + J_lump_expected,
                       rtol=2e-5)
    assert np.allclose(J_nu_spread[:, :4], J_nu_expected[:, :4], rtol=2e-5)
    assert float(kernel_tables.J_lump_tally.abs().max()) == 0.0

    # 0: a leak into a neighbor pair of the region
    assert idx[0] == 2 and exit_kind[0] == Kernel.EXIT_NONE and Bin(nu[0]) == 2
    # 1: a leak out of the region
    assert idx[1] == 3 and exit_kind[1] == Kernel.EXIT_FACE and exit_face[1] == 1
    # 2 and 3: the frequency is immediately below the lower edge of the bin
    for i, bin_index in ((2, 3), (3, 2)):
        relative_width = (nu_edges[bin_index] - nu_edges[bin_index - 1]) / nu_edges[bin_index]
        expected = nu_edges[bin_index] * (1.0 - max(1e-3 * relative_width, 3e-7))
        assert math.isclose(nu[i], expected, rel_tol=1e-6)
        assert Bin(nu[i]) == bin_index - 1 and idx[i] == 1
    assert exit_kind[2] == Kernel.EXIT_NONE and exit_kind[3] == Kernel.EXIT_DOPPLER
    # 4: the new bin is a sample of the emission table of the cell without
    # the bin of the packet
    emission = np.diff(step.emission_table.cumulative[1].cpu().numpy(), prepend=0.0)
    emission[2] = 0.0
    new_bin = int(np.searchsorted(np.cumsum(emission), u_scatter_pair * emission.sum()))
    assert new_bin != 2
    assert math.isclose(nu[4], nu_edges[new_bin] + u_in_bin * (nu_edges[new_bin + 1]
                                                                - nu_edges[new_bin]),
                        rel_tol=1e-6)
    assert exit_kind[4] == (Kernel.EXIT_NONE if region[1, new_bin] else Kernel.EXIT_SCATTER)
    # 5: a lump packet gets its bin at the leak, and the test of the
    # destination pair uses this bin
    leak_cumulative = tables.lump_leak_cumulative[1, 1].cpu().numpy()
    leak_bin = int(np.searchsorted(leak_cumulative, u_leak_bin * leak_cumulative[-1]))
    assert leak_bin in (4, 5)
    position_in_bin = 1e-5 + u_in_bin * (1.0 - 2e-5)
    assert math.isclose(nu[5], nu_edges[leak_bin] + position_in_bin
                        * (nu_edges[leak_bin + 1] - nu_edges[leak_bin]), rel_tol=1e-6)
    assert idx[5] == 2 and exit_kind[5] == Kernel.EXIT_NONE
    # 6: a lump packet leaves the lump
    scatter_cumulative = tables.lump_scatter_cumulative[1].cpu().numpy()
    scatter_bin = int(np.searchsorted(scatter_cumulative,
                                      u_scatter_lump * scatter_cumulative[-1]))
    assert scatter_bin < 4
    assert math.isclose(nu[6], nu_edges[scatter_bin] + u_in_bin
                        * (nu_edges[scatter_bin + 1] - nu_edges[scatter_bin]), rel_tol=1e-6)
    assert exit_kind[6] == (Kernel.EXIT_NONE if region[1, scatter_bin]
                            else Kernel.EXIT_SCATTER)
    # 7: the lump ends at the lower edge of the bin 4
    relative_width = (nu_edges[4] - nu_edges[3]) / nu_edges[4]
    assert math.isclose(nu[7], nu_edges[4] * (1.0 - max(1e-3 * relative_width, 3e-7)),
                        rel_tol=1e-6)
    assert exit_kind[7] == Kernel.EXIT_NONE
    # 8: the packet is at the end of its time in its pair
    assert idx[8] == 1 and Bin(nu[8]) == 3 and exit_kind[8] == Kernel.EXIT_NONE
    assert abs(t_remaining[8]) < 1e-6 * t_start[8]
    # 9: the packet keeps its cell for the exit transform
    assert idx[9] == 3 and exit_kind[9] == Kernel.EXIT_ESCAPE and exit_face[9] == 1

    # A second substep does not move a packet that has an exit kind
    state = (packets.idx.clone(), packets.nu.clone(), packets.E.clone(),
             packets.t_remaining.clone())
    has_exit = exits.exit_kind[:n_packets] != Kernel.EXIT_NONE
    Kernel.Substep(kernel_tables.struct, packets, exits, n_packets, 0, 1, supplied_random)
    for before, after in zip(state, (packets.idx, packets.nu, packets.E, packets.t_remaining)):
        assert tch.equal(before[has_exit], after[has_exit])

def test_absorbing_border_removes_the_packet():
    mesh = _Mesh()
    mesh.SetBorder("r_outer", "absorb")
    _, _, _, kernel_tables = _Tables(mesh, _Region(mesh))
    rates = kernel_tables.region_tables.rates.cpu().numpy().astype(np.float64)
    packets = _ComovingPackets(mesh, [3], [3], E=2.0, t_remaining=1.0)
    exits = Kernel.Exits(1, mesh.device)
    supplied_random = tch.full((Kernel.N_SUBSTEP_STREAMS, 1), 0.5, dtype=tch.float64,
                               device=mesh.device)
    supplied_random[1, 0] = _EventUniform(rates[3, 3], "face_1")
    Kernel.Substep(kernel_tables.struct, packets, exits, 1, 0, 0, supplied_random)
    assert int(packets.idx[0]) == -1 and int(exits.exit_kind[0]) == Kernel.EXIT_ABSORBED
    assert float(packets.t_remaining[0]) == 0.0
    # The border tally has the energy of the packet after the absorption on
    # its path
    assert math.isclose(float(kernel_tables.tallies.E_border[1]), float(packets.E[0]),
                        rel_tol=1e-12)
    assert 0.0 < float(packets.E[0]) < 2.0

# A packet in a pair that is not in the region leaves the pass
def test_stray_packet_leaves_the_pass():
    mesh = _Mesh()
    region = _Region(mesh)
    n_packets, dt = 50, 1.0e-3
    packets = _ComovingPackets(mesh, [1] * n_packets, [0] * n_packets, t_remaining=dt)
    packets.X[:, 0] = 3.0
    packets.D[:, 2] = 1.0
    sim = SimWithPackets(mesh, packets)
    ddmc = rp.transport.DDMC(tau_lump=TAU_LUMP)
    step = ddmc.BeginStep(sim, dt)
    tables = ddmc.BuildTables(mesh, step, region=region)
    # The split does not take a packet in a pair that is not in the region
    assert ddmc.Split(step, tables)[0].n == 0
    moved = step.packets.shards[0]
    step.packets.shards[0] = moved.Slice(0, 0)
    returned, census, counters = ddmc.Pass(sim, step, tables, [moved])
    assert counters["n_stray"] == n_packets
    assert counters["n_substeps"] <= ddmc.compact_every
    assert returned[0].n == n_packets and census[0].n == 0
    # The packet has a new position in its cell, and it keeps its time,
    # its energy, and its bin
    radius = tch.linalg.vector_norm(returned[0].X, dim=1)
    assert bool(((radius > 2.0) & (radius < 4.0)).all())
    assert float(radius.std()) > 0.1
    assert bool((returned[0].idx == 1).all())
    assert tch.allclose(returned[0].t_remaining, tch.full_like(returned[0].t_remaining, dt))
    assert tch.allclose(returned[0].E, tch.full_like(returned[0].E, 2.0))
    nu_edges = mesh.spectrum.nu_edges
    assert bool(((returned[0].nu > nu_edges[0]) & (returned[0].nu < nu_edges[1])).all())

def test_geometry_registry_error():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=10.0, phi_borders=np.linspace(0.0, np.pi, 3))
    with pytest.raises(TypeError, match="Spherical1D"):
        GeometryFor(mesh)
    with pytest.raises(TypeError, match="no geometry module for the mesh class Spherical2D"):
        rp.transport.DDMC()(rp.Sim(mesh), 1.0e-3)

def test_gamma_ray_source_error():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=10.0)
    mesh.DefineSource(rp.emission.SourceSpec("decay", spectrum=rp.SpectrumGrid(1e19, 1e21, 4),
                                             particle="gamma"))
    sim = rp.Sim(mesh)
    with pytest.raises(ValueError, match="no gamma-ray transport"):
        rp.transport.DDMC(n_packets={"decay": 10})(sim, 1.0e-3)
    # The error comes before the operator changes the Sim container
    assert not sim.Has("packets")
