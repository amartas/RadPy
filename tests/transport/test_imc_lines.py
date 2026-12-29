import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.transport.IMC import (Kernel, Packets, CatPackets, EmissionTable, SelectionIndex,
                                 RESONANCE_LINE, tracking)
from radpy.transport.IMC.Lines import BLOCK_SIZE
from radpy.utils import Relativity, Sampling
from tests.support import needs_library, needs_atomic_data, AtomicDataPath, GraySphere

# Tests of these parts of the IMC operator:
# - line resonances
# - downbranching
# - the J_blue estimator
#
# The tests compare the line tables with their definitions, and the samples
# and the tallies of the kernel with the analytic values

pytestmark = [needs_library, needs_atomic_data]

def _LineDepth(mesh):
    """
    (n_cells, n_lines) Sobolev optical depth of each line from the fields of
    the mesh, with torch in 64 bits.
    """
    table = mesh.axes["lines"].coordinate
    level_density = mesh.opacity.level_number_density.to(tch.float64)
    n_lower = level_density[:, table.line_lower_level.long()]
    n_upper = level_density[:, table.upper_level[table.line_upper.long()]]
    weight_ratio = table.line_lower_weight / table.upper_weight[table.line_upper.long()]
    # The stimulated emission comes from the number density of the upper
    # level
    net_density = (n_lower - n_upper * weight_ratio[None, :]).clamp_min(0.0)
    kappa = table.line_cross_section / table.line_nu
    return net_density * kappa[None, :] * cst.c_light * mesh.t

def _EscapeProbability(tau):
    return tch.where(tau > 1e-6, -tch.expm1(-tau.clamp(max=700.0)) / tau.clamp_min(1e-300),
                     1.0 - 0.5 * tau)

def _ResonanceMask(mesh, tables):
    """(n_cells, n_lines) True for each line that the tables have as a resonance."""
    n_resonances = tables.n_resonances
    row = tch.repeat_interleave(tch.arange(mesh.n_cells, device=mesh.device),
                                tables.resonance_row_start.diff())
    mask = tch.zeros((mesh.n_cells, tables.constants.n_lines), device=mesh.device,
                     dtype=tch.bool)
    mask[row, tables.resonance_line[:n_resonances].long()] = True
    return mask, row

def _SiliconIronMesh(line_epsilon, n_cells=3, n_bins=6):
    """
    A homologous shell of silicon and iron in LTE with its opacity fields.
    The frequency grid has few bins, so a bin has thousands of lines.
    """
    composition = rp.Composition(Z=[14, 26], A=[28, 56])
    t = 10.0 * cst.day2s
    mesh = rp.mesh.Spherical1D(np.linspace(0.2, 1.0, n_cells + 1) * 1.0e9 * t,
                               flow="homologous", t=t)
    mesh.AttachSpectrum(rp.SpectrumGrid(3.0e14, 4.0e15, n_bins))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS, fields.N_E])
    mesh.gas.mass_fraction = np.full((n_cells, 2), 0.5)
    mesh.gas.density = 1.0e-13
    mesh.gas.T_gas = np.linspace(8.0e3, 1.4e4, n_cells)
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    rp.atomic.LTE(atomic_data)(mesh)
    opacity = rp.opacity.TotalOpacity([
        rp.opacity.BoundBound_Sobolev(atomic_data, line_epsilon=line_epsilon),
        rp.opacity.ElectronScattering()])
    opacity(mesh)
    return mesh

# Rest wavelength of Lyman beta [Angstrom].  Its upper level (n = 3) has two
# lines: Lyman beta and H alpha
LYMAN_BETA_A = 1025.72
V_OUTER = 1.0e8

def _HydrogenSphere(line_epsilon, tau_lyman_beta):
    """
    A homologous sphere of hydrogen in which all atoms are in the ground
    level, with the number density that gives Lyman beta the Sobolev optical
    depth `tau_lyman_beta` in each cell.  The test writes that number density
    to the field of the level number densities.

    Returns
    -------
    mesh : Spherical1D
    line_table : LineTable
    lyman_beta : int
        Index of Lyman beta in the line table.
    """
    composition = rp.Composition(
        Z=[1], A=[1], atomic_weight=[cst.standard_atomic_mass[1] / cst.amu2g])
    t = 1.0e6
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, V_OUTER * t, 5), flow="homologous", t=t)
    mesh.AttachSpectrum(rp.SpectrumGrid(3.0e14, 3.25e15, 240))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS, fields.N_E])
    mesh.gas.mass_fraction = 1.0
    mesh.gas.density = 1.0e-15
    mesh.gas.T_gas = 6.0e3
    mesh.gas.n_e = 1.0e2
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    rp.atomic.LTE(atomic_data)(mesh)
    opacity = rp.opacity.TotalOpacity([rp.opacity.BoundBound_Sobolev(
        atomic_data, line_epsilon=line_epsilon)])
    opacity(mesh)
    line_table = mesh.axes["lines"].coordinate
    wavelength_A = cst.c_light / line_table.line_nu / cst.AA2cm
    lyman_beta = int((wavelength_A - LYMAN_BETA_A).abs().argmin())
    assert abs(float(wavelength_A[lyman_beta]) - LYMAN_BETA_A) < 0.1
    nu = float(line_table.line_nu[lyman_beta])
    kappa = float(line_table.line_cross_section[lyman_beta]) / nu
    # No atom is in an upper level, so the lines have no stimulated emission
    level_density = tch.zeros_like(mesh.opacity.level_number_density)
    level_density[:, int(line_table.line_lower_level[lyman_beta])] = (
        tau_lyman_beta / (kappa * cst.c_light * t))
    mesh.opacity.level_number_density = level_density
    return mesh, line_table, lyman_beta

def _StepFromCenter(mesh):
    """
    Length of the time step of _RunFromCenter [s]: 20 times the time that
    light needs for the radius of the sphere.
    """
    return 20.0 * float(mesh.geometry.r_borders[-1]) / cst.c_light

def _RunFromCenter(mesh, nu, n_packets, **imc_options):
    """
    Move packets from the center of the sphere until they escape, and return
    the escaped packets on the host.  The packets have the frequency `nu`
    (one number, or one number for each packet) and the total energy 1 erg.
    """
    r_outer = float(mesh.geometry.r_borders[-1])
    packets = Packets(n_packets, device=mesh.device)
    D = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.X = D * (1e-6 * r_outer)
    packets.D = D
    packets.nu = nu
    packets.E = 1.0 / n_packets
    packets.idx = 0
    packets.tau_remaining = Sampling.SampleOpticalDepth(n_packets, device=mesh.device)
    dt = _StepFromCenter(mesh)
    packets.t_remaining = dt
    # The pool has the shards or the host storage of the IMC options
    pool = rp.transport.PacketPool(
        imc_options.get("devices") or [mesh.device],
        storage_device="cpu" if imc_options.get("batch_size", 0) > 0 else None)
    pool.Append(packets)
    sim = rp.Sim(mesh)
    sim.Attach("packets", pool)
    sim.Attach("observer", rp.transport.Observer(mesh.spectrum, keep_packets=True))
    imc = rp.transport.IMC(n_packets={}, **imc_options)
    imc(sim, dt)
    assert sim.packets.n == 0
    return sim, CatPackets(sim.observer.packets)

def _MovesAlongRadius(packets):
    """(N,) True for each packet whose direction is along its radius vector."""
    radial = tch.nn.functional.normalize(packets.X, dim=1)
    return tch.linalg.vector_norm(tch.linalg.cross(radial, packets.D), dim=1) < 1e-6

def _EnergyCaughtByLine(mesh, line, dt):
    """
    (n_cells,) energy that the line `line` takes from the radiation that
    arrives at it in the time dt, from the field radiation.J_blue [erg].

    In the Sobolev approximation, each atom in the lower level of a line
    absorbs the radiation that arrives at the line at the rate
    B_lu J_blue beta, where beta = (1 - exp(-tau)) / tau is the escape
    probability (Castor 1970).  With the frequency integral of the
    absorption coefficient of the line, chi = tau nu / (c t), the energy for
    a unit of volume and time is 4 pi chi beta J_blue.  This is the rate
    that a solver of the level populations computes from J_blue.
    """
    line_table = mesh.axes["lines"].coordinate
    tau = _LineDepth(mesh)[:, line]
    chi = tau * line_table.line_nu[line] / (cst.c_light * mesh.t)
    return (4.0 * math.pi * chi * _EscapeProbability(tau) * mesh.radiation.J_blue[:, line]
            * mesh.geometry.volume * dt)

def test_selection_index_has_blocks_of_one_segment():
    item_start = tch.tensor([0, 0, 5, 5, 105, 2105, 2105, 2106])
    index = SelectionIndex(item_start)
    n_segments = int(item_start.numel()) - 1
    n_items = int(item_start[-1])
    # The blocks have all items, in sequence, with BLOCK_SIZE items or fewer
    assert int(index.block_start[0]) == 0 and int(index.block_start[-1]) == n_items
    block_size = index.block_start.diff()
    assert int(block_size.min()) >= 1 and int(block_size.max()) <= BLOCK_SIZE
    super_size = index.super_start.diff()
    assert int(index.super_start[-1]) == index.n_blocks
    assert int(super_size.min()) >= 1 and int(super_size.max()) <= BLOCK_SIZE
    assert int(index.segment_start[-1]) == index.n_super
    # The super-blocks of a segment have the items of that segment, and no others
    for segment in range(n_segments):
        super_first = int(index.segment_start[segment])
        super_last = int(index.segment_start[segment + 1])
        if super_first == super_last:
            assert int(item_start[segment]) == int(item_start[segment + 1])
            continue
        block_first = int(index.super_start[super_first])
        block_last = int(index.super_start[super_last])
        assert int(index.block_start[block_first]) == int(item_start[segment])
        assert int(index.block_start[block_last]) == int(item_start[segment + 1])

def test_line_tables_agree_with_the_fields():
    resonance_tau_min = 0.3
    mesh = _SiliconIronMesh("collisional")
    imc = rp.transport.IMC(n_packets={}, line_resonance=True,
                           line_resonance_tau_min=resonance_tau_min, line_downbranching=True)
    imc.Prepare(mesh)
    tables = imc.BuildLineTables(mesh)
    line_table = mesh.axes["lines"].coordinate
    n_cells, n_resonances = mesh.n_cells, tables.n_resonances
    c_t = cst.c_light * mesh.t
    tau = _LineDepth(mesh)
    epsilon = mesh.opacity.line_epsilon[:, line_table.line_upper.long()]

    # The resonances are the lines with tau >= resonance_tau_min.  The
    # tables use 32 bits, so a line very near to the limit can be on the
    # other side
    is_resonance, row = _ResonanceMask(mesh, tables)
    near_limit = (tau / resonance_tau_min - 1.0).abs() < 1e-5
    assert bool(((is_resonance == (tau >= resonance_tau_min)) | near_limit).all())
    n_lines_in_cells = n_cells * line_table.n_lines
    assert 1000 < n_resonances < n_lines_in_cells - 1000
    line = tables.resonance_line[:n_resonances].long()
    # The resonances of a cell are in the sequence of their rest frequency
    assert bool(((line.diff() > 0) | (row.diff() > 0)).all())
    assert tch.equal(tables.resonance_nu[:n_resonances], line_table.line_nu[line])
    assert bool((tables.resonance_nu[:n_resonances].diff() >= 0)[row.diff() == 0].all())
    assert tch.allclose(tables.resonance_chi[:n_resonances].double(),
                        tau[row, line] * line_table.line_nu[line] / c_t, rtol=1e-5, atol=0.0)
    assert tch.allclose(tables.resonance_epsilon[:n_resonances].double(), epsilon[row, line],
                        rtol=1e-6, atol=0.0)

    # The opacity for the transport is the opacity of the other processes
    # plus the expansion opacity of the lines that are not resonances
    term = -tch.expm1(-tau.clamp(max=700.0)) * line_table.line_nu[None, :]
    not_resonance = (~is_resonance).to(tch.float64)
    line_bin = tch.bucketize(line_table.line_nu, mesh.spectrum.nu_edges) - 1
    normalization = c_t * mesh.spectrum.dnu[None, :]

    def BinSum(line_values):
        return tch.zeros_like(mesh.opacity.alpha_abs).index_add_(
            1, line_bin, line_values) / normalization

    opacity = mesh.opacity
    for transport, total, line_part, fraction in (
            (tables.alpha_abs, opacity.alpha_abs, opacity.alpha_abs_line, epsilon),
            (tables.alpha_scat, opacity.alpha_scat, opacity.alpha_scat_line, 1.0 - epsilon)):
        expected = (total - line_part).clamp_min(0.0) + BinSum(term * fraction * not_resonance)
        assert tch.allclose(transport, expected, rtol=1e-5, atol=0.0)
        # With the resonances, it is the opacity field
        resonance_part = BinSum(term * fraction * is_resonance.to(tch.float64))
        assert tch.allclose(transport + resonance_part, total, rtol=1e-5, atol=0.0)
        assert float(resonance_part.max()) > 0.0
    assert float((opacity.alpha_scat - opacity.alpha_scat_line).min()) > 0.0

    # The weight sums of the two line selections
    constants = tables.constants

    def BlockSums(item_weight, index):
        cumulative = tch.cat([tch.zeros((n_cells, 1), device=mesh.device, dtype=tch.float64),
                              tch.cumsum(item_weight, dim=1)], dim=1)
        block = cumulative[:, index.block_start[1:]] - cumulative[:, index.block_start[:-1]]
        super_item_start = index.block_start[index.super_start]
        return block, cumulative[:, super_item_start[1:]] - cumulative[:, super_item_start[:-1]]

    branch = line_table.upper_lines.long()
    emission_weight = ((line_table.line_A * line_table.line_nu)[None, :]
                       * _EscapeProbability(tau))[:, branch]
    for (block_weight, super_weight), item_weight, index in (
            (tables.scatter_weights, term * (1.0 - epsilon) * not_resonance,
             constants.scatter_index),
            (tables.emission_weights, emission_weight, constants.emission_index)):
        block_expected, super_expected = BlockSums(item_weight, index)
        scale = float(block_expected.max())
        assert scale > 0.0
        assert tch.allclose(block_weight.double(), block_expected, rtol=1e-4,
                            atol=1e-12 * scale)
        assert tch.allclose(super_weight.double(), super_expected, rtol=1e-4,
                            atol=1e-12 * scale)
    # A bin of this grid has more lines than one super-block can hold
    assert int(line_table.bin_line_start.diff().max()) > BLOCK_SIZE ** 2

# The stimulated emission of a line comes from the number density of its
# upper level, so the tables are correct for populations that are not in
# LTE.  A line with an inverted population has no optical depth and is not a
# resonance
def test_line_tables_use_the_density_of_the_upper_level():
    resonance_tau_min = 0.3
    mesh = _SiliconIronMesh(1.0)
    line_table = mesh.axes["lines"].coordinate
    # Number densities far from LTE: each level gets a factor between 0.01
    # and 100
    level_density = mesh.opacity.level_number_density.to(tch.float64)
    level_index = tch.arange(level_density.shape[1], device=mesh.device, dtype=tch.float64)
    mesh.opacity.level_number_density = (level_density * 10.0 ** (
        2.0 * tch.sin(0.37 * level_index))[None, :]).to(tch.float32)
    imc = rp.transport.IMC(n_packets={}, line_resonance=True,
                           line_resonance_tau_min=resonance_tau_min)
    imc.Prepare(mesh)
    tables = imc.BuildLineTables(mesh)
    c_t = cst.c_light * mesh.t
    tau = _LineDepth(mesh)
    level_density = mesh.opacity.level_number_density.to(tch.float64)
    n_lower = level_density[:, line_table.line_lower_level.long()]
    n_upper = level_density[:, line_table.upper_level[line_table.line_upper.long()]]
    weight_ratio = (line_table.line_lower_weight
                    / line_table.upper_weight[line_table.line_upper.long()])
    is_inverted = n_lower < n_upper * weight_ratio[None, :]
    # The tables subtract the two number densities in 32 bits, so the error
    # of an optical depth is in proportion to the optical depth without the
    # stimulated emission
    tau_without_stimulated = (n_lower * (line_table.line_cross_section / line_table.line_nu)
                              * c_t)
    tolerance = 1e-5 * tau + 4e-7 * tau_without_stimulated
    is_resonance, row = _ResonanceMask(mesh, tables)
    near_limit = (tau - resonance_tau_min).abs() <= tolerance + 1e-5 * resonance_tau_min
    assert bool(((is_resonance == (tau >= resonance_tau_min)) | near_limit).all())
    assert int(is_inverted.sum()) > 1000
    # Some of the inverted lines are strong without the stimulated emission
    assert int((is_inverted & (tau_without_stimulated >= resonance_tau_min)).sum()) > 10
    assert not bool((is_resonance & is_inverted).any())
    assert tables.n_resonances > 1000
    line = tables.resonance_line[:tables.n_resonances].long()
    table_tau = (tables.resonance_chi[:tables.n_resonances].double() * c_t
                 / line_table.line_nu[line])
    assert bool(((table_tau - tau[row, line]).abs() <= tolerance[row, line]).all())
    # The stimulated emission changes many of these optical depths
    assert float((tau[row, line] / tau_without_stimulated[row, line]).min()) < 0.5

# Each packet scatters in one bin of one cell.  The line that scatters a
# packet has a probability in proportion to the scattering part of its
# expansion opacity, and no resonance scatters a packet in a bin.  The upper
# level of that line then emits the packet in the branch j with the
# probability A_j nu_j beta_j / sum_k (A_k nu_k beta_k).  The kernel records
# the line that emits a packet, when it is not the line that scatters the
# packet, in the packet field resonance_line.  The number of packets for each
# line agrees with the product of the two probabilities
def test_downbranching_selects_lines_with_their_weights():
    resonance_tau_min = 0.3
    n_packets = 2000000
    cell = 1
    mesh = _SiliconIronMesh("collisional")
    imc = rp.transport.IMC(n_packets={}, line_resonance=True,
                           line_resonance_tau_min=resonance_tau_min, line_downbranching=True)
    imc.Prepare(mesh)
    line_tables = imc.BuildLineTables(mesh)
    dt = 1.0e3
    kernel_tables = imc.BuildKernelTables(mesh, mesh.device, dt, EmissionTable(mesh), False,
                                          line_tables)
    line_table = mesh.axes["lines"].coordinate
    spectrum = mesh.spectrum
    bin_index = int(line_table.bin_line_start.diff().argmax())

    # Packets in the cell, with comoving frequencies in the bin.  A very
    # small optical depth to the next interaction makes each packet
    # interact at its position
    device = mesh.device
    packets = Packets(n_packets, device=device)
    packets.Require(RESONANCE_LINE)
    cells = tch.full((n_packets,), cell, device=device, dtype=tch.long)
    X = tracking.TrackerFor(mesh).SamplePosition(mesh, cells)
    D = Sampling.IsotropicDirections(n_packets, device=device)
    velocity = mesh.flow.VelocityAt(X, mesh.t)
    nu_low, nu_high = (float(spectrum.nu_edges[bin_index]),
                       float(spectrum.nu_edges[bin_index + 1]))
    nu_cmf = nu_low + (nu_high - nu_low) * (0.1 + 0.8 * tch.rand(n_packets, device=device,
                                                                   dtype=tch.float64))
    doppler = Relativity.DopplerFactor(D, velocity)
    packets.X = X
    packets.D = D
    packets.nu = nu_cmf / doppler
    packets.E = 1.0
    packets.idx = cell
    packets.tau_remaining = 1e-10
    packets.t_remaining = dt
    nu_cmf = packets.nu.double() * doppler
    random = tch.rand((Kernel.N_RANDOM_STREAMS_DOWNBRANCHING, n_packets), device=device,
                      dtype=tch.float64)
    # The stream 0 selects a scattering
    random[0] = 0.0
    Kernel.Substep(kernel_tables.struct, packets, n_packets, 0, 0,
                   supplied_random=random.contiguous())
    tch.cuda.synchronize()

    # Each packet interacted at its position
    assert float((packets.X - X).abs().max()) < 1e-9 * float(mesh.geometry.r_borders[-1])
    assert float((packets.D - D).abs().max(dim=1).values.min()) > 0.0
    line_emitting = packets.resonance_line.long()
    emitted = line_emitting >= 0
    velocity = mesh.flow.VelocityAt(packets.X, mesh.t)
    doppler_in = Relativity.DopplerFactor(D, velocity)
    doppler_out = Relativity.DopplerFactor(packets.D, velocity)
    nu_cmf_out = packets.nu.double() * doppler_out
    # A packet that leaves in a different line has the rest frequency of
    # that line, and all other packets keep their comoving frequency
    assert tch.allclose(nu_cmf_out[emitted], line_table.line_nu[line_emitting[emitted]],
                        rtol=3e-7, atol=0.0)
    assert tch.allclose(nu_cmf_out[~emitted], nu_cmf[~emitted], rtol=3e-7, atol=0.0)
    # The comoving energy of a packet does not change
    assert tch.allclose(packets.E * doppler_out, doppler_in, rtol=1e-12, atol=0.0)

    # The probabilities from the fields of the mesh
    tau = _LineDepth(mesh)[cell]
    epsilon = mesh.opacity.line_epsilon[cell, line_table.line_upper.long()]
    is_resonance = _ResonanceMask(mesh, line_tables)[0][cell]
    upper = line_table.line_upper.long()
    in_bin = tch.zeros_like(is_resonance)
    in_bin[int(line_table.bin_line_start[bin_index]):
           int(line_table.bin_line_start[bin_index + 1])] = True
    scatter_weight = (-tch.expm1(-tau.clamp(max=700.0)) * line_table.line_nu * (1.0 - epsilon)
                      * (in_bin & ~is_resonance).to(tch.float64))
    assert bool((in_bin & is_resonance).any()) and bool((in_bin & ~is_resonance).any())
    alpha_scat_lines = float(scatter_weight.sum()) / (
        cst.c_light * mesh.t * float(spectrum.dnu[bin_index]))
    line_fraction = alpha_scat_lines / float(line_tables.alpha_scat[cell, bin_index])
    assert 0.05 < line_fraction < 0.95
    scatter_probability = scatter_weight / scatter_weight.sum()
    branch_weight = line_table.line_A * line_table.line_nu * _EscapeProbability(tau)
    n_upper = line_table.n_upper
    upper_branch_weight = tch.zeros(n_upper, device=device, dtype=tch.float64).index_add_(
        0, upper, branch_weight)
    upper_scatter_probability = tch.zeros(n_upper, device=device,
                                          dtype=tch.float64).index_add_(
        0, upper, scatter_probability)
    # A packet leaves in the line m when a different line of the same upper
    # level scatters it and the upper level emits in m
    expected = (line_fraction * (upper_scatter_probability[upper] - scatter_probability)
                * branch_weight / upper_branch_weight[upper]) * n_packets
    observed = tch.bincount(line_emitting[emitted], minlength=line_table.n_lines).double()
    n_same_frequency = float((~emitted).sum())
    n_same_frequency_expected = n_packets - float(expected.sum())

    # Chi-square test with these classes:
    # - one class for each line with 50 or more packets
    # - one class for all other lines
    # - one class for the packets that keep their frequency
    single = expected >= 50.0
    observed_classes = tch.cat([observed[single], observed[~single].sum()[None],
                                tch.tensor([n_same_frequency], device=device,
                                           dtype=tch.float64)])
    expected_classes = tch.cat([expected[single], expected[~single].sum()[None],
                                tch.tensor([n_same_frequency_expected], device=device,
                                           dtype=tch.float64)])
    n_classes = int(expected_classes.numel())
    chi_square = float(((observed_classes - expected_classes) ** 2 / expected_classes).sum())
    degrees_of_freedom = n_classes - 1
    print(f"{n_classes} classes, chi-square {chi_square:.1f} for {degrees_of_freedom} "
          f"degrees of freedom, {int(emitted.sum())} packets in a different line, "
          f"line fraction {line_fraction:.3f}")
    assert n_classes > 100
    assert float(emitted.sum()) > 0.05 * n_packets
    # The chi-square distribution has the mean n and the variance 2 n
    assert abs(chi_square - degrees_of_freedom) < 6.0 * math.sqrt(2.0 * degrees_of_freedom)

# Packets from the center of the sphere arrive at the Lyman beta resonance
# with the optical depth tau.  The fraction 1 - exp(-tau) interacts.  The
# upper level emits in Lyman beta or in H alpha with the probabilities
# A nu beta / sum (A nu beta).  The lower level of H alpha has no atoms, so
# the escape probability of H alpha is one
def test_resonance_emits_in_the_branches_of_its_upper_level():
    tau_lyman_beta = 3.0
    n_packets = 400000
    mesh, line_table, lyman_beta = _HydrogenSphere(0.0, tau_lyman_beta)
    upper = int(line_table.line_upper[lyman_beta])
    branches = line_table.upper_lines[int(line_table.upper_line_start[upper]):
                                      int(line_table.upper_line_start[upper + 1])].long()
    assert branches.numel() == 2
    h_alpha = int(branches[branches != lyman_beta])
    tau = _LineDepth(mesh)[0]
    assert float(tau[lyman_beta]) == pytest.approx(tau_lyman_beta, rel=1e-6)
    assert float(tau[h_alpha]) == 0.0
    branch_weight = (line_table.line_A * line_table.line_nu * _EscapeProbability(tau))[branches]
    branch_probability = branch_weight / branch_weight.sum()
    probability_h_alpha = float(branch_probability[branches == h_alpha])
    assert 0.1 < probability_h_alpha < 0.9
    interaction_probability = -math.expm1(-tau_lyman_beta)

    nu_lyman_beta = float(line_table.line_nu[lyman_beta])
    nu_h_alpha = float(line_table.line_nu[h_alpha])
    # The comoving frequency is the rest frequency at 0.3 of the outer radius
    nu_start = nu_lyman_beta * (1.0 + 0.3 * V_OUTER / cst.c_light)
    sim, escaped = _RunFromCenter(mesh, nu_start, n_packets, line_resonance=True,
                                  line_downbranching=True)
    assert escaped.n == n_packets
    nu = escaped.nu.double()
    in_h_alpha = (nu / nu_h_alpha - 1.0).abs() < 0.01
    in_lyman_beta = (nu / nu_lyman_beta - 1.0).abs() < 0.01
    assert bool((in_h_alpha | in_lyman_beta).all())
    not_scattered = in_lyman_beta & _MovesAlongRadius(escaped)
    fraction_h_alpha = float(in_h_alpha.sum()) / n_packets
    fraction_lyman_beta = float((in_lyman_beta & ~not_scattered).sum()) / n_packets
    fraction_not_scattered = float(not_scattered.sum()) / n_packets
    print(f"H alpha {fraction_h_alpha:.4f} "
          f"(expected {interaction_probability * probability_h_alpha:.4f}), Lyman beta "
          f"{fraction_lyman_beta:.4f} "
          f"(expected {interaction_probability * (1.0 - probability_h_alpha):.4f}), "
          f"no interaction {fraction_not_scattered:.4f} "
          f"(expected {1.0 - interaction_probability:.4f})")
    # Five standard deviations of a fraction of 0.5 are 0.004
    assert fraction_h_alpha == pytest.approx(interaction_probability * probability_h_alpha,
                                             abs=0.004)
    assert fraction_lyman_beta == pytest.approx(
        interaction_probability * (1.0 - probability_h_alpha), abs=0.004)
    assert fraction_not_scattered == pytest.approx(1.0 - interaction_probability, abs=0.004)
    # A packet does not interact again with the resonance that it crossed or
    # that emitted it
    assert set(escaped.resonance_line.unique().tolist()) == {lyman_beta, h_alpha}
    assert bool((escaped.resonance_line[in_h_alpha] == h_alpha).all())

# The line transport gives the same result for a packet pool in shards and
# for a pool in host memory that goes to the device in batches
@pytest.mark.parametrize("pool_options", [dict(n_shards=3), dict(batch_size=7919)],
                         ids=["shards", "batches"])
def test_line_transport_with_shards_and_batches(pool_options):
    tau_lyman_beta = 3.0
    n_packets = 200000
    mesh, line_table, lyman_beta = _HydrogenSphere(0.0, tau_lyman_beta)
    upper = int(line_table.line_upper[lyman_beta])
    branches = line_table.upper_lines[int(line_table.upper_line_start[upper]):
                                      int(line_table.upper_line_start[upper + 1])].long()
    h_alpha = int(branches[branches != lyman_beta])
    tau = _LineDepth(mesh)[0]
    branch_weight = (line_table.line_A * line_table.line_nu * _EscapeProbability(tau))[branches]
    probability_h_alpha = float((branch_weight / branch_weight.sum())[branches == h_alpha])
    nu_lyman_beta = float(line_table.line_nu[lyman_beta])
    nu_start = nu_lyman_beta * (1.0 + 0.3 * V_OUTER / cst.c_light)
    imc_options = dict(line_resonance=True, line_downbranching=True)
    if "n_shards" in pool_options:
        imc_options["devices"] = [mesh.device] * pool_options["n_shards"]
    else:
        imc_options["batch_size"] = pool_options["batch_size"]
    sim, escaped = _RunFromCenter(mesh, nu_start, n_packets, **imc_options)
    assert escaped.n == n_packets
    in_h_alpha = (escaped.nu.double() / float(line_table.line_nu[h_alpha]) - 1.0).abs() < 0.01
    assert float(in_h_alpha.sum()) / n_packets == pytest.approx(
        -math.expm1(-tau_lyman_beta) * probability_h_alpha, abs=0.006)
    assert bool((escaped.resonance_line[in_h_alpha] == h_alpha).all())

# Without the downbranching, a packet that scatters at a resonance keeps its
# comoving frequency
def test_resonance_without_downbranching_keeps_the_frequency():
    mesh, line_table, lyman_beta = _HydrogenSphere(0.0, 3.0)
    nu_lyman_beta = float(line_table.line_nu[lyman_beta])
    nu_start = nu_lyman_beta * (1.0 + 0.3 * V_OUTER / cst.c_light)
    n_packets = 200000
    sim, escaped = _RunFromCenter(mesh, nu_start, n_packets, line_resonance=True)
    assert bool(((escaped.nu.double() / nu_lyman_beta - 1.0).abs() < 0.01).all())
    fraction_scattered = float((~_MovesAlongRadius(escaped)).sum()) / n_packets
    assert fraction_scattered == pytest.approx(-math.expm1(-3.0), abs=0.006)

# A resonance with the absorption fraction epsilon in a gas with the Fleck
# factor f.  With p = 1 - exp(-tau), a packet with the energy E gives the
# energy E epsilon f p to the gas.  The energy of the packets that scatter is
# E p (1 - epsilon), and the energy of the packets that the gas absorbs and
# emits again in the step is E p epsilon (1 - f).  The kernel takes the
# energy for the gas from each packet, so the packets interact with the
# probability (1 - w) p / (1 - w p), where w = epsilon f
def test_resonance_with_the_fleck_factor():
    tau_lyman_beta, epsilon, fleck_factor = 1.2, 0.4, 0.6
    n_packets = 400000
    mesh, line_table, lyman_beta = _HydrogenSphere(epsilon, tau_lyman_beta)
    assert float(mesh.opacity.line_epsilon.min()) == epsilon
    mesh.Require(fields.FLECK_FACTOR)
    mesh.gas.fleck_factor = fleck_factor
    # The gas emits in one bin that has no lines of hydrogen near it, so a
    # packet that the gas emits leaves the sphere
    spectrum = mesh.spectrum
    emission_bin = int(spectrum.FindBin(tch.tensor(1.5e15, device=mesh.device)))
    emissivity = tch.zeros_like(mesh.opacity.emissivity)
    emissivity[:, emission_bin] = 1.0
    mesh.opacity.emissivity = emissivity
    nu_lyman_beta = float(line_table.line_nu[lyman_beta])
    nu_start = nu_lyman_beta * (1.0 + 0.3 * V_OUTER / cst.c_light)
    sim, escaped = _RunFromCenter(mesh, nu_start, n_packets, line_resonance=True)
    assert escaped.n == n_packets

    p = -math.expm1(-tau_lyman_beta)
    w = epsilon * fleck_factor
    interaction_probability = (1.0 - w) * p / (1.0 - w * p)
    scatter_probability = (1.0 - epsilon) / (1.0 - w)
    nu = escaped.nu.double()
    emitted_by_gas = ((nu > 0.99 * float(spectrum.nu_edges[emission_bin]))
                      & (nu < 1.01 * float(spectrum.nu_edges[emission_bin + 1])))
    in_lyman_beta = (nu / nu_lyman_beta - 1.0).abs() < 0.01
    assert bool((emitted_by_gas | in_lyman_beta).all())
    not_scattered = in_lyman_beta & _MovesAlongRadius(escaped)
    fraction_emitted = float(emitted_by_gas.sum()) / n_packets
    fraction_scattered = float((in_lyman_beta & ~not_scattered).sum()) / n_packets
    fraction_not_scattered = float(not_scattered.sum()) / n_packets
    E_absorbed = float(mesh.radiation.E_absorbed.sum())
    print(f"emitted by the gas {fraction_emitted:.4f}, scattered {fraction_scattered:.4f}, "
          f"no interaction {fraction_not_scattered:.4f}, absorbed energy {E_absorbed:.4f}")
    assert fraction_emitted == pytest.approx(
        interaction_probability * (1.0 - scatter_probability), abs=0.004)
    assert fraction_scattered == pytest.approx(interaction_probability * scatter_probability,
                                               abs=0.004)
    assert fraction_not_scattered == pytest.approx(1.0 - interaction_probability, abs=0.004)
    # The velocities are 0.003 c or less, so the lab frame energies and the
    # comoving energies agree to this accuracy
    assert E_absorbed == pytest.approx(epsilon * fleck_factor * p, rel=0.01)
    assert sim.observer.E_escaped == pytest.approx(1.0 - epsilon * fleck_factor * p, rel=0.01)
    # The energies of the three results are those of an interaction without
    # the Fleck factor in the packet energy: E p (1 - epsilon) scatters
    E_scattered = float(escaped.E[in_lyman_beta & ~not_scattered].sum())
    assert E_scattered == pytest.approx(p * (1.0 - epsilon), rel=0.02)
    E_emitted = float(escaped.E[emitted_by_gas].sum())
    assert E_emitted == pytest.approx(p * epsilon * (1.0 - fleck_factor), rel=0.03)

# The compaction of the packet table moves the resonance of a packet with
# the packet
def test_compaction_moves_the_resonance_line_with_its_packet():
    n_packets = 10000
    packets = Packets(n_packets)
    packets.Require(RESONANCE_LINE)
    label = tch.arange(n_packets, device=packets.device)
    packets.resonance_line = label.to(tch.int32)
    packets.E = label.double()
    packets.idx = 0
    packets.t_remaining = tch.where(tch.rand(n_packets, device=packets.device) < 0.5,
                                    1.0, 0.0).to(tch.float32)
    n_live = Kernel.Compact(packets, n_packets, 1e-9)
    assert 0 < n_live < n_packets
    assert bool((packets.t_remaining[:n_live] > 0.0).all())
    assert tch.equal(packets.resonance_line.double(), packets.E)

def test_line_transport_needs_the_fields_of_the_line_opacity():
    mesh, _ = GraySphere(kappa_scat=1.0, flow="homologous", t=1.0e5)
    sim = rp.Sim(mesh)
    with pytest.raises(ValueError, match="bound-bound opacity"):
        rp.transport.IMC(n_packets={}, line_downbranching=True)(sim, 1.0)

def test_line_resonance_needs_the_flow_velocity():
    mesh, _, _ = _HydrogenSphere(0.0, 1.0)
    sim = rp.Sim(mesh)
    with pytest.raises(ValueError, match="relativity"):
        rp.transport.IMC(n_packets={}, relativity=False, line_resonance=True)(sim, 1.0)
    with pytest.raises(ValueError, match="line_resonance_tau_min"):
        rp.transport.IMC(n_packets={}, line_resonance=True, line_resonance_tau_min=0.0)

# Packets from the center of the sphere arrive at the Lyman beta resonance of
# one cell.  Each packet arrives one time: a packet that the line scatters
# leaves with the rest frequency of the line in the comoving frame, and the
# expansion then moves its comoving frequency away from the line.  J_blue of
# the line in that cell is thus the radiation of the source, for each optical
# depth of the line.
#
# With the Sobolev escape probability, J_blue gives the energy that the line
# catches, which must be the fraction 1 - exp(-tau) of the energy of the
# source.  The transport gives the same energy in a different way: it is the
# energy of the packets that the line scatters (line_epsilon = 0), or the
# energy that the gas absorbs (line_epsilon = 1 with a Fleck factor of 1)
@pytest.mark.parametrize("tau_lyman_beta, line_epsilon",
                         [(0.2, 0.0), (1.2, 0.0), (5.0, 0.0), (1.2, 1.0)],
                         ids=["thin", "scatters", "thick", "absorbs"])
def test_J_blue_gives_the_energy_that_a_line_catches(tau_lyman_beta, line_epsilon):
    n_packets = 400000
    radius_fraction = 0.3
    mesh, line_table, lyman_beta = _HydrogenSphere(line_epsilon, tau_lyman_beta)
    if line_epsilon > 0.0:
        mesh.Require(fields.FLECK_FACTOR)
        mesh.gas.fleck_factor = 1.0
    nu_lyman_beta = float(line_table.line_nu[lyman_beta])
    # The comoving frequency is the rest frequency at this part of the outer radius
    nu_start = nu_lyman_beta * (1.0 + radius_fraction * V_OUTER / cst.c_light)
    sim, escaped = _RunFromCenter(mesh, nu_start, n_packets, line_resonance=True,
                                  line_J_blue=True)
    assert escaped.n == n_packets
    dt = _StepFromCenter(mesh)
    r_borders = mesh.geometry.r_borders
    cell = int(tch.searchsorted(r_borders, radius_fraction * r_borders[-1])) - 1
    assert 0 < cell < mesh.n_cells - 1

    # A packet with the energy E adds E c t / nu to the tally of the
    # resonance, because its comoving frequency changes at the rate
    # nu / (c t) along its path.  The source has an energy of 1 erg.  The
    # velocities are 0.003 c or less, so the Doppler factors change the
    # result by less than the tolerance
    J_blue = mesh.radiation.J_blue
    J_blue_expected = (cst.c_light * mesh.t / nu_lyman_beta) / (
        4.0 * math.pi * dt * float(mesh.geometry.volume[cell]))
    assert float(J_blue[cell, lyman_beta]) == pytest.approx(J_blue_expected, rel=0.01)
    # No packet arrived at a different resonance.  All other lines of
    # hydrogen in the frequency grid are in bins without radiation
    J_blue_others = J_blue.clone()
    J_blue_others[cell, lyman_beta] = 0.0
    assert float(J_blue_others.abs().max()) == 0.0

    interaction_probability = -math.expm1(-tau_lyman_beta)
    E_caught = float(_EnergyCaughtByLine(mesh, lyman_beta, dt).sum())
    not_caught = _MovesAlongRadius(escaped)
    E_caught_transport = 1.0 - float(escaped.E[not_caught].sum())
    E_absorbed = float(mesh.radiation.E_absorbed.sum())
    print(f"energy that the line catches: {E_caught:.5f} from J_blue, "
          f"{E_caught_transport:.5f} from the packets, {interaction_probability:.5f} "
          f"expected.  Energy that the gas absorbs: {E_absorbed:.5f}")
    assert E_caught == pytest.approx(interaction_probability, rel=0.01)
    # Five standard deviations of a fraction of 0.5 are 0.004
    assert E_caught_transport == pytest.approx(E_caught, abs=0.004)
    if line_epsilon > 0.0:
        assert E_absorbed == pytest.approx(E_caught, rel=0.01)
    else:
        assert E_absorbed == 0.0

# Parts of the outer radius between which the packets of the next test
# arrive at the Lyman beta resonance
RADIUS_FRACTION_MIN = 0.05
RADIUS_FRACTION_MAX = 0.95

# A source at the center with a flat spectrum.  A packet arrives at the Lyman
# beta resonance at a radius in proportion to its frequency minus the rest
# frequency of the line, so the packets arrive at the resonance at radii
# with a uniform distribution.  The line does not change the radiation that
# arrives at it at a larger radius, because that radiation has a different
# frequency.  J_blue is thus the mean intensity of a point source with the
# luminosity L_nu for each unit of frequency, L_nu / (16 pi^2 r^2).  Its
# mean in a cell is L_nu dr / (4 pi volume), where dr is the part of the
# radius range of the cell that the radiation of the source arrives at.
#
# The tallies of the shards of a packet pool, and of the batches of a pool
# in host memory, add to the same result
@pytest.mark.parametrize("pool_options", [dict(), dict(n_shards=3), dict(batch_size=7919)],
                         ids=["one pool", "shards", "batches"])
def test_J_blue_is_the_mean_intensity_of_a_central_source(pool_options):
    tau_lyman_beta = 1.2
    n_packets = 400000
    mesh, line_table, lyman_beta = _HydrogenSphere(0.0, tau_lyman_beta)
    nu_lyman_beta = float(line_table.line_nu[lyman_beta])
    nu_low = nu_lyman_beta * (1.0 + RADIUS_FRACTION_MIN * V_OUTER / cst.c_light)
    nu_high = nu_lyman_beta * (1.0 + RADIUS_FRACTION_MAX * V_OUTER / cst.c_light)
    nu = nu_low + (nu_high - nu_low) * tch.rand(n_packets, device=mesh.device,
                                                dtype=tch.float64)
    imc_options = dict(line_resonance=True, line_J_blue=True)
    if "n_shards" in pool_options:
        imc_options["devices"] = [mesh.device] * pool_options["n_shards"]
    elif "batch_size" in pool_options:
        imc_options["batch_size"] = pool_options["batch_size"]
    sim, escaped = _RunFromCenter(mesh, nu, n_packets, **imc_options)
    assert escaped.n == n_packets
    dt = _StepFromCenter(mesh)

    # The source emits 1 erg in the time dt
    luminosity_nu = 1.0 / (dt * (nu_high - nu_low))
    r_borders = mesh.geometry.r_borders
    r_outer = r_borders[-1]
    dr = (r_borders[1:].clamp(max=RADIUS_FRACTION_MAX * r_outer)
          - r_borders[:-1].clamp(min=RADIUS_FRACTION_MIN * r_outer))
    J_blue_expected = luminosity_nu * dr / (4.0 * math.pi * mesh.geometry.volume)
    J_blue = mesh.radiation.J_blue[:, lyman_beta]
    print(f"J_blue / (mean intensity of the source) in each cell: "
          f"{(J_blue / J_blue_expected).tolist()}")
    assert bool((dr > 0.0).all())
    # Five standard deviations of the number of packets that arrive at the
    # resonance in one cell are 1.5 percent
    assert tch.allclose(J_blue, J_blue_expected, rtol=0.02, atol=0.0)

    # The line catches the fraction 1 - exp(-tau) of the energy of the source
    interaction_probability = -math.expm1(-tau_lyman_beta)
    E_caught = float(_EnergyCaughtByLine(mesh, lyman_beta, dt).sum())
    fraction_scattered = float((~_MovesAlongRadius(escaped)).sum()) / n_packets
    assert E_caught == pytest.approx(interaction_probability, rel=0.01)
    assert fraction_scattered == pytest.approx(E_caught, abs=0.004)

# A line that is not a resonance of a cell is in the opacity of its frequency
# bin, and its J_blue is J_nu of that bin.  With a limit of 3 for the Sobolev
# optical depth, Lyman beta (optical depth 1) is in the opacity of its bin,
# and Lyman alpha, which has a larger optical depth, is a resonance
def test_J_blue_of_a_line_in_the_opacity_of_its_bin_is_J_nu():
    resonance_tau_min = 3.0
    mesh, line_table, lyman_beta = _HydrogenSphere(0.0, 1.0)
    nu_lyman_beta = float(line_table.line_nu[lyman_beta])
    nu_start = nu_lyman_beta * (1.0 + 0.3 * V_OUTER / cst.c_light)
    sim, escaped = _RunFromCenter(mesh, nu_start, 100000, line_resonance=True,
                                  line_resonance_tau_min=resonance_tau_min,
                                  line_J_blue=True)
    imc = rp.transport.IMC(n_packets={}, line_resonance=True,
                           line_resonance_tau_min=resonance_tau_min)
    imc.Prepare(mesh)
    is_resonance, _ = _ResonanceMask(mesh, imc.BuildLineTables(mesh))
    assert bool(is_resonance.any()) and not bool(is_resonance[:, lyman_beta].any())
    line_bin = tch.bucketize(line_table.line_nu, mesh.spectrum.nu_edges) - 1
    J_blue = mesh.radiation.J_blue
    J_nu_of_line = mesh.radiation.J_nu[:, line_bin]
    assert tch.equal(J_blue[~is_resonance], J_nu_of_line[~is_resonance])
    assert float(J_blue[:, lyman_beta].max()) > 0.0
    # No packet arrived at a resonance
    assert float(J_blue[is_resonance].abs().max()) == 0.0

def test_line_J_blue_is_an_option_of_the_line_resonances():
    with pytest.raises(ValueError, match="line_resonance"):
        rp.transport.IMC(n_packets={}, line_J_blue=True)
    # The operator makes the field only with the option
    mesh, line_table, lyman_beta = _HydrogenSphere(0.0, 1.0)
    nu_start = float(line_table.line_nu[lyman_beta]) * (1.0 + 0.3 * V_OUTER / cst.c_light)
    _RunFromCenter(mesh, nu_start, 1000, line_resonance=True)
    assert not mesh.Has(fields.J_BLUE)
    _RunFromCenter(mesh, nu_start, 1000, line_resonance=True, line_J_blue=True)
    assert mesh.Has(fields.J_BLUE)
    assert mesh.radiation.J_blue.shape == (mesh.n_cells, line_table.n_lines)
