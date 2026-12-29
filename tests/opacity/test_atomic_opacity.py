import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from tests.support import (needs_library, needs_atomic_data, PureHydrogenMesh,
                           AtomicDataPath)

pytestmark = [needs_library, needs_atomic_data]

LYMAN_EDGE_EV = 13.598
T_EXPANSION = 10 * 86400.0

def _Solved(density, T_gas, **keywords):
    mesh, atomic_data = PureHydrogenMesh(density, T_gas, **keywords)
    rp.atomic.LTE(atomic_data)(mesh)
    return mesh, atomic_data

def _Compute(component, mesh):
    component.Prepare(mesh)
    return component.Compute(mesh)

# The bound-free opacity of hydrogen has the Lyman edge at 13.6 eV
def test_lyman_edge():
    mesh, atomic_data = _Solved(1e-12, 8000.0, n_cells=1, n_bins=2000)
    alpha_abs = _Compute(rp.opacity.BoundFree(atomic_data), mesh)[0][0]
    nu = mesh.spectrum.nu
    nu_edge = LYMAN_EDGE_EV * cst.ev2erg / cst.h_planck
    first_above = int(tch.bucketize(tch.tensor(nu_edge, device=nu.device), nu))
    below = float(alpha_abs[max(0, first_above - 3):first_above].mean())
    above = float(alpha_abs[first_above:first_above + 4].mean())
    assert above > 1e3 * below or (above > 0 and below == 0)

# Each row of the cross section table has the element and the stage of the
# ion of its level.  The first level of each ion is at the start index of the
# ion, so the test needs two or more ions for each element
def test_cross_section_table_has_the_ion_of_each_level():
    composition = rp.Composition(Z=[1, 2, 6], A=[1, 4, 12])
    data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    spectrum = rp.SpectrumGrid(1e14, 1e17, 200)
    table = rp.opacity.BoundFree(data).SigmaTable(spectrum)
    ion = data.level_ion[table["level"]]
    assert tch.equal(table["stage"], data.ion_stage[ion])
    assert tch.equal(data.elements[table["element"]], data.ion_Z[ion])

# The free-free opacity has the slope of approximately nu^-3 at high
# frequency
def test_free_free_slope_at_high_frequency():
    mesh, _ = _Solved(1e-12, 2e4, n_cells=1, n_bins=200)
    alpha_abs = _Compute(rp.opacity.FreeFree(), mesh)[0][0]
    nu = mesh.spectrum.nu
    high = nu > nu[-1] / 2
    slope, _ = np.polyfit(tch.log(nu[high]).cpu().numpy(),
                          tch.log(alpha_abs[high].clamp_min(1e-300)).cpu().numpy(), 1)
    assert -3.5 < slope < -2.0

def test_electron_scattering_is_n_e_sigma_T():
    mesh, _ = _Solved(1e-12, 2e4, n_cells=3, n_bins=20)
    alpha_abs, alpha_scat, emissivity = _Compute(rp.opacity.ElectronScattering(), mesh)
    assert alpha_abs is None and emissivity is None
    expected = (mesh.gas.n_e * cst.sigma_T)[:, None].expand(3, 20)
    assert tch.allclose(alpha_scat, expected, rtol=1e-14)

def test_sobolev_needs_a_homologous_mesh():
    mesh, atomic_data = _Solved(1e-12, 1e4)
    with pytest.raises(ValueError, match="homologous"):
        rp.opacity.BoundBound_Sobolev(atomic_data).Prepare(mesh)

# line_epsilon divides the same line opacity into absorption and scattering
def test_sobolev_line_epsilon_divides_the_opacity():
    mesh, atomic_data = _Solved(1e-13, np.array([6e3, 1e4, 2e4]), n_cells=3, n_bins=300,
                                flow="homologous", t=T_EXPANSION)
    all_abs, all_scat, _ = _Compute(rp.opacity.BoundBound_Sobolev(atomic_data, 1.0), mesh)
    assert float(all_scat.abs().max()) == 0.0 and float(all_abs.max()) > 0.0
    part_abs, part_scat, _ = _Compute(rp.opacity.BoundBound_Sobolev(atomic_data, 0.3), mesh)
    assert tch.allclose(part_abs, 0.3 * all_abs, rtol=1e-12)
    assert tch.allclose(part_scat, 0.7 * all_abs, rtol=1e-12)
    coll_abs, coll_scat, _ = _Compute(
        rp.opacity.BoundBound_Sobolev(atomic_data, "collisional"), mesh)
    assert tch.allclose(coll_abs + coll_scat, all_abs, rtol=1e-10, atol=0.0)
    assert bool((coll_abs >= 0).all()) and bool((coll_scat >= 0).all())
    with pytest.raises(ValueError, match="collisional"):
        rp.opacity.BoundBound_Sobolev(atomic_data, line_epsilon="thermal")

def _LineTerms(component, mesh):
    """
    Sobolev optical depth and weak-line opacity integral of each (cell, line)
    of pure hydrogen, computed with torch.
    """
    table = component.LineTable(mesh.spectrum)
    n_ion = (mesh.composition.ElementNumberDensity(mesh)[:, 0, None]
             * mesh.gas.ion_fraction[:, 0, table.line_stage.long()])
    n_lower = n_ion * mesh.gas.level_population[:, table.line_lower_level.long()]
    n_upper = n_ion * mesh.gas.level_population[:, table.upper_level[table.line_upper.long()]]
    weight_ratio = table.line_lower_weight / table.upper_weight[table.line_upper.long()]
    # The stimulated emission comes from the number density of the upper
    # level.  A line with an inverted population has no opacity
    net_density = (n_lower - n_upper * weight_ratio[None, :]).clamp_min(0.0)
    weak_integral = net_density * table.line_cross_section[None, :]
    tau = weak_integral * cst.c_light * mesh.t / table.line_nu[None, :]
    return table, tau, weak_integral

# Each line gives (1 - exp(-tau)) nu / (c t dnu) to the bin of its rest
# frequency (Eastman and Pinto 1993)
def test_sobolev_agrees_with_the_expansion_opacity_formula():
    mesh, atomic_data = _Solved(1e-13, np.array([6e3, 1.2e4]), n_cells=2, n_bins=100,
                                flow="homologous", t=T_EXPANSION)
    component = rp.opacity.BoundBound_Sobolev(atomic_data, 1.0)
    alpha_abs = _Compute(component, mesh)[0]
    table, tau, _ = _LineTerms(component, mesh)
    assert float(tau.max()) > 1.0
    term = (1.0 - tch.exp(-tau.clamp(0.0, 700.0))) * table.line_nu[None, :]
    line_bin = tch.bucketize(table.line_nu, mesh.spectrum.nu_edges) - 1
    expected = tch.zeros_like(alpha_abs).index_add_(1, line_bin, term)
    expected = expected / (cst.c_light * mesh.t * mesh.spectrum.dnu[None, :])
    assert tch.allclose(alpha_abs, expected, rtol=1e-10, atol=0.0)

# For weak lines, the frequency integral of the expansion opacity is the sum
# of (n_lower - n_upper g_lower / g_upper) * cross_section, which does not
# depend on the time.  A short time makes all lines weak
def test_sobolev_weak_line_limit():
    mesh, atomic_data = _Solved(1e-13, 6e3, n_cells=1, n_bins=100, flow="homologous",
                                t=1e-8)
    component = rp.opacity.BoundBound_Sobolev(atomic_data, 1.0)
    alpha_abs = _Compute(component, mesh)[0]
    _, tau, weak_integral = _LineTerms(component, mesh)
    assert 1e-9 < float(tau.max()) < 1e-3
    integral = float((alpha_abs * mesh.spectrum.dnu[None, :]).sum())
    assert abs(integral / float(weak_integral.sum()) - 1.0) < 1e-3

def test_total_opacity_of_blocks_is_the_same():
    T_gas = np.logspace(3.7, 4.6, 6)
    meshes = []
    for n_cells_per_block in (None, 2):
        mesh, atomic_data = _Solved(1e-13, T_gas, n_cells=6, n_bins=120,
                                    flow="homologous", t=T_EXPANSION)
        opacity = rp.opacity.TotalOpacity([
            rp.opacity.BoundBound_Sobolev(atomic_data, 0.5),
            rp.opacity.BoundFree(atomic_data), rp.opacity.FreeFree(),
            rp.opacity.ElectronScattering()])
        if n_cells_per_block is None:
            opacity(mesh)
        else:
            opacity.Prepare(mesh)
            for block in mesh.Blocks(n_cells_per_block):
                opacity(block)
        meshes.append(mesh)
    for name in ("alpha_abs", "alpha_scat", "emissivity"):
        assert tch.allclose(getattr(meshes[0].opacity, name),
                            getattr(meshes[1].opacity, name), rtol=1e-12, atol=0.0)

def _HeliumIronMesh(density=1e-15, T_gas=1.5e4, n_bins=600):
    """A homologous mesh of helium and iron in LTE, and its atomic data."""
    composition = rp.Composition(Z=[2, 26], A=[4, 56])
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 1.0e9 * T_EXPANSION, 3), flow="homologous",
                               t=T_EXPANSION)
    mesh.AttachSpectrum(rp.SpectrumGrid(1e13, 1e17, n_bins))
    mesh.AttachComposition(composition)
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
    mesh.gas.mass_fraction = np.full((2, 2), 0.5)
    mesh.gas.density = density
    mesh.gas.T_gas = T_gas
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    lte = rp.atomic.LTE(atomic_data)
    for _ in range(8):
        lte(mesh)
    return mesh, atomic_data

def _SobolevReference(component, mesh):
    """
    (n_cells, n_bins) expansion opacity of the lines from the populations of
    the mesh, with torch.  It also gives the number of (cell, line) pairs
    with an inverted population.
    """
    data = component.atomic_data
    table = component.LineTable(mesh.spectrum)
    level_density = component.LevelNumberDensity(
        mesh, mesh.composition.ElementNumberDensity(mesh))
    n_lower = level_density[:, table.line_lower_level.long()]
    n_upper = level_density[:, table.upper_level[table.line_upper.long()]]
    weight_ratio = table.line_lower_weight / table.upper_weight[table.line_upper.long()]
    net_density = n_lower - n_upper * weight_ratio[None, :]
    tau = (net_density.clamp_min(0.0) * table.line_cross_section[None, :]
           * cst.c_light * mesh.t / table.line_nu[None, :])
    term = (1.0 - tch.exp(-tau.clamp_max(700.0))) * table.line_nu[None, :]
    line_bin = tch.bucketize(table.line_nu, mesh.spectrum.nu_edges) - 1
    expected = tch.zeros((mesh.n_cells, mesh.spectrum.n_bins), device=mesh.device,
                         dtype=tch.float64).index_add_(1, line_bin, term)
    return (expected / (cst.c_light * mesh.t * mesh.spectrum.dnu[None, :]),
            int(((net_density < 0.0) & (n_upper > 0.0)).sum()))

# The stimulated emission of a line comes from the population of its upper
# level, so the opacity is correct for populations that are not in LTE.  A
# line with an inverted population has no opacity
def test_sobolev_uses_the_population_of_the_upper_level():
    mesh, atomic_data = _HeliumIronMesh()
    component = rp.opacity.BoundBound_Sobolev(atomic_data, 1.0)
    lte_alpha_abs = _Compute(component, mesh)[0].clone()
    # Each excited level gets a population far above its LTE value, and the
    # ground level of each ion keeps the remainder
    level_population = mesh.gas.level_population.clone()
    level_ion = atomic_data.level_ion
    is_ground = tch.zeros(atomic_data.n_levels, device=mesh.device, dtype=tch.bool)
    is_ground[atomic_data.ion_level_start[:-1]] = True
    generator = tch.Generator().manual_seed(11)
    factor = (10.0 ** (4.0 * tch.rand(atomic_data.n_levels, generator=generator,
                                      dtype=tch.float64))).to(mesh.device)
    level_population = tch.where(is_ground[None, :], level_population,
                                 level_population * factor[None, :])
    ion_sum = tch.zeros((mesh.n_cells, atomic_data.n_ions), device=mesh.device,
                        dtype=tch.float64).index_add_(1, level_ion, level_population)
    mesh.gas.level_population = level_population / ion_sum[:, level_ion].clamp_min(1e-300)
    alpha_abs = _Compute(component, mesh)[0]
    expected, n_inverted = _SobolevReference(component, mesh)
    significant = expected > 1e-6 * expected.max()
    difference = ((alpha_abs - expected).abs() / expected.clamp_min(1e-300))[significant]
    print(f"kernel against the formula in {int(significant.sum())} bins: "
          f"{float(difference.max()):.1e}, {n_inverted} inverted lines")
    assert n_inverted > 0
    assert float(difference.max()) < 1e-9
    # The opacity of the LTE populations is different
    assert float(((lte_alpha_abs - expected).abs()
                  / expected.clamp_min(1e-300))[significant].max()) > 1e-2

# For LTE populations, the correction for stimulated emission is
# 1 - (w_upper / w_lower) exp(-h nu / kT), where w is the occupation
# probability.  It is the Boltzmann factor 1 - exp(-h nu / kT) for the levels
# that the plasma does not dissolve
def test_sobolev_has_the_boltzmann_factor_for_lte_populations():
    mesh, atomic_data = _HeliumIronMesh()
    component = rp.opacity.BoundBound_Sobolev(atomic_data, 1.0)
    alpha_abs = _Compute(component, mesh)[0]
    table = component.LineTable(mesh.spectrum)
    level_density = component.LevelNumberDensity(
        mesh, mesh.composition.ElementNumberDensity(mesh))
    boltzmann = 1.0 - tch.exp(-cst.h_planck * table.line_nu[None, :]
                              / (cst.kB * mesh.gas.T_gas[:, None]))
    tau = (level_density[:, table.line_lower_level.long()] * boltzmann
           * table.line_cross_section[None, :] * cst.c_light * mesh.t / table.line_nu[None, :])
    term = (1.0 - tch.exp(-tau.clamp_max(700.0))) * table.line_nu[None, :]
    line_bin = tch.bucketize(table.line_nu, mesh.spectrum.nu_edges) - 1
    expected = tch.zeros_like(alpha_abs).index_add_(1, line_bin, term)
    expected = expected / (cst.c_light * mesh.t * mesh.spectrum.dnu[None, :])
    significant = expected > 1e-6 * expected.max()
    difference = ((alpha_abs - expected).abs() / expected.clamp_min(1e-300))[significant]
    print(f"population factor against the Boltzmann factor: largest "
          f"{float(difference.max()):.1e}, median {float(difference.median()):.1e}")
    assert float(difference.max()) < 1e-3
    assert float(difference.median()) < 1e-8

def _BoundFreeTerms(component, mesh):
    """
    The number density and the Saha-Boltzmann number density of each level
    with a cross section table, and the table in 64 bits [cm^2].
    """
    table = component.SigmaTable(mesh.spectrum)
    saha_boltzmann_density, level_density = component.saha_boltzmann.FromFields(mesh)
    return (level_density[:, table["level"]], saha_boltzmann_density[:, table["level"]],
            table["sigma"].to(tch.float64) * 1.0e-18)

# The Saha-Boltzmann number density of a level, for the ground state of the
# next ion stage that the mesh has, is the number density of the level for
# LTE populations
def test_saha_boltzmann_density_is_the_level_density_in_lte():
    composition = rp.Composition(Z=[1, 2, 8], A=[1, 4, 16])
    mesh = rp.mesh.Spherical1D(np.linspace(1e13, 5e14, 4))
    mesh.AttachComposition(composition)
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
    mesh.gas.mass_fraction = np.tile([0.6, 0.3, 0.1], (3, 1))
    mesh.gas.density = np.array([1e-13, 1e-10, 1e-8])
    mesh.gas.T_gas = np.array([8e3, 1.5e4, 3e4])
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    lte = rp.atomic.LTE(atomic_data)
    for _ in range(8):
        lte(mesh)
    saha_boltzmann = rp.atomic.SahaBoltzmannLevels(atomic_data)
    saha_boltzmann_density, level_density = saha_boltzmann.FromFields(mesh)
    populated = (level_density > 1e-12 * level_density.amax(dim=1, keepdim=True))
    has_parent = saha_boltzmann.level_has_parent[None, :] & populated
    difference = ((saha_boltzmann_density - level_density).abs()
                  / level_density.clamp_min(1e-300))[has_parent]
    print(f"{int(has_parent.sum())} levels: largest difference {float(difference.max()):.1e}")
    assert int(has_parent.sum()) > 300
    assert float(difference.max()) < 1e-9
    # The plasma dissolves high levels at the largest density, and the two
    # densities have the same occupation probability
    occupation = saha_boltzmann.occupation(mesh.gas.number_density, mesh.gas.n_e)
    assert float(occupation[2].min()) < 0.5

def test_bound_free_has_the_boltzmann_factor_for_lte_populations():
    mesh, atomic_data = _Solved(1e-12, np.array([8e3, 1.5e4, 3e4]), n_cells=3, n_bins=400)
    component = rp.opacity.BoundFree(atomic_data)
    alpha_abs = _Compute(component, mesh)[0]
    level_density, _, sigma = _BoundFreeTerms(component, mesh)
    boltzmann_factor = tch.exp(-cst.h_planck * mesh.spectrum.nu[None, :]
                               / (cst.kB * mesh.gas.T_gas[:, None]))
    expected = (level_density @ sigma) * (1.0 - boltzmann_factor)
    assert float(expected.max()) > 0.0
    assert tch.allclose(alpha_abs, expected, rtol=1e-4, atol=1e-12 * float(expected.max()))

# The stimulated emission of a continuum comes from the number density of
# the ground state of the next ion stage and from the electron density
def test_bound_free_uses_the_population_of_the_next_ion_stage():
    mesh, atomic_data = _Solved(1e-12, np.array([8e3, 1.5e4, 3e4]), n_cells=3, n_bins=400)
    component = rp.opacity.BoundFree(atomic_data)
    lte_ion_fraction = mesh.gas.ion_fraction.clone()
    lte_n_e = mesh.gas.n_e.clone()
    boltzmann_factor = tch.exp(-cst.h_planck * mesh.spectrum.nu[None, :]
                               / (cst.kB * mesh.gas.T_gas[:, None]))

    def Expected():
        level_density, saha_boltzmann_density, sigma = _BoundFreeTerms(component, mesh)
        return ((level_density @ sigma) - boltzmann_factor * (saha_boltzmann_density @ sigma),
                level_density @ sigma)

    # All atoms are neutral: no ion can recombine, so the continuum has no
    # stimulated emission
    ion_fraction = tch.zeros_like(lte_ion_fraction)
    ion_fraction[:, 0, 0] = 1.0
    mesh.gas.ion_fraction = ion_fraction
    alpha_abs = _Compute(component, mesh)[0]
    expected, absorption = Expected()
    assert tch.allclose(alpha_abs, absorption, rtol=1e-4, atol=1e-12 * float(absorption.max()))
    assert float((absorption / expected.clamp_min(1e-300))[expected > 0].max()) < 1.0 + 1e-12
    # Ion fractions and an electron density that are not in LTE
    ion_fraction = lte_ion_fraction.clone()
    ion_fraction[:, 0, 0] = 0.5 * lte_ion_fraction[:, 0, 0]
    ion_fraction[:, 0, 1] = 1.0 - ion_fraction[:, 0, 0]
    mesh.gas.ion_fraction = ion_fraction
    mesh.gas.n_e = 0.7 * lte_n_e
    alpha_abs = _Compute(component, mesh)[0]
    expected, absorption = Expected()
    significant = expected > 1e-3 * absorption
    assert int(significant.sum()) > 100
    assert tch.allclose(alpha_abs[significant], expected[significant], rtol=1e-3, atol=0.0)
    lte_like = absorption * (1.0 - boltzmann_factor)
    assert float((expected / lte_like - 1.0).abs()[significant].max()) > 0.1
    # A stimulated emission that is larger than the absorption gives zero
    mesh.gas.n_e = 30.0 * lte_n_e
    alpha_abs = _Compute(component, mesh)[0]
    expected, _ = Expected()
    assert bool((alpha_abs >= 0.0).all())
    assert int((expected < 0.0).sum()) > 0
    assert float(alpha_abs[expected < 0.0].abs().max()) == 0.0
