import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.atomic.AtomicData import _HYDROGENIC_SIGMA_COEFFICIENT
from radpy.atomic.BoundFreeCrossSection import BoundFreeSigma
from radpy.atomic.KarzasLatter import GauntFactorBF
from radpy.atomic.Occupation import OccupationProbability
from radpy.utils import Planck as plk
from tests.support import needs_library, needs_atomic_data, AtomicDataPath

pytestmark = [needs_library, needs_atomic_data]

# Each rate and its inverse obey detailed balance.  Thus the rate equations
# must give the Saha-Boltzmann state of the LTE operator when no ss
# process is active.  With collisions only, they give that state to the
# accuracy of the linear solve for each electron density.  With the Planck
# function as the radiation field, they give it to the accuracy of the
# frequency integrals of the photoionization rates

CASES = [
    pytest.param([1], [1.0], 1e-13, 1.0e4, id="H_1e-13_1e4"),
    pytest.param([1], [1.0], 1e-9, 2.0e4, id="H_1e-9_2e4"),
    pytest.param([2], [1.0], 1e-12, 3.0e4, id="He_1e-12_3e4"),
    pytest.param([26], [1.0], 1e-13, 1.2e4, id="Fe_1e-13_1.2e4"),
    pytest.param([1, 2, 8], [0.7, 0.28, 0.02], 1e-12, 1.5e4, id="HHeO_1e-12_1.5e4"),
]
POPULATION_FLOOR = 1e-20
ION_FRACTION_FLOOR = 1e-20
N_CELLS = 2
# Number of calls of the LTE operator for the reference state.  One call
# computes the first partition functions with the electron density at the
# start of the call
N_LTE_CALLS = 8

def Setup(atomic_numbers, mass_fractions, density, T_gas, n_bins=1200, nu_min=1e11,
          nu_max=1e17):
    """
    A tuple of:

    1. a static mesh with a uniform state, which is the LTE state
    2. its atomic data
    3. the LTE state as (n_e, ion_fraction, level_population)
    """
    composition = rp.Composition(Z=atomic_numbers,
                                 A=[round(cst.standard_atomic_mass[Z] / cst.amu2g)
                                    for Z in atomic_numbers])
    mesh = rp.mesh.Spherical1D(np.linspace(1e13, 5e14, N_CELLS + 1))
    mesh.AttachSpectrum(rp.SpectrumGrid(nu_min, nu_max, n_bins))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS, fields.J_NU])
    mesh.gas.mass_fraction = np.tile(mass_fractions, (N_CELLS, 1))
    mesh.gas.density = density
    mesh.gas.T_gas = T_gas
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    lte = rp.atomic.LTE(atomic_data)
    for _ in range(N_LTE_CALLS):
        lte(mesh)
    reference = (mesh.gas.n_e.clone(), mesh.gas.ion_fraction.clone(),
                 mesh.gas.level_population.clone())
    return mesh, atomic_data, reference

def SetPlanckField(mesh):
    """Set radiation.J_nu to the mean of the Planck function in each bin."""
    mesh.radiation.J_nu = (plk.PlanckBinIntegral(mesh.spectrum.nu_edges, mesh.gas.T_gas)
                           / mesh.spectrum.dnu[None, :])

def Errors(mesh, atomic_data, reference):
    """
    Differences between the state of the mesh and the LTE state.

    Returns
    -------
    n_e_error : float
        Largest relative difference of n_e.
    ion_fraction_error : float
        Largest absolute difference of an ion fraction.
    level_error, level_error_median : float
        Largest and median relative difference of a level population.  The
        comparison ignores the levels and the ions whose LTE values are
        below the floors.
    """
    n_e, ion_fraction, level_population = reference
    n_e_error = float(((mesh.gas.n_e - n_e).abs() / n_e).max())
    ion_fraction_error = float((mesh.gas.ion_fraction - ion_fraction).abs().max())
    level_ion = atomic_data.level_ion
    level_ion_fraction = ion_fraction[:, atomic_data.ion_element[level_ion],
                                      atomic_data.ion_stage[level_ion]]
    compare = (level_population > POPULATION_FLOOR) & (level_ion_fraction > ION_FRACTION_FLOOR)
    relative = ((mesh.gas.level_population - level_population).abs()
                / level_population.clamp_min(POPULATION_FLOOR))[compare]
    return n_e_error, ion_fraction_error, float(relative.max()), float(relative.median())

def Perturb(mesh, nlte):
    """
    Move the state of the mesh away from LTE.  The new state has:

    - three times the electron density
    - ion fractions halfway to equal fractions of the stages of the network
    - equal populations of the levels of each ion
    """
    layout = nlte.layout
    in_network = tch.zeros(mesh.gas.ion_fraction.shape[1:], device=mesh.device,
                           dtype=tch.float64)
    in_network[layout.state_element, layout.state_charge] = 1.0
    equal_fraction = in_network / in_network.sum(dim=1, keepdim=True)
    mesh.gas.n_e = 3.0 * mesh.gas.n_e
    mesh.gas.ion_fraction = 0.5 * mesh.gas.ion_fraction + 0.5 * equal_fraction[None, :, :]
    n_levels_of_ion = nlte.atomic_data.ion_level_start.diff().to(tch.float64)
    mesh.gas.level_population = (1.0 / n_levels_of_ion[nlte.atomic_data.level_ion])[None, :] \
        .expand(mesh.n_cells, -1)

def LteLimitCase(atomic_numbers, mass_fractions, density, T_gas, MakeProcesses,
                 ion_fraction_tolerance, level_tolerance, n_e_tolerance, n_bins=1200,
                 level_median_tolerance=None):
    """
    Solve a case at the LTE electron density, and then from a state far
    from LTE with the root solve for the electron density.  Compare the two
    results with the LTE state.
    """
    mesh, atomic_data, reference = Setup(atomic_numbers, mass_fractions, density, T_gas,
                                         n_bins=n_bins)
    SetPlanckField(mesh)
    nlte = rp.atomic.NLTE(atomic_data, processes=MakeProcesses(), fixed_n_e=True)
    nlte(mesh)
    _, ion_fraction_error, level_error, level_median = Errors(mesh, atomic_data, reference)
    print(f"fixed n_e: ion fractions {ion_fraction_error:.2e}, level populations "
          f"{level_error:.2e} (median {level_median:.2e}), solves {nlte.last_n_passes}")
    assert nlte.last_n_failed_cells == 0
    assert ion_fraction_error < ion_fraction_tolerance and level_error < level_tolerance
    if level_median_tolerance is not None:
        assert level_median < level_median_tolerance
    nlte = rp.atomic.NLTE(atomic_data, processes=MakeProcesses())
    Perturb(mesh, nlte)
    nlte(mesh)
    n_e_error, ion_fraction_error, level_error, level_median = Errors(mesh, atomic_data,
                                                                     reference)
    print(f"with the n_e root solve: n_e {n_e_error:.2e}, ion fractions "
          f"{ion_fraction_error:.2e}, level populations {level_error:.2e} "
          f"(median {level_median:.2e}), solves {nlte.last_n_passes}")
    assert nlte.last_n_failed_cells == 0
    assert bool(rp.utils.root_solving.RootIsOk(nlte.last_report[0].flags).all())
    assert n_e_error < n_e_tolerance
    assert ion_fraction_error < ion_fraction_tolerance and level_error < level_tolerance
    # The result has the form of the LTE operator
    ion_fraction = mesh.gas.ion_fraction
    assert tch.allclose(ion_fraction.sum(dim=2), tch.ones_like(ion_fraction[:, :, 0]),
                        rtol=1e-10)

@pytest.mark.parametrize("atomic_numbers, mass_fractions, density, T_gas", CASES)
def test_collisions_give_the_lte_state(atomic_numbers, mass_fractions, density, T_gas):
    LteLimitCase(atomic_numbers, mass_fractions, density, T_gas,
                 lambda: [rp.atomic.CollisionalRates()], 1e-6, 1e-6, 2e-6)

# With collisions only, the result at the LTE electron density has the
# accuracy of the linear solve
@pytest.mark.parametrize("atomic_numbers, mass_fractions, density, T_gas", CASES)
def test_collisions_at_the_lte_electron_density(atomic_numbers, mass_fractions, density,
                                                T_gas):
    mesh, atomic_data, reference = Setup(atomic_numbers, mass_fractions, density, T_gas)
    nlte = rp.atomic.NLTE(atomic_data, processes=[rp.atomic.CollisionalRates()],
                          fixed_n_e=True)
    nlte(mesh)
    _, ion_fraction_error, level_error, _ = Errors(mesh, atomic_data, reference)
    print(f"ion fractions {ion_fraction_error:.2e}, level populations {level_error:.2e}")
    assert nlte.last_n_failed_cells == 0
    assert ion_fraction_error < 1e-9 and level_error < 1e-7
    assert tch.equal(mesh.gas.n_e, reference[0])

# Photoionization and recombination with no lines.  Each level is in
# balance with the continuum, so the result shows the accuracy of the bin
# sums for a Planck field.  The error decreases with the square of the bin
# width for a smooth cross section, and with the bin width for the Fe I
# tables, which have many resonances
@pytest.mark.parametrize("atomic_numbers, mass_fractions, density, T_gas", CASES)
def test_bound_free_gives_the_lte_state(atomic_numbers, mass_fractions, density, T_gas):
    LteLimitCase(atomic_numbers, mass_fractions, density, T_gas,
                 lambda: [rp.atomic.RadiativeRates(bound_bound=False)], 1e-4, 3e-2, 1e-4,
                 n_bins=12000, level_median_tolerance=1e-3)

# A line in the Wien range of the Planck function reads the mean of the
# Planck function in its bin, not the value at its frequency.  The
# difference decreases with the bin width, so the test uses a fine grid and
# checks most of the levels through the median
@pytest.mark.parametrize("atomic_numbers, mass_fractions, density, T_gas", CASES)
def test_radiative_rates_give_the_lte_state(atomic_numbers, mass_fractions, density, T_gas):
    LteLimitCase(atomic_numbers, mass_fractions, density, T_gas,
                 lambda: [rp.atomic.RadiativeRates()], 5e-3, 3e-2, 5e-3, n_bins=12000,
                 level_median_tolerance=2e-3)

@pytest.mark.parametrize("atomic_numbers, mass_fractions, density, T_gas", CASES)
def test_all_thermal_processes_give_the_lte_state(atomic_numbers, mass_fractions, density,
                                                  T_gas):
    LteLimitCase(atomic_numbers, mass_fractions, density, T_gas,
                 lambda: [rp.atomic.CollisionalRates(), rp.atomic.RadiativeRates()],
                 5e-3, 3e-2, 5e-3, n_bins=12000, level_median_tolerance=2e-3)

def test_bound_free_error_decreases_with_the_bin_width():
    errors = []
    for n_bins in (600, 2400):
        mesh, atomic_data, reference = Setup([1], [1.0], 1e-13, 1.0e4, n_bins=n_bins)
        SetPlanckField(mesh)
        nlte = rp.atomic.NLTE(atomic_data, processes=[rp.atomic.RadiativeRates()],
                              fixed_n_e=True)
        nlte(mesh)
        errors.append(Errors(mesh, atomic_data, reference)[1])
    print(f"ion fraction error for 600 and 2400 bins: {errors[0]:.2e}, {errors[1]:.2e}")
    assert errors[1] < errors[0] / 3.0

# A radiation field that is not the Planck function at the gas temperature
# moves the state away from LTE
def test_dilute_radiation_field_gives_a_state_far_from_lte():
    mesh, atomic_data, reference = Setup([1], [1.0], 1e-16, 8.0e3)
    hot = tch.full((N_CELLS,), 2.0e4, device=mesh.device, dtype=tch.float64)
    mesh.radiation.J_nu = 1.0e-10 * (plk.PlanckBinIntegral(mesh.spectrum.nu_edges, hot)
                                     / mesh.spectrum.dnu[None, :])
    nlte = rp.atomic.NLTE(atomic_data)
    nlte(mesh)
    ion_fraction = float(mesh.gas.ion_fraction[0, 0, 1])
    print(f"ion fraction {ion_fraction:.4f}, LTE ion fraction {float(reference[1][0, 0, 1]):.4e}")
    assert nlte.last_n_failed_cells == 0
    assert bool(rp.utils.root_solving.RootIsOk(nlte.last_report[0].flags).all())
    assert 1e-3 < ion_fraction < 0.9 * float(reference[1][0, 0, 1])
    n_element = mesh.composition.ElementNumberDensity(mesh)
    assert tch.allclose(mesh.gas.n_e, n_element[:, 0] * mesh.gas.ion_fraction[:, 0, 1],
                        rtol=1e-5)

def HydrogenRadiativeRates(n_bins=1200, nu_min=1e11, nu_max=1e17):
    """The radiative process with its tables for pure hydrogen."""
    mesh, atomic_data, _ = Setup([1], [1.0], 1e-13, 1.0e4, n_bins=n_bins, nu_min=nu_min,
                                 nu_max=nu_max)
    nlte = rp.atomic.NLTE(atomic_data, processes=[rp.atomic.RadiativeRates()])
    nlte.Prepare(mesh)
    return mesh, atomic_data, nlte.processes[0]

def test_recombination_coefficients_of_hydrogen():
    mesh, atomic_data, radiative = HydrogenRadiativeRates()
    node = int(round((4.0 - radiative.recombination_log10_T_min)
                     / radiative.recombination_log10_T_step))
    assert abs(float(radiative.recombination_log10_T[node]) - 4.0) < 1e-12
    coefficient = radiative.recombination_coefficient[:, node]
    ground, total = float(coefficient[0]), float(coefficient.sum())
    print(f"H recombination coefficient at 1e4 K: ground level {ground:.4e}, "
          f"sum of {coefficient.numel()} levels {total:.4e}")
    assert abs(ground / 1.58e-13 - 1.0) < 0.01
    # The sum of the levels in the data is less than the full case A value
    assert 0.95 < total / 4.18e-13 < 1.0
    # Each level against the hydrogenic cross section of Karzas and Latter
    # (1961) on a fine frequency grid
    kT = cst.kB * 1.0e4
    thermal_volume = (cst.h_planck ** 2 / (2.0 * np.pi * cst.m_e * kT)) ** 1.5
    x = np.concatenate([[0.0], np.logspace(-6.0, np.log10(60.0), 200000)])
    for n in (2, 3, 5, 10, 20, 30):
        level = n - 1
        nu_threshold = float(radiative.nu_threshold[level])
        nu = nu_threshold + x * kT / cst.h_planck
        gaunt = GauntFactorBF(np.array([float(n)]), nu / nu_threshold).reshape(-1)
        sigma = _HYDROGENIC_SIGMA_COEFFICIENT / n ** 5 * gaunt / (2.0 * np.pi * nu) ** 3
        factor = (float(radiative.level_weight[level] / (2.0 * radiative.parent_weight[level]))
                  * thermal_volume * 8.0 * np.pi / cst.c_light ** 2)
        reference = factor * np.trapezoid(sigma * nu ** 2 * np.exp(-x), nu)
        ratio = float(coefficient[level]) / reference
        print(f"  n = {n:2d}: coefficient / hydrogenic = {ratio:.5f}")
        assert abs(ratio - 1.0) < 5e-3

def DirectWeights(atomic_data, table, nu_threshold, nu_max):
    """
    Frequencies from the threshold of a level and the integral of
    sigma / (h nu) across each interval, from a fine grid.
    """
    nu = tch.logspace(math.log10(float(nu_threshold[0])), math.log10(nu_max), 200001,
                      device=nu_threshold.device, dtype=tch.float64)
    sigma = BoundFreeSigma(atomic_data, table, nu[None, :], nu_threshold)[0]
    integrand = sigma / (cst.h_planck * nu)
    return nu, 0.5 * (integrand[1:] + integrand[:-1]) * (nu[1:] - nu[:-1])

def test_photoionization_weights_start_at_the_threshold():
    mesh, atomic_data, radiative = HydrogenRadiativeRates()
    spectrum = mesh.spectrum
    nu_threshold = radiative.nu_threshold[:1]
    table = atomic_data.level_bound_free_table[:1]
    nu, interval_integral = DirectWeights(atomic_data, table, nu_threshold, spectrum.nu_max)
    direct = float(interval_integral.sum())
    weights = radiative.photoionization_weights.Row(0)
    # The bin that holds the threshold has only the integral above it
    threshold_bin = int(tch.bucketize(nu_threshold[0], spectrum.nu_edges) - 1)
    partial = float(interval_integral[(nu <= spectrum.nu_edges[threshold_bin + 1])[1:]].sum())
    print(f"sum of the weights {float(weights.sum()):.6e}, direct integral {direct:.6e}; "
          f"threshold bin {float(weights[threshold_bin]):.6e}, direct {partial:.6e}")
    assert abs(float(weights.sum()) / direct - 1.0) < 1e-4
    assert abs(float(weights[threshold_bin]) / partial - 1.0) < 1e-3
    assert float(weights[:threshold_bin].abs().max()) == 0.0

def test_photoionization_weights_move_a_transparent_threshold_bin():
    _, _, radiative = HydrogenRadiativeRates()
    nu_threshold = float(radiative.nu_threshold[0])
    # This grid puts the threshold of the ground level at 90 % of the width
    # of its bin.  The center of the bin is below the threshold, so the
    # bound-free opacity of the ground level is zero in this bin
    n_bins, nu_min, bin_fraction = 1200, 1.0e11, 0.9
    log10_bin_width = math.log10(nu_threshold / nu_min) / (903 + bin_fraction)
    mesh, atomic_data, radiative = HydrogenRadiativeRates(
        n_bins=n_bins, nu_min=nu_min, nu_max=nu_min * 10.0 ** (log10_bin_width * n_bins))
    spectrum = mesh.spectrum
    nu_threshold = radiative.nu_threshold[:1]
    table = atomic_data.level_bound_free_table[:1]
    threshold_bin = int(tch.bucketize(nu_threshold[0], spectrum.nu_edges) - 1)
    assert (float(spectrum.nu[threshold_bin]) < float(nu_threshold[0])
            < float(spectrum.nu_edges[threshold_bin + 1]))
    assert float(BoundFreeSigma(atomic_data, table,
                                spectrum.nu[threshold_bin:threshold_bin + 1][None, :],
                                nu_threshold)[0, 0]) == 0.0
    nu, interval_integral = DirectWeights(atomic_data, table, nu_threshold, spectrum.nu_max)
    direct = float(interval_integral.sum())
    through_next_bin = float(
        interval_integral[(nu <= spectrum.nu_edges[threshold_bin + 2])[1:]].sum())
    weights = radiative.photoionization_weights.Row(0)
    print(f"threshold bin {float(weights[threshold_bin]):.3e}, next bin "
          f"{float(weights[threshold_bin + 1]):.6e}, direct {through_next_bin:.6e}; sum of "
          f"the weights {float(weights.sum()):.6e}, direct integral {direct:.6e}")
    assert float(weights[threshold_bin]) == 0.0
    # A whole bin has approximately 23 intervals of the trapezoid rule
    assert abs(float(weights[threshold_bin + 1]) / through_next_bin - 1.0) < 3e-3
    assert abs(float(weights.sum()) / direct - 1.0) < 1e-4

# The occupation probability of the rates is equal to that of the partition
# functions of the LTE operator
def test_occupation_probability_agrees_with_the_partition_kernel():
    mesh, atomic_data, _ = Setup([1], [1.0], 1e-8, 1.5e4)
    lte = rp.atomic.LTE(atomic_data)
    _, level_population = lte.PartitionFunctions(mesh, want_levels=True)
    occupation = OccupationProbability(atomic_data)(mesh.gas.number_density,
                                                    mesh.gas.n_e)
    kT = cst.kB * mesh.gas.T_gas[:, None]
    boltzmann = (atomic_data.level_weight[None, :]
                 * tch.exp(-atomic_data.level_energy[None, :] * cst.ev2erg / kT))
    n_levels_hydrogen = int(atomic_data.ion_level_start[1])
    ratio = level_population[:, :n_levels_hydrogen] / boltzmann[:, :n_levels_hydrogen]
    occupation_kernel = ratio / ratio[:, :1]
    print(f"smallest occupation probability "
          f"{float(occupation[:, :n_levels_hydrogen].min()):.3e}")
    assert float(occupation[:, :n_levels_hydrogen].min()) < 0.5
    assert tch.allclose(occupation[:, :n_levels_hydrogen], occupation_kernel, rtol=1e-9)

# The operator goes in the position of the LTE operator in the temperature
# solve.  A Planck field gives the temperature of the field, and the
# populations at that temperature are the LTE populations
def test_operator_takes_the_place_of_the_lte_operator_in_the_temperature_solve():
    from tests.support import PureHydrogenMesh
    T_target = 1.5e4
    mesh, atomic_data = PureHydrogenMesh(1e-12, 8000.0, n_cells=4, n_bins=600)
    mesh.Require(fields.J_NU)
    target = tch.full((mesh.n_cells,), T_target, device=mesh.device, dtype=tch.float64)
    mesh.radiation.J_nu = (plk.PlanckBinIntegral(mesh.spectrum.nu_edges, target)
                           / mesh.spectrum.dnu[None, :])
    nlte = rp.atomic.NLTE(atomic_data)
    opacity = rp.opacity.TotalOpacity([rp.opacity.BoundFree(atomic_data), rp.opacity.FreeFree(),
                                       rp.opacity.ElectronScattering()])
    nlte(mesh)
    opacity(mesh)
    find_T = rp.state.RadiativeEquilibrium(ions_and_levels=nlte, opacity=opacity)
    find_T(mesh)
    assert float((mesh.gas.T_gas / T_target - 1.0).abs().max()) < 0.02
    assert nlte.last_n_failed_cells == 0
    result = (mesh.gas.n_e.clone(), mesh.gas.ion_fraction.clone())
    lte = rp.atomic.LTE(atomic_data)
    for _ in range(N_LTE_CALLS):
        lte(mesh)
    assert float((result[0] / mesh.gas.n_e - 1.0).abs().max()) < 0.05
    assert float((result[1] - mesh.gas.ion_fraction).abs().max()) < 0.05
