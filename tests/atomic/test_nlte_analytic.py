import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.atomic.CollisionStrength import COLLISION_RATE_COEFFICIENT
from radpy.atomic.NLTE.Occupation import StateOccupation
from radpy.utils import Planck as plk
from tests.support import needs_library
from tests.atomic.nlte_support import SyntheticAtomicData, UniformMesh

pytestmark = [needs_library]

# These tests solve atoms with two and three levels through the collisional
# and the radiative processes, and compare the populations with the analytic
# solutions of the rate equations.  The atoms have no ionization, so each
# test keeps the electron density of the mesh

N_CELLS = 6
T_GAS = np.array([5.0e3, 8.0e3, 1.2e4, 2.0e4, 3.0e4, 5.0e4])
N_E = np.logspace(6.0, 11.0, N_CELLS)
T_EXPANSION = 10.0 * 86400.0

def Atom(energy, weight, lines):
    """
    A neutral atom with the given levels and lines.

    Parameters
    ----------
    energy : list of float
        Excitation energy of each level [eV].
    weight : list of float
        Statistical weight of each level.
    lines : list of tuple
        (lower, upper, A, collision_strength)
    """
    return SyntheticAtomicData(
        [[dict(energy=energy, weight=weight, potential=13.6)]],
        lines=[dict(element=0, stage=0, lower=lower, upper=upper, A=A,
                    collision_strength=strength) for lower, upper, A, strength in lines])

def Mesh(atomic_data, density, flow="static"):
    """
    A mesh for the atom.  These quantities are different in each cell:

    - the gas temperature
    - the electron density
    - the radiation field
    """
    mesh = UniformMesh(atomic_data, N_CELLS, density=density, T_gas=T_GAS, n_e=N_E, flow=flow,
                       t=T_EXPANSION if flow == "homologous" else None, n_bins=300)
    mesh.Require(fields.J_NU)
    # A Planck function at a different temperature and with a different
    # dilution factor in each cell
    T_radiation = tch.tensor([4.0e3, 1.5e4, 6.0e3, 3.0e4, 1.0e4, 2.0e4], device=mesh.device,
                             dtype=tch.float64)
    dilution = tch.tensor([1.0, 0.3, 1e-2, 1e-3, 0.5, 1e-5], device=mesh.device,
                          dtype=tch.float64)
    mesh.radiation.J_nu = dilution[:, None] * plk.Planck(mesh.spectrum.nu, T_radiation)
    return mesh

def Operator(atomic_data, radiative=None, **options):
    """
    The NLTE operator for an atom without ionization: the collisions in the
    lines and the radiative transitions, at the electron density of the
    mesh.
    """
    processes = [rp.atomic.CollisionalRates(ionization=False),
                 rp.atomic.RadiativeRates() if radiative is None else radiative]
    return rp.atomic.NLTE(atomic_data, processes=processes, fixed_n_e=True, **options)

def LineRates(atomic_data, mesh, nlte, J_line):
    """
    The analytic rates of each line of the atom with the escape probability
    1, for each cell.

    Parameters
    ----------
    J_line : tch.Tensor
        (n_cells, n_lines) mean intensity at each line.

    Returns
    -------
    dict
        absorption, emission : (n_cells, n_lines) radiative rates
        B_lu J and A + B_ul J [s^-1].
        collision_up, collision_down : (n_cells, n_lines) rates of the
        electron collisions [s^-1].
        occupation : (n_cells, n_levels) occupation probability of each
        level.
    """
    data = atomic_data
    nu = data.line_nu[None, :]
    weight_lower = data.level_weight[data.line_lower_level][None, :]
    weight_upper = data.level_weight[data.line_upper_level][None, :]
    T_gas, n_e = mesh.gas.T_gas[:, None], mesh.gas.n_e[:, None]
    B_ul = data.line_A[None, :] * cst.c_light ** 2 / (2.0 * cst.h_planck * nu ** 3)
    strength = data.collision_strength[data.line_collision_row][:, 0][None, :]
    collision_down = (COLLISION_RATE_COEFFICIENT * strength * n_e
                      / (weight_upper * tch.sqrt(T_gas)))
    collision_up = (collision_down * (weight_upper / weight_lower)
                    * tch.exp(-cst.h_planck * nu / (cst.kB * T_gas)))
    occupation = StateOccupation(nlte.occupation_probability, nlte.layout,
                                 mesh.gas.number_density, mesh.gas.n_e)
    return dict(absorption=B_ul * (weight_upper / weight_lower) * J_line,
                emission=data.line_A[None, :] + B_ul * J_line,
                collision_up=collision_up, collision_down=collision_down,
                occupation=occupation[:, nlte.layout.level_state])

def BinJ(mesh, atomic_data):
    """(n_cells, n_lines) radiation.J_nu of the bin of each line."""
    return mesh.radiation.J_nu[:, mesh.spectrum.FindBin(atomic_data.line_nu)]

TWO_LEVEL = dict(energy=[0.0, 3.0], weight=[2.0, 6.0], lines=[(0, 1, 1.0e7, 1.5)])

def test_two_level_atom_static():
    atomic_data = Atom(**TWO_LEVEL)
    mesh = Mesh(atomic_data, density=1e-13)
    nlte = Operator(atomic_data)
    nlte(mesh)
    rates = LineRates(atomic_data, mesh, nlte, BinJ(mesh, atomic_data))
    occupation_upper = rates["occupation"][:, 1]
    analytic = (occupation_upper * (rates["absorption"] + rates["collision_up"])[:, 0]
                / (rates["emission"] + rates["collision_down"])[:, 0])
    level_population = mesh.gas.level_population
    assert nlte.last_n_failed_cells == 0
    assert tch.allclose(level_population[:, 1] / level_population[:, 0], analytic, rtol=1e-10)
    assert tch.allclose(level_population.sum(dim=1), tch.ones_like(analytic), rtol=1e-12)
    assert float(mesh.gas.ion_fraction[:, 0, 1].abs().max()) == 0.0
    # The radiation dominates the excitation in the first cell, and the
    # collisions dominate it in the last cell
    collision_part = (rates["collision_up"] / rates["absorption"])[:, 0]
    assert float(collision_part[0]) < 1e-3 and float(collision_part[-1]) > 1.0

# The Planck function at the gas temperature gives the Boltzmann ratio for
# all electron densities
def test_two_level_atom_in_a_planck_field_has_the_boltzmann_ratio():
    atomic_data = Atom(**TWO_LEVEL)
    mesh = Mesh(atomic_data, density=1e-13)
    mesh.radiation.J_nu = plk.Planck(atomic_data.line_nu, mesh.gas.T_gas).expand(
        -1, mesh.spectrum.n_bins)
    nlte = Operator(atomic_data)
    nlte(mesh)
    occupation = StateOccupation(nlte.occupation_probability, nlte.layout,
                                 mesh.gas.number_density, mesh.gas.n_e)
    boltzmann = (occupation[:, nlte.layout.State(0, 0, 1)] * (6.0 / 2.0)
                 * tch.exp(-3.0 * cst.ev2erg / (cst.kB * mesh.gas.T_gas)))
    level_population = mesh.gas.level_population
    assert tch.allclose(level_population[:, 1] / level_population[:, 0], boltzmann, rtol=1e-10)
    lte = rp.atomic.LTE(atomic_data)
    lte(mesh)
    assert tch.allclose(level_population, mesh.gas.level_population, rtol=1e-9)

def SobolevTwoLevelFraction(n_atoms, tau_per_density, weight_ratio, absorption, emission,
                            collision_up, collision_down, occupation_upper):
    """
    Fraction of the atoms of a two-level atom in the upper level with the
    Sobolev escape probability, from a bisection in 64-bit floats.

    The upper fraction x is the root of
    x (beta emission + collision_down)
        - (1 - x) occupation_upper (beta absorption + collision_up),
    where beta is the escape probability at the optical depth
    tau_per_density n_atoms (1 - x - weight_ratio x).
    """
    def Residual(upper_fraction):
        tau = max(tau_per_density * n_atoms
                  * (1.0 - upper_fraction - weight_ratio * upper_fraction), 0.0)
        beta = -math.expm1(-tau) / tau if tau > 1e-6 else 1.0 - 0.5 * tau
        return (upper_fraction * (beta * emission + collision_down)
                - (1.0 - upper_fraction) * occupation_upper
                * (beta * absorption + collision_up))

    low, high = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if Residual(middle) > 0.0:
            high = middle
        else:
            low = middle
    return 0.5 * (low + high)

def SobolevReference(atomic_data, mesh, nlte, J_line):
    """(n_cells,) upper fraction of the two-level atom in a homologous mesh."""
    rates = LineRates(atomic_data, mesh, nlte, J_line)
    tau_per_density = float(atomic_data.line_cross_section[0] * cst.c_light
                            / atomic_data.line_nu[0]) * mesh.t
    n_atoms = mesh.gas.number_density
    return tch.tensor(
        [SobolevTwoLevelFraction(
            float(n_atoms[c]), tau_per_density, 2.0 / 6.0, float(rates["absorption"][c, 0]),
            float(rates["emission"][c, 0]), float(rates["collision_up"][c, 0]),
            float(rates["collision_down"][c, 0]), float(rates["occupation"][c, 1]))
         for c in range(N_CELLS)], device=mesh.device, dtype=tch.float64), tau_per_density

# The density of each cell gives a Sobolev optical depth from much less than
# 1 to much more than 1
SOBOLEV_DENSITY = np.logspace(-24.0, -14.0, N_CELLS)

def test_two_level_atom_with_the_sobolev_escape_probability():
    atomic_data = Atom(**TWO_LEVEL)
    mesh = Mesh(atomic_data, density=SOBOLEV_DENSITY, flow="homologous")
    nlte = Operator(atomic_data)
    nlte(mesh)
    reference, tau_per_density = SobolevReference(atomic_data, mesh, nlte,
                                                  BinJ(mesh, atomic_data))
    level_population = mesh.gas.level_population
    tau = (tau_per_density * mesh.gas.number_density
           * (level_population[:, 0] - (2.0 / 6.0) * level_population[:, 1]))
    assert float(tau.min()) < 0.1 and float(tau.max()) > 1e6
    assert nlte.last_n_failed_cells == 0
    # The first call starts from the Boltzmann distribution
    assert tch.allclose(level_population[:, 1], reference, rtol=1e-6)
    # A call that starts from the solution needs one solve of the rate
    # equations and keeps the solution
    nlte(mesh)
    assert nlte.last_n_passes == 1
    assert tch.allclose(mesh.gas.level_population[:, 1], reference, rtol=1e-12)
    # The escape probability changes the populations of the cells with a
    # large optical depth
    static_mesh = Mesh(atomic_data, density=SOBOLEV_DENSITY)
    nlte(static_mesh)
    ratio = level_population[:, 1] / static_mesh.gas.level_population[:, 1]
    assert abs(float(ratio[0]) - 1.0) < 0.05
    assert float((ratio - 1.0).abs().max()) > 0.5

def test_lines_use_J_blue_when_the_mesh_has_it():
    atomic_data = Atom(**TWO_LEVEL)
    mesh = Mesh(atomic_data, density=SOBOLEV_DENSITY, flow="homologous")
    line_table = rp.atomic.LineTable(atomic_data, mesh.spectrum)
    mesh.DefineAxis("lines", line_table.n_lines, coordinate=line_table)
    mesh.Require(fields.J_BLUE)
    J_blue = 7.0 * BinJ(mesh, atomic_data)
    mesh.radiation.J_blue = J_blue
    nlte = Operator(atomic_data)
    assert fields.J_BLUE not in nlte.reads
    nlte(mesh)
    reference, _ = SobolevReference(atomic_data, mesh, nlte, J_blue)
    with_J_blue = mesh.gas.level_population.clone()
    assert tch.allclose(with_J_blue[:, 1], reference, rtol=1e-6)
    # Without J_blue, the lines use J_nu of their bin
    nlte = Operator(atomic_data, radiative=rp.atomic.RadiativeRates(use_J_blue=False))
    nlte(mesh)
    reference, _ = SobolevReference(atomic_data, mesh, nlte, BinJ(mesh, atomic_data))
    assert tch.allclose(mesh.gas.level_population[:, 1], reference, rtol=1e-6)
    assert float((mesh.gas.level_population[:, 1] / with_J_blue[:, 1] - 1.0).abs().max()) > 0.1

THREE_LEVEL = dict(energy=[0.0, 2.0, 5.0], weight=[2.0, 4.0, 6.0],
                   lines=[(0, 1, 1.0e6, 0.8), (0, 2, 5.0e7, 2.0), (1, 2, 2.0e7, 1.2)])

@pytest.mark.parametrize("all_pairs", [True, False])
def test_three_level_atom_static(all_pairs):
    atomic_data = Atom(**THREE_LEVEL)
    mesh = Mesh(atomic_data, density=1e-13)
    nlte = rp.atomic.NLTE(
        atomic_data, processes=[rp.atomic.CollisionalRates(ionization=False,
                                                           all_pairs=all_pairs),
                                rp.atomic.RadiativeRates()], fixed_n_e=True)
    nlte(mesh)
    rates = LineRates(atomic_data, mesh, nlte, BinJ(mesh, atomic_data))
    occupation = rates["occupation"]
    lower = atomic_data.line_lower_level.tolist()
    upper = atomic_data.line_upper_level.tolist()
    # Total rate from each level into each other level.  A rate into a
    # level includes the occupation probability of that level
    rate = {}
    for line in range(3):
        rate[(lower[line], upper[line])] = (
            occupation[:, upper[line]] * (rates["absorption"] + rates["collision_up"])[:, line])
        rate[(upper[line], lower[line])] = (
            occupation[:, lower[line]] * (rates["emission"] + rates["collision_down"])[:, line])
    # Markov-chain tree theorem
    n_0 = (rate[(1, 0)] * rate[(2, 0)] + rate[(1, 0)] * rate[(2, 1)]
           + rate[(2, 0)] * rate[(1, 2)])
    n_1 = (rate[(0, 1)] * rate[(2, 1)] + rate[(0, 1)] * rate[(2, 0)]
           + rate[(2, 1)] * rate[(0, 2)])
    n_2 = (rate[(0, 2)] * rate[(1, 2)] + rate[(0, 2)] * rate[(1, 0)]
           + rate[(1, 2)] * rate[(0, 1)])
    analytic = tch.stack([n_0, n_1, n_2], dim=1)
    analytic = analytic / analytic.sum(dim=1, keepdim=True)
    assert nlte.last_n_failed_cells == 0
    assert tch.allclose(mesh.gas.level_population, analytic, rtol=1e-9)
    # The populations are far from the Boltzmann distribution
    boltzmann = (atomic_data.level_weight[None, :]
                 * tch.exp(-atomic_data.level_energy[None, :] * cst.ev2erg
                           / (cst.kB * mesh.gas.T_gas[:, None])))
    boltzmann = boltzmann / boltzmann.sum(dim=1, keepdim=True)
    assert float((mesh.gas.level_population / boltzmann - 1.0).abs().max()) > 1.0

# Collisions alone give the Boltzmann distribution for the three-level atom
def test_three_level_atom_with_collisions_has_the_boltzmann_distribution():
    atomic_data = Atom(**THREE_LEVEL)
    mesh = Mesh(atomic_data, density=1e-13)
    nlte = rp.atomic.NLTE(atomic_data, processes=[rp.atomic.CollisionalRates()],
                          fixed_n_e=True)
    nlte(mesh)
    result = mesh.gas.level_population.clone()
    lte = rp.atomic.LTE(atomic_data)
    lte(mesh)
    assert tch.allclose(result, mesh.gas.level_population, rtol=1e-10)

def test_operator_has_the_interface_of_the_lte_operator():
    atomic_data = Atom(**TWO_LEVEL)
    lte = rp.atomic.LTE(atomic_data)
    nlte = rp.atomic.NLTE(atomic_data)
    assert nlte.writes == lte.writes
    assert set(lte.reads) <= set(nlte.reads)
    assert fields.J_NU in nlte.reads
    # A mesh without a frequency grid gives a clear error for the default
    # processes
    mesh = UniformMesh(atomic_data, N_CELLS)
    with pytest.raises(ValueError, match="frequency grid"):
        nlte(mesh)
    # The operator works on a block of a mesh
    mesh = Mesh(atomic_data, density=1e-13)
    nlte = Operator(atomic_data)
    nlte(mesh)
    whole = mesh.gas.level_population.clone()
    mesh.gas.level_population = 0.0
    mesh.gas.ion_fraction = 0.0
    for block in mesh.Blocks(4):
        nlte(block)
    assert tch.allclose(mesh.gas.level_population, whole, rtol=1e-12)
