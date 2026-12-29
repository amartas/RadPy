import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from tests.support import (needs_library, needs_atomic_data, PureHydrogenMesh,
                           AtomicDataPath)

pytestmark = [needs_library, needs_atomic_data]

DENSITY = 1e-13

# The ion fraction of pure hydrogen agrees with the Saha equation, with the
# partition functions of the operator
@pytest.mark.parametrize("T_gas", [5e3, 1e4, 2e4, 5e4])
def test_saha_pure_hydrogen(T_gas):
    mesh, atomic_data = PureHydrogenMesh(DENSITY, T_gas, n_cells=2, n_bins=200)
    lte = rp.atomic.LTE(atomic_data)
    lte(mesh)
    potential = 13.598 * cst.ev2erg
    n_e = float(mesh.gas.n_e[0])
    kT = cst.kB * T_gas
    partition_function, _ = lte.PartitionFunctions(mesh, want_levels=False)
    Z_neutral = float(partition_function[0, 0])
    Z_ion = float(partition_function[0, 1])
    saha = ((2.0 / n_e) * (2 * math.pi * cst.m_e * kT) ** 1.5 / cst.h_planck ** 3
            * math.exp(-potential / kT) * (Z_ion / Z_neutral))
    assert abs(float(mesh.gas.ion_fraction[0, 0, 1]) - saha / (1.0 + saha)) < 1e-3

def test_charge_conservation_and_normal_fractions():
    composition = rp.Composition(Z=[1, 2, 26], A=[1, 4, 56])
    mesh = rp.mesh.Spherical1D(np.linspace(1e13, 5e14, 7))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS])
    mesh.gas.mass_fraction = np.tile([0.6, 0.3, 0.1], (6, 1))
    mesh.gas.density = 1e-12
    mesh.gas.T_gas = np.logspace(3.5, 5.0, 6)
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    lte = rp.atomic.LTE(atomic_data)
    lte(mesh)
    ion_fraction = mesh.gas.ion_fraction
    assert tch.allclose(ion_fraction.sum(dim=2), tch.ones_like(ion_fraction[:, :, 0]),
                        rtol=1e-12)
    n_element = composition.ElementNumberDensity(mesh)
    stage = tch.arange(ion_fraction.shape[2], device=mesh.device, dtype=tch.float64)
    n_e_from_ions = (n_element[:, :, None] * ion_fraction * stage[None, None, :]).sum((1, 2))
    assert tch.allclose(mesh.gas.n_e, n_e_from_ions, rtol=1e-6)
    # The populations of the levels of each ion sum to one.  The last ion of
    # each element in the database has one level with the weight zero, which
    # holds no population
    level_ion = atomic_data.level_ion
    population_sum = tch.zeros((mesh.n_cells, atomic_data.n_ions), device=mesh.device,
                               dtype=tch.float64)
    population_sum.index_add_(1, level_ion, mesh.gas.level_population)
    weight_sum = tch.zeros(atomic_data.n_ions, device=mesh.device, dtype=tch.float64)
    weight_sum.index_add_(0, level_ion, atomic_data.level_weight)
    has_levels = weight_sum > 0
    assert int(has_levels.sum()) >= atomic_data.n_ions - 3
    assert tch.allclose(population_sum[:, has_levels],
                        tch.ones_like(population_sum[:, has_levels]), rtol=1e-10)
    assert float(population_sum[:, ~has_levels].abs().max()) == 0.0
    # The ionization increases with the temperature
    assert bool((mesh.gas.n_e[1:] >= mesh.gas.n_e[:-1]).all())
    assert tch.allclose(mesh.gas.number_density, composition.NumberDensity(mesh))

def test_a_block_gives_the_result_of_the_mesh():
    T_gas = np.logspace(3.6, 4.8, 8)
    mesh_a, atomic_data = PureHydrogenMesh(DENSITY, T_gas, n_cells=8, n_bins=50)
    mesh_b, _ = PureHydrogenMesh(DENSITY, T_gas, n_cells=8, n_bins=50)
    lte = rp.atomic.LTE(atomic_data)
    lte(mesh_a)
    lte.Prepare(mesh_b)
    for block in mesh_b.Blocks(3):
        lte(block)
    for name in ("n_e", "ion_fraction", "level_population"):
        assert tch.equal(getattr(mesh_a.gas, name), getattr(mesh_b.gas, name))

def test_the_operator_defines_its_axes():
    mesh, atomic_data = PureHydrogenMesh(DENSITY, 1e4)
    rp.atomic.LTE(atomic_data)(mesh)
    assert mesh.AxisSize("levels") == atomic_data.n_levels
    assert mesh.AxisSize("ion_stages") == atomic_data.n_stages
    assert mesh.gas.ion_fraction.shape == (4, 1, atomic_data.n_stages)

def test_a_start_value_of_zero_uses_one_electron_for_each_atom():
    mesh_a, atomic_data = PureHydrogenMesh(DENSITY, 1e4)
    mesh_b, _ = PureHydrogenMesh(DENSITY, 1e4)
    mesh_a.gas.n_e = 0.0
    mesh_b.gas.n_e = mesh_b.composition.NumberDensity(mesh_b)
    lte = rp.atomic.LTE(atomic_data)
    lte(mesh_a)
    lte(mesh_b)
    assert tch.equal(mesh_a.gas.n_e, mesh_b.gas.n_e)

def test_composition_must_agree_with_the_atomic_data():
    mesh, atomic_data = PureHydrogenMesh(DENSITY, 1e4)
    other = rp.mesh.Spherical1D(np.linspace(1.0, 2.0, 3))
    other.AttachComposition(rp.Composition(Z=[1, 2], A=[1, 4]))
    with pytest.raises(ValueError, match="elements"):
        rp.atomic.LTE(atomic_data)(other)
