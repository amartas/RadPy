import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.utils import Planck as plk
from tests.support import PureHydrogenMesh, needs_library, needs_atomic_data

# The gas energy balance on pure hydrogen, whose energy has the closed form
# 1.5 kB T (n + n_e) + n x chi_H, where x is the ionized fraction

pytestmark = [needs_library, needs_atomic_data]
DENSITY = 1e-12
N_CELLS = 12
CHI_H = 13.598

def _Operators(atomic_data, **keywords):
    lte = rp.atomic.LTE(atomic_data)
    opacity = rp.opacity.TotalOpacity([rp.opacity.BoundFree(atomic_data), rp.opacity.FreeFree(),
                                       rp.opacity.ElectronScattering()])
    ideal_gas = rp.state.IdealGas(lte, opacity, atomic_data, **keywords)
    return lte, opacity, ideal_gas

def _TemperatureLadder():
    return np.logspace(3.3, 5.0, N_CELLS)

def _Solved(T_gas, dt=0.0, **keywords):
    """A static hydrogen mesh with one cell for each temperature, after one call."""
    T_gas = np.asarray(T_gas, dtype=np.float64)
    mesh, atomic_data = PureHydrogenMesh(DENSITY, T_gas, n_cells=T_gas.size, n_bins=600)
    _, _, ideal_gas = _Operators(atomic_data, **keywords)
    ideal_gas(mesh, dt)
    return mesh, ideal_gas

def _GasEnergy(mesh):
    return mesh.gas.E_kinetic + mesh.gas.E_ionization

def test_energy_split():
    mesh, ideal_gas = _Solved(_TemperatureLadder())
    gas = mesh.gas
    volume = mesh.geometry.volume
    ionized = gas.ion_fraction[:, 0, 1]
    chi_H = float(ideal_gas.atomic_data.ion_potential[0]) * cst.ev2erg
    assert abs(chi_H / cst.ev2erg - CHI_H) < 0.01
    e_kinetic = 1.5 * cst.kB * gas.T_gas * (gas.number_density + gas.n_e)
    e_ionization = gas.number_density * ionized * chi_H
    assert float(ionized.min()) < 1e-6 and float(ionized.max()) > 0.999
    assert tch.allclose(gas.E_kinetic / volume, e_kinetic, rtol=1e-12)
    assert tch.allclose(gas.E_ionization / volume, e_ionization, rtol=1e-12, atol=0.0)
    # The first call keeps the temperature
    assert tch.allclose(gas.T_gas.cpu(), tch.as_tensor(_TemperatureLadder()), rtol=1e-14)
    assert ideal_gas.last_balance is None

def test_temperature_from_the_stored_energy():
    T_reference = _TemperatureLadder()
    mesh, ideal_gas = _Solved(T_reference)
    E_reference = _GasEnergy(mesh).clone()
    mesh.gas.T_gas = mesh.gas.T_gas * tch.linspace(0.3, 3.0, N_CELLS, device=mesh.device,
                                                   dtype=tch.float64)
    ideal_gas(mesh, 0.0)
    T_reference = tch.as_tensor(T_reference, device=mesh.device)
    assert float((mesh.gas.T_gas / T_reference - 1.0).abs().max()) < 1e-5
    assert float((_GasEnergy(mesh) / E_reference - 1.0).abs().max()) < 1e-5
    assert abs(ideal_gas.last_balance["E_gas"] / ideal_gas.last_balance["E_start"] - 1) < 1e-5

def test_heat_capacity_is_the_three_point_slope():
    T_gas = _TemperatureLadder()
    fraction = 0.05
    mesh, _ = _Solved(T_gas, heat_capacity_dT_fraction=fraction)
    volume = mesh.geometry.volume
    e_low = _GasEnergy(_Solved(T_gas * (1.0 - fraction))[0]) / volume
    e_high = _GasEnergy(_Solved(T_gas * (1.0 + fraction))[0]) / volume
    # For three points with equal distances, the least-squares slope is the
    # difference of the two outer points
    slope = (e_high - e_low) / (2.0 * fraction * mesh.gas.T_gas)
    assert float((mesh.gas.heat_capacity / slope - 1.0).abs().max()) < 1e-4
    per_atom = mesh.gas.heat_capacity / (1.5 * cst.kB * mesh.gas.number_density)
    # The three values are for:
    # 1. neutral atoms
    # 2. fully ionized gas
    # 3. the maximum from the ionization
    assert abs(float(per_atom[0]) - 1.0) < 1e-3
    assert abs(float(per_atom[-1]) - 2.0) < 1e-3
    assert float(per_atom.max()) > 5.0

def test_fleck_factor():
    dt = 5000.0
    mesh, ideal_gas = _Solved(_TemperatureLadder(), dt=dt)
    gas = mesh.gas
    planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges, gas.T_gas)
    planck_mean = (mesh.opacity.alpha_abs * planck).sum(dim=1) / planck.sum(dim=1)
    assert tch.allclose(gas.planck_mean_absorption, planck_mean, rtol=1e-10)
    beta = 4.0 * cst.a_rad * gas.T_gas ** 3 / gas.heat_capacity
    expected = 1.0 / (1.0 + beta * cst.c_light * planck_mean * dt)
    assert tch.allclose(gas.fleck_factor, expected, rtol=1e-10)
    assert 0.0 < float(gas.fleck_factor.min()) < 0.5 and float(gas.fleck_factor.max()) <= 1.0
    # A step of zero length gives the factor 1
    mesh, _ = _Solved(_TemperatureLadder(), dt=0.0)
    assert bool((mesh.gas.fleck_factor == 1.0).all())

# Without radiation, the kinetic energy of a cell of a homologous mesh
# decreases as V^(-2/3), so a gas with a constant ionization cools as t^-2
def test_adiabatic_cooling():
    t_start = 10 * 86400.0
    T_start = np.array([1.0e3, 1.0e3, 1.0e5, 1.0e5])
    mesh, atomic_data = PureHydrogenMesh(DENSITY, T_start, n_cells=4, n_bins=200,
                                         flow="homologous", t=t_start)
    _, _, ideal_gas = _Operators(atomic_data)
    ideal_gas(mesh, 0.0)
    for _ in range(3):
        mesh.Advance(0.1 * mesh.t)
        ideal_gas(mesh, 0.0)
    expected = tch.as_tensor(T_start, device=mesh.device) * (t_start / mesh.t) ** 2
    assert float((mesh.gas.T_gas / expected - 1.0).abs().max()) < 1e-4

# The solve uses the gas emission of the step at the new temperature.  Thus
# the gas energy plus that emission is the stored energy plus the absorbed
# energy, and the gas owes the part that the packets did not carry
def test_the_emission_is_implicit_in_the_update():
    dt = 5000.0
    mesh, ideal_gas = _Solved(_TemperatureLadder(), dt=dt)
    gas = mesh.gas
    alpha_abs_emission = mesh.opacity.alpha_abs.clone()
    E_before = _GasEnergy(mesh).clone()
    thermal_emission = rp.emission.ThermalEmission()
    thermal_emission(mesh, dt)
    emission_coefficient, E_emitted = gas.emission_coefficient.clone(), gas.E_emitted.clone()
    emission_old = emission_coefficient * (mesh.opacity.emissivity
                                           * mesh.spectrum.dnu[None, :]).sum(dim=1)
    assert tch.allclose(E_emitted, emission_old, rtol=1e-12)
    assert float(E_emitted.min()) > 0.0
    # Much heat for each second cell.  The other cells cool
    mesh.Require(fields.E_ABSORBED)
    E_absorbed = tch.zeros_like(E_before)
    E_absorbed[::2] = 3.0 * E_before[::2]
    mesh.radiation.E_absorbed = E_absorbed
    T_old = gas.T_gas.clone()
    ideal_gas(mesh, dt)
    planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges, gas.T_gas)
    E_released = emission_coefficient * (alpha_abs_emission * planck).sum(dim=1)
    E_after = _GasEnergy(mesh)
    assert tch.allclose(E_after + E_released, E_before + E_absorbed, rtol=1e-5)
    assert tch.allclose(gas.E_owed, E_released - E_emitted, rtol=1e-5,
                        atol=1e-8 * float(E_before.max()))
    assert bool((gas.T_gas[::2] > T_old[::2]).all())
    assert bool((gas.T_gas[1::2] <= T_old[1::2]).all())
    # A cell that cools releases less than its packets took at the old temperature
    assert bool((E_released[1::2] <= emission_old[1::2]).all())
    assert bool((E_after > 0).all())
    # The operator starts a new record of the emission
    assert float(gas.E_emitted.abs().max()) == 0.0
    assert float(gas.emission_coefficient.abs().max()) == 0.0

# A hot static gas radiates into a vacuum.  The sum of these energies is the
# energy of the gas at the start:
# - the energy of the gas
# - the energy of the packets
# - the energy of the escaped radiation
# - the energy of the emission that the gas owes
def test_energy_is_conserved_through_the_transport():
    n_steps, dt = 8, 2000.0
    mesh, atomic_data = PureHydrogenMesh(DENSITY, 2.0e4, n_cells=8, n_bins=600)
    _, _, ideal_gas = _Operators(atomic_data)
    thermal_emission = rp.emission.ThermalEmission()
    imc = rp.transport.IMC(n_packets={"gas_thermal": 20000})
    sim = rp.Sim(mesh)
    ideal_gas(mesh, dt)
    E_start = float(_GasEnergy(mesh).sum())
    gas = mesh.gas
    for step in range(n_steps):
        if step > 0:
            ideal_gas(mesh, dt)
        thermal_emission(mesh, dt)
        imc(sim, dt)
        mesh.Advance(dt)
        # The gas energy at the solve of this step plus the absorption of the
        # step.  The next solve subtracts the emission of the step
        E_total = (float(_GasEnergy(mesh).sum()) + float(mesh.radiation.E_absorbed.sum())
                   + sim.packets.EnergySum() + sim.observer.E_escaped
                   + float(gas.E_owed.sum()) - float(gas.E_emitted.sum()))
        assert abs(E_total / E_start - 1.0) < 1e-5
    assert float(gas.E_emitted.sum()) > 0.0
    assert float(mesh.radiation.E_absorbed.sum()) > 0.0
    assert sim.observer.E_escaped > 0.0
    assert 5.0e3 < float(gas.T_gas.min()) and float(gas.T_gas.max()) < 2.0e4
