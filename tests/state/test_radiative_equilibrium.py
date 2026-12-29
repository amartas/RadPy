import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.utils import Planck as plk
from tests.support import (GraySphere, PureHydrogenMesh, needs_library, needs_atomic_data)

pytestmark = needs_library

def _SetPlanckField(mesh, T_rad):
    mesh.Require(fields.J_NU)
    T_rad = tch.as_tensor(T_rad, device=mesh.device, dtype=tch.float64).expand(mesh.n_cells)
    mesh.radiation.J_nu = (plk.PlanckBinIntegral(mesh.spectrum.nu_edges, T_rad)
                           / mesh.spectrum.dnu[None, :])

# The solve returns the temperature of the Planck field that the gas absorbs
@needs_atomic_data
def test_radiative_equilibrium_recovers_the_planck_temperature():
    T_target = 1.5e4
    mesh, atomic_data = PureHydrogenMesh(1e-12, 8000.0, n_cells=4, n_bins=600)
    lte = rp.atomic.LTE(atomic_data)
    opacity = rp.opacity.TotalOpacity([rp.opacity.BoundFree(atomic_data), rp.opacity.FreeFree(),
                                       rp.opacity.ElectronScattering()])
    lte(mesh)
    opacity(mesh)
    _SetPlanckField(mesh, T_target)
    n_e_cold = mesh.gas.n_e.clone()
    find_T = rp.state.RadiativeEquilibrium(ions_and_levels=lte, opacity=opacity)
    find_T(mesh)
    assert float((mesh.gas.T_gas / T_target - 1.0).abs().max()) < 0.02
    # The operator computed the ionization at the new temperature
    assert bool((mesh.gas.n_e > n_e_cold).all())
    assert find_T.last_report[0].n_iterations > 1

# For a gray gas, the temperature of radiative equilibrium is the radiation
# temperature
def test_gray_gas_gets_the_radiation_temperature():
    mesh, _ = GraySphere(n_cells=6, kappa_abs=3.0, T_gas=2.0e3, n_bins=200, nu_min=1e12,
                         nu_max=1e17)
    T_rad = np.linspace(3.0e3, 3.0e4, 6)
    _SetPlanckField(mesh, T_rad)
    rp.state.RadiativeEquilibrium()(mesh)
    assert float((mesh.gas.T_gas.cpu() / tch.as_tensor(T_rad) - 1.0).abs().max()) < 1e-5

def test_temperature_limits_and_damping():
    def Solve(T_rad, **keywords):
        mesh, _ = GraySphere(n_cells=3, kappa_abs=3.0, T_gas=4.0e3, n_bins=200, nu_min=1e12,
                             nu_max=1e17)
        _SetPlanckField(mesh, T_rad)
        rp.state.RadiativeEquilibrium(**keywords)(mesh)
        return mesh.gas.T_gas.cpu().tolist()

    # A cell without radiation gets T_min
    mesh, _ = GraySphere(n_cells=3, kappa_abs=3.0, T_gas=4.0e3)
    mesh.Require(fields.J_NU)
    rp.state.RadiativeEquilibrium(T_min=250.0)(mesh)
    assert mesh.gas.T_gas.cpu().tolist() == [250.0] * 3
    # The root is outside of the range
    assert Solve(5.0e4, T_max=2.0e4) == pytest.approx([2.0e4] * 3, rel=1e-6)
    assert Solve(1.6e4, T_max_change_factor=2.0) == pytest.approx([8.0e3] * 3, rel=1e-12)
    assert Solve(1.6e4, T_change_damp=0.25) == pytest.approx([7.0e3] * 3, rel=1e-5)
    with pytest.raises(ValueError, match="T_min < T_max"):
        rp.state.RadiativeEquilibrium(T_min=10.0, T_max=1.0)
    with pytest.raises(ValueError, match="root_finder"):
        rp.state.RadiativeEquilibrium(root_finder="newton")

# A solve of blocks of the mesh gives the result of the full mesh
def test_blocks_give_the_same_temperature():
    T_rad = np.linspace(3.0e3, 3.0e4, 8)
    meshes = []
    for n_cells_per_block in (None, 3):
        mesh, _ = GraySphere(n_cells=8, kappa_abs=3.0, T_gas=2.0e3, n_bins=100)
        _SetPlanckField(mesh, T_rad)
        find_T = rp.state.RadiativeEquilibrium()
        if n_cells_per_block is None:
            find_T(mesh)
        else:
            for block in mesh.Blocks(n_cells_per_block):
                find_T(block)
        meshes.append(mesh)
    assert tch.equal(meshes[0].gas.T_gas, meshes[1].gas.T_gas)

# Section 14.2 of the plan: a static gray sphere comes to radiative
# equilibrium.  The radiation starts in one frequency bin.  The operator sets
# the gas temperature from J_nu after each transport step
def test_static_gray_sphere_comes_to_radiative_equilibrium():
    T_equilibrium = 1.0e4
    mesh, opacity = GraySphere(n_cells=10, kappa_abs=5.0, T_gas=3.0e3, n_bins=60)
    mesh.SetBorder("r_outer", "reflect")
    mesh.DefineSource(rp.emission.SourceSpec("initial", spectrum=mesh.spectrum,
                                             emission_time="start"))
    volume = mesh.geometry.volume
    E_total = float(cst.a_rad * T_equilibrium ** 4 * volume.sum())
    mesh.source.initial_energy = cst.a_rad * T_equilibrium ** 4 * volume
    mesh.source.initial_spectrum[:, 50] = 1.0
    sim = rp.Sim(mesh)
    imc = rp.transport.IMC(n_packets={"initial": 600000})
    find_T = rp.state.RadiativeEquilibrium(T_max=1.0e6)
    dt = 2.0 / cst.c_light
    for _ in range(8):
        imc(sim, dt)
        mesh.Advance(dt)
        find_T(mesh)
        opacity(mesh)
    assert abs(sim.packets.EnergySum() / E_total - 1.0) < 1e-10
    assert float((mesh.gas.T_gas / T_equilibrium - 1.0).abs().max()) < 0.02
    J_nu = (mesh.radiation.J_nu * volume[:, None]).sum(dim=0) / volume.sum()
    planck = plk.PlanckBinIntegral(
        mesh.spectrum.nu_edges, tch.tensor([T_equilibrium], device=mesh.device,
                                           dtype=tch.float64))[0] / mesh.spectrum.dnu
    strong = planck > 0.05 * planck.max()
    assert float((J_nu[strong] / planck[strong] - 1.0).abs().max()) < 0.05
