import torch as tch
import radpy as rp
from radpy import fields
from radpy.utils import Planck as plk
from tests.support import PureHydrogenMesh, needs_library, needs_atomic_data

# The HMC operator with the NLTE operator.  A hot static hydrogen gas
# radiates into a vacuum.  The gas is opaque, so the diffusion region holds
# the pairs of all cells.  The source function of the region comes from the
# emissivity of the NLTE populations

pytestmark = [needs_library, needs_atomic_data]
DENSITY = 1e-12
T_GAS_START = 2.0e4
N_CELLS, N_BINS = 8, 600
N_STEPS, DT = 6, 2000.0
N_PACKETS = 20000
# Limit of the number of substeps of an IMC pass.  The IMC run is the
# reference, so each of its packets must complete each step
MAX_SUBSTEPS = 1000000

def _CoolingGas(method):
    """
    Run the gas with the IMC operator ("imc") or the HMC operator ("hmc").
    In each step, the sum of these energies must be the energy of the gas at
    the start:

    - the energy of the gas
    - the energy of the packets
    - the energy of the escaped radiation
    - the energy of the emission that the gas owes

    Returns
    -------
    Sim
    """
    mesh, atomic_data = PureHydrogenMesh(DENSITY, T_GAS_START, n_cells=N_CELLS, n_bins=N_BINS)
    # The mesh is static, so the opacity has no lines, and the rates of the
    # lines use J_nu
    nlte = rp.atomic.NLTE(atomic_data, processes=[
        rp.atomic.CollisionalRates(), rp.atomic.RadiativeRates(use_J_blue=False)])
    opacity = rp.opacity.TotalOpacity([rp.opacity.BoundFree(atomic_data), rp.opacity.FreeFree(),
                                       rp.opacity.ElectronScattering()])
    ideal_gas = rp.state.IdealGas(nlte, opacity, atomic_data)
    thermal_emission = rp.emission.ThermalEmission()
    transport = rp.transport.IMC(n_packets={"gas_thermal": N_PACKETS}, max_substeps=MAX_SUBSTEPS)
    if method == "hmc":
        transport = rp.transport.HMC(transport, rp.transport.DDMC())
    sim = rp.Sim(mesh)
    # The run starts from the LTE state: the start populations are the LTE
    # populations, and the first NLTE solution uses the Planck function of
    # the gas as the radiation field.  With no radiation field, the first
    # solution has much more neutral hydrogen than the LTE state has
    rp.atomic.LTE(atomic_data)(mesh)
    mesh.Require(fields.J_NU)
    mesh.radiation.J_nu = (plk.PlanckBinIntegral(mesh.spectrum.nu_edges, mesh.gas.T_gas)
                           / mesh.spectrum.dnu[None, :])
    ideal_gas(mesh, DT)
    gas = mesh.gas
    E_start = float((gas.E_kinetic + gas.E_ionization).sum())
    E_emitted = 0.0
    for step in range(N_STEPS):
        if step > 0:
            ideal_gas(mesh, DT)
        thermal_emission(mesh, DT)
        E_emitted += float(gas.E_emitted.sum())
        transport(sim, DT)
        mesh.Advance(DT)
        E_total = (float((gas.E_kinetic + gas.E_ionization).sum())
                   + float(mesh.radiation.E_absorbed.sum()) + sim.packets.EnergySum()
                   + sim.observer.E_escaped + float(gas.E_owed.sum())
                   - float(gas.E_emitted.sum()))
        assert abs(E_total / E_start - 1.0) < 1e-5
    assert E_emitted > 0.0 and sim.observer.E_escaped > 0.0
    return sim

def test_hmc_with_nlte_conserves_energy_and_agrees_with_imc(caplog):
    sim = _CoolingGas("hmc")
    reference = _CoolingGas("imc")
    # An IMC pass that stops at its limit writes a warning with this name
    assert "max_substeps" not in caplog.text
    mesh = sim.mesh
    region = mesh.transport.diffusion_region
    T_gas, T_gas_reference = mesh.gas.T_gas, reference.mesh.gas.T_gas
    difference = float((T_gas / T_gas_reference - 1.0).abs().max())
    print(f"{sim.stats['n_ddmc_packets']} packets in the DDMC passes, pairs in the region: "
          f"{int(region.sum())} of {region.numel()}, T_gas {float(T_gas.min()):.0f} to "
          f"{float(T_gas.max()):.0f} K (IMC: {float(T_gas_reference.min()):.0f} to "
          f"{float(T_gas_reference.max()):.0f} K), largest difference {difference:.2e}")
    assert bool(region.any(dim=1).all())
    assert sim.stats["n_ddmc_packets"] > 0
    assert bool(tch.isfinite(mesh.radiation.J_nu).all())
    assert bool((mesh.radiation.J_nu >= 0.0).all())
    assert float(T_gas.max()) < T_GAS_START
    assert difference < 0.02
