import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy.transport.IMC import EmissionTable, EmitSource, PacketBudget, tracking
from radpy.utils import Planck as plk
from tests.support import GraySphere, needs_library

pytestmark = needs_library

def test_packet_budget():
    E_cell = tch.tensor([0.0, 1.0, 3.0, 1e-9, 6.0], dtype=tch.float64)
    count = PacketBudget(E_cell, 1000)
    assert count.tolist() == [0, 100, 300, 1, 600]

def _Emit(mesh, source, n_packets, dt=2.0, use_velocity=True):
    mesh.DefineSource(source)
    return EmitSource(mesh, tracking.TrackerFor(mesh), source, n_packets, dt,
                      EmissionTable(mesh), use_velocity)

def test_thermal_source_packets():
    mesh, _ = GraySphere(n_cells=4, kappa_abs=1.0, T_gas=1e4, n_bins=40)
    source = rp.emission.SourceSpec("heat")
    mesh.DefineSource(source)
    mesh.source.heat_energy = np.array([0.0, 2.0, 0.0, 6.0])
    packets = _Emit(mesh, source, 80000)
    assert packets.n == 80000
    assert abs(packets.EnergySum() - 8.0) < 1e-12
    assert sorted(packets.idx.unique().tolist()) == [1, 3]
    assert int((packets.idx == 1).sum()) == 20000
    cell, _ = tracking.TrackerFor(mesh).Locate(mesh, packets.X)
    assert tch.equal(cell.to(tch.int32), packets.idx)
    assert not bool(packets.gamma.any())
    # The emission times are uniform in the step
    assert 0.0 <= float(packets.t_remaining.min()) and float(packets.t_remaining.max()) <= 2.0
    assert abs(float(packets.t_remaining.mean()) - 1.0) < 0.01
    # The directions are isotropic
    assert float(packets.D.mean(dim=0).abs().max()) < 0.01
    # The frequencies have the distribution of the emissivity, which is the
    # Planck function for a gray opacity
    planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges,
                                   tch.tensor([1e4], device=mesh.device, dtype=tch.float64))[0]
    expected = planck / planck.sum() * packets.n
    counts = tch.bincount(mesh.spectrum.FindBin(packets.nu.to(tch.float64)), minlength=40)
    good = expected > 500
    assert float(((counts[good] - expected[good]).abs() / expected[good]).max()) < 0.12

def test_source_with_its_own_grid():
    mesh, _ = GraySphere(n_cells=3, kappa_scat=1.0)
    grid = rp.SpectrumGrid(1e17, 1e21, 8)
    source = rp.emission.SourceSpec("lines", spectrum=grid, particle="gamma",
                                    emission_time="start")
    mesh.DefineSource(source)
    mesh.source.lines_energy = np.array([1.0, 0.0, 3.0])
    relative_energy = np.zeros((3, 8))
    relative_energy[0, 2] = 1.0
    relative_energy[2, 5] = 3.0
    relative_energy[2, 7] = 1.0
    mesh.source.lines_spectrum = relative_energy
    packets = _Emit(mesh, source, 40000)
    assert bool(packets.gamma.all())
    assert float(packets.t_remaining.min()) == 2.0
    bin_index = grid.To(mesh.device).FindBin(packets.nu.to(tch.float64))
    assert bin_index[packets.idx == 0].unique().tolist() == [2]
    in_last = packets.idx == 2
    assert sorted(bin_index[in_last].unique().tolist()) == [5, 7]
    assert abs(float((bin_index[in_last] == 5).float().mean()) - 0.75) < 0.01
    mesh.source.lines_spectrum = np.zeros((3, 8))
    with pytest.raises(ValueError, match="empty spectrum"):
        _Emit(mesh, source, 10)

def test_a_source_without_energy_makes_no_packets():
    mesh, _ = GraySphere(n_cells=3, kappa_scat=1.0)
    source = rp.emission.SourceSpec("heat")
    assert _Emit(mesh, source, 100) is None
    mesh.source.heat_energy = 1.0
    with pytest.raises(ValueError, match="number of\\s+packets is 0"):
        _Emit(mesh, source, 0)

# A cell with zero emissivity uses the Planck function at T_gas, and a
# uniform distribution when that is also zero
def test_emission_table_of_cells_without_emissivity():
    mesh, _ = GraySphere(n_cells=2, kappa_scat=1.0, T_gas=np.array([1e4, 0.0]), n_bins=30)
    table = EmissionTable(mesh)
    assert bool((table.total > 0).all())
    planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges, mesh.gas.T_gas[:1])[0]
    assert tch.allclose(table.cumulative[0], tch.cumsum(planck, dim=0))
    assert tch.allclose(table.cumulative[1], tch.cumsum(mesh.spectrum.dnu, dim=0))

# The lab energy of a packet has the Doppler factor of its direction.  The
# sum of the comoving energies is the source energy
def test_packets_of_a_moving_mesh_have_lab_frame_energies():
    t = 1.0e5
    mesh, _ = GraySphere(n_cells=5, r_outer=0.1 * cst.c_light * t, kappa_abs=1e-12,
                         flow="homologous", t=t)
    source = rp.emission.SourceSpec("heat", emission_time="start")
    mesh.DefineSource(source)
    mesh.source.heat_energy = 1.0
    packets = _Emit(mesh, source, 100000)
    velocity = mesh.flow.VelocityAt(packets.X, mesh.t)
    doppler = rp.utils.Relativity.DopplerFactor(packets.D, velocity)
    assert abs(float((packets.E * doppler).sum()) - 5.0) < 1e-9
    assert abs(packets.EnergySum() - 5.0) > 1e-4
    mesh.source.heat_energy = 1.0
    static_frame = _Emit(mesh, source, 100000, use_velocity=False)
    assert abs(static_frame.EnergySum() - 5.0) < 1e-9

def test_imc_emits_each_source_and_sets_its_energy_to_zero():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=1.0)
    mesh.DefineSource(rp.emission.SourceSpec("a", emission_time="start"))
    mesh.DefineSource(rp.emission.SourceSpec("b", emission_time="start"))
    mesh.source.a_energy = 1.0
    mesh.source.b_energy = 2.0
    sim = rp.Sim(mesh)
    imc = rp.transport.IMC(n_packets={"a": 1000, "b": rp.transport.PacketRate(5e5)})
    imc(sim, 1e-2)
    assert sim.stats["n_emitted"] == 1000 + 5000
    assert float(mesh.source.a_energy.abs().max()) == 0.0
    assert float(mesh.source.b_energy.abs().max()) == 0.0
    assert abs(sim.packets.EnergySum() + sim.observer.E_escaped - 12.0) < 1e-10
    with pytest.raises(KeyError, match="no entry for the source 'b'"):
        mesh.source.b_energy = 1.0
        rp.transport.IMC(n_packets={"a": 10})(sim, 1e-2)

def test_imc_needs_the_opacity_fields_and_a_spectrum():
    mesh = rp.mesh.Spherical1D([0.0, 1.0])
    with pytest.raises(ValueError, match="AttachSpectrum"):
        rp.transport.IMC(n_packets={})(rp.Sim(mesh), 1.0)
    mesh.AttachSpectrum(rp.SpectrumGrid(1e14, 1e15, 4))
    with pytest.raises(ValueError, match="opacity.alpha_abs"):
        rp.transport.IMC(n_packets={})(rp.Sim(mesh), 1.0)
    with pytest.raises(TypeError, match="dict"):
        rp.transport.IMC(n_packets=1000)
