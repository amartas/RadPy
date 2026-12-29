import math
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy.transport.IMC import tracking
from tests.support import GraySphere, UniformPackets, SimWithPackets, needs_library

# Phase 3 gate 2: the energy checks of the three border conditions

pytestmark = needs_library
N_PACKETS = 100000
E_EMITTED = 7.0
# Time for light to cross one sphere radius of 1 cm
T_CROSS = 1.0 / cst.c_light

def _PulseSim(mesh, n_packets=N_PACKETS):
    source = rp.emission.SourceSpec("pulse", emission_time="start")
    mesh.DefineSource(source)
    mesh.source.pulse_energy = E_EMITTED * mesh.geometry.volume / mesh.geometry.volume.sum()
    return rp.Sim(mesh), rp.transport.IMC(n_packets={"pulse": n_packets})

# Open border: the escaped energy plus the energy on the mesh is the emitted
# energy
def test_open_border_energy():
    mesh, _ = GraySphere(n_cells=20, kappa_scat=5.0)
    sim, imc = _PulseSim(mesh)
    for _ in range(6):
        imc(sim, 0.5 * T_CROSS)
        mesh.Advance(0.5 * T_CROSS)
        assert abs(sim.packets.EnergySum() + sim.observer.E_escaped - E_EMITTED) < 1e-10
    assert sim.observer.E_escaped > 0.3 * E_EMITTED
    assert sim.border_energy.total["r_outer"] == 0.0
    assert sim.stats["n_escaped"] == sim.observer.n_escaped
    assert bool((sim.packets.shards[0].idx >= 0).all())

# Absorb border: the border tally plus the energy on the mesh is the emitted
# energy, and no radiation escapes
def test_absorb_border_energy():
    mesh, _ = GraySphere(n_cells=20, r_inner=0.3, kappa_scat=5.0)
    mesh.SetBorder("r_outer", "absorb")
    mesh.SetBorder("r_inner", "absorb")
    sim, imc = _PulseSim(mesh)
    for _ in range(6):
        imc(sim, 0.5 * T_CROSS)
        absorbed = sum(sim.border_energy.total.values())
        assert abs(sim.packets.EnergySum() + absorbed - E_EMITTED) < 1e-10
    assert sim.observer.n_escaped == 0
    assert sim.border_energy.total["r_outer"] > sim.border_energy.total["r_inner"] > 0.0
    assert sim.border_energy.last_step["r_outer"] < sim.border_energy.total["r_outer"]
    assert bool((sim.packets.shards[0].idx >= 0).all())

# Reflect border: a closed sphere keeps all of its radiation energy, and the
# radiation field becomes isotropic and uniform
def test_closed_sphere_keeps_its_energy_and_becomes_isotropic():
    mesh, _ = GraySphere(n_cells=20, kappa_scat=3.0)
    mesh.SetBorder("r_outer", "reflect")
    dt = 2.0 * T_CROSS
    # All packets start with the direction of the radius vector
    sim = SimWithPackets(mesh, UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt,
                                              direction="radial"))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(10):
        imc(sim, dt)
        assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
    packets = sim.packets.shards[0]
    assert packets.n == N_PACKETS and sim.observer.n_escaped == 0
    radius = tch.linalg.vector_norm(packets.X, dim=1)
    assert float(radius.max()) < 1.0 + 1e-6
    cos_radial = (packets.X * packets.D).sum(dim=1) / radius
    assert abs(float(cos_radial.mean())) < 0.01
    assert abs(float((cos_radial ** 2).mean()) - 1.0 / 3.0) < 0.01
    assert float(packets.D.mean(dim=0).abs().max()) < 0.01
    # Uniform in volume: the mean of r^3 is 1/2
    assert abs(float((radius ** 3).mean()) - 0.5) < 0.01
    # A uniform isotropic field has J = c u / (4 pi) in each cell
    energy_density = E_EMITTED / (4.0 / 3.0 * math.pi)
    T_expected = (energy_density / cst.a_rad) ** 0.25
    assert float((mesh.radiation.T_rad[5:] / T_expected - 1.0).abs().max()) < 0.03

# Specular reflection in a sphere without matter keeps a uniform isotropic
# field uniform
def test_closed_sphere_without_matter():
    mesh, _ = GraySphere(n_cells=10, kappa_scat=0.0)
    mesh.SetBorder("r_outer", "reflect")
    dt = 3.0 * T_CROSS
    sim = SimWithPackets(mesh, UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(4):
        imc(sim, dt)
    packets = sim.packets.shards[0]
    radius = tch.linalg.vector_norm(packets.X, dim=1)
    assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
    assert abs(float((radius ** 3).mean()) - 0.5) < 0.01
    cos_radial = (packets.X * packets.D).sum(dim=1) / radius
    assert abs(float((cos_radial ** 2).mean()) - 1.0 / 3.0) < 0.01

# A wedge between two reflecting cones is the same problem as the full sphere
def test_reflecting_cones_keep_the_energy_in_a_wedge():
    mesh, _ = GraySphere(n_cells=8, kappa_scat=3.0, phi_borders=[0.6, 1.2, 1.8, 2.4])
    assert mesh.borders["phi_low"] == "reflect" and mesh.borders["phi_high"] == "reflect"
    mesh.SetBorder("r_outer", "reflect")
    dt = 2.0 * T_CROSS
    sim = SimWithPackets(mesh, UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(6):
        imc(sim, dt)
        assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
    packets = sim.packets.shards[0]
    assert packets.n == N_PACKETS
    radius = tch.linalg.vector_norm(packets.X, dim=1)
    polar = tch.arccos((packets.X[:, 2] / radius).clamp(-1.0, 1.0))
    assert float(polar.min()) > 0.6 - 1e-6 and float(polar.max()) < 2.4 + 1e-6
    assert abs(float((radius ** 3).mean()) - 0.5) < 0.01
    # Uniform in the cosine of the polar angle between the two cones
    assert abs(float(tch.cos(polar).mean()) - 0.5 * (math.cos(0.6) + math.cos(2.4))) < 0.01
    T_expected = (E_EMITTED / float(mesh.geometry.volume.sum()) / cst.a_rad) ** 0.25
    assert float((mesh.radiation.T_rad.view(8, 3)[3:] / T_expected - 1.0).abs().max()) < 0.04

# Open cones let the radiation out of a wedge.  The wedge is symmetric about
# the plane z = 0, so the two cones get the same energy
def test_open_cones():
    mesh, _ = GraySphere(n_cells=8, kappa_scat=3.0,
                         phi_borders=[0.6, 1.2, math.pi - 1.2, math.pi - 0.6])
    mesh.SetBorder("phi_low", "open")
    mesh.SetBorder("phi_high", "absorb")
    mesh.SetBorder("r_outer", "reflect")
    dt = 2.0 * T_CROSS
    sim = SimWithPackets(mesh, UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(4):
        imc(sim, dt)
    absorbed = sim.border_energy.total["phi_high"]
    assert absorbed > 0.1 * E_EMITTED and sim.observer.E_escaped > 0.1 * E_EMITTED
    assert abs(absorbed / sim.observer.E_escaped - 1.0) < 0.05
    assert abs(sim.packets.EnergySum() + absorbed + sim.observer.E_escaped - E_EMITTED) < 1e-10

# A packet that comes to the inner sphere after a long path is in the cavity
# after its reflection, because the step into the cell is smaller than the
# step past the face.  The packet must go back into the mesh and must not
# stay in the cavity
def test_reflection_at_a_small_inner_sphere_after_long_paths():
    mesh, _ = GraySphere(n_cells=10, r_inner=0.02, kappa_scat=0.3)
    mesh.SetBorder("r_outer", "reflect")
    dt = 5.0 * T_CROSS
    sim = SimWithPackets(mesh, UniformPackets(mesh, 4 * N_PACKETS, E_EMITTED, 1e15, dt))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(4):
        imc(sim, dt)
    packets = sim.packets.shards[0]
    radius = tch.linalg.vector_norm(packets.X, dim=1)
    assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
    assert float(radius.min()) > 0.02 * (1.0 - 1e-7)
    cell, _ = tracking.TrackerFor(mesh).Locate(mesh, packets.X)
    assert int((cell < 0).sum()) < 1e-4 * packets.n
    assert abs(float((radius ** 3).mean()) - 0.5 * (1.0 + 0.02 ** 3)) < 0.01

def test_the_inner_border_of_a_hollow_sphere_cannot_be_open():
    mesh, _ = GraySphere(n_cells=4, r_inner=0.2, kappa_scat=1.0)
    with pytest.raises(ValueError, match="r_inner"):
        mesh.SetBorder("r_inner", "open")

# The mesh moves between two transport calls, so a border can move across a
# packet.  The packet then gets the condition of that border
@pytest.mark.parametrize("condition", ["absorb", "reflect"])
def test_packets_behind_a_border_after_the_mesh_moved(condition):
    t = 100.0
    velocity_outer = 0.05 * cst.c_light
    mesh, _ = GraySphere(n_cells=10, r_inner=0.5 * velocity_outer * t,
                         r_outer=velocity_outer * t, kappa_scat=0.0, flow="homologous", t=t)
    mesh.SetBorder("r_inner", condition)
    r_inner = float(mesh.geometry.r_borders[0])
    n_packets = 1000
    dt = 1.0
    packets = UniformPackets(mesh, n_packets, E_EMITTED, 1e15, dt)
    # The packets are a small distance outside of the inner sphere and move
    # along the tangent, so the inner sphere moves across them in one step
    radial = tch.nn.functional.normalize(packets.X, dim=1)
    packets.X = radial * (r_inner * (1.0 + 1e-6))
    tangent = tch.linalg.cross(radial, tch.roll(radial, 1, dims=1))
    packets.D = tch.nn.functional.normalize(tangent, dim=1)
    packets.idx = 0
    packets.t_remaining = 0.0
    sim = SimWithPackets(mesh, packets)
    mesh.Advance(dt)
    imc = rp.transport.IMC(n_packets={}, relativity=False)
    imc(sim, dt)
    if condition == "absorb":
        assert sim.packets.n == 0
        assert abs(sim.border_energy.total["r_inner"] - E_EMITTED) < 1e-10
    else:
        assert sim.packets.n == n_packets
        assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
        cell, _ = tracking.TrackerFor(mesh).Locate(mesh, sim.packets.shards[0].X)
        assert bool((cell >= 0).all())

def test_packets_outside_an_open_border_escape_at_the_mesh_time():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=1.0)
    packets = UniformPackets(mesh, 100, E_EMITTED, 1e15, 1.0)
    packets.X = tch.nn.functional.normalize(packets.X, dim=1) * 1.5
    packets.idx = 3
    sim = SimWithPackets(mesh, packets)
    sim.Attach("observer", rp.transport.Observer(mesh.spectrum, keep_packets=True))
    mesh.t = 42.0
    rp.transport.IMC(n_packets={})(sim, 1e-12)
    assert sim.packets.n == 0 and sim.observer.n_escaped == 100
    assert bool((sim.observer.packets[0].t_escape == 42.0).all())
