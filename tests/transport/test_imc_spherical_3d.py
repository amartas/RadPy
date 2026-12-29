import math
import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy.transport.IMC import tracking
from tests.support import GraySphere, UniformPackets, SimWithPackets, needs_library

# IMC transport on the Spherical3D mesh:
# - The kernel keeps each packet in the cell that holds its position
# - The borders of a wedge keep the energy balance
# - A problem with spherical symmetry gives the result of the Spherical1D mesh

pytestmark = needs_library
N_PACKETS = 200000
E_EMITTED = 7.0
# Time for light to cross one sphere radius of 1 cm
T_CROSS = 1.0 / cst.c_light
N_R, N_PHI, N_THETA = 6, 4, 6
FULL_PHI = np.linspace(0.0, math.pi, N_PHI + 1)
FULL_THETA = np.linspace(0.0, 2.0 * math.pi, N_THETA + 1)
# Largest fraction of the packets that can be in a cell that does not hold
# their position.  A packet that goes very near to the polar axis or to the
# center can step across two faces at one time
OTHER_CELL_FRACTION = 1e-4

def _FractionInOtherCell(mesh, packets):
    """
    Fraction of the packets whose position is not in the cell that the kernel
    gives.  Locate is independent of the distance and neighbor functions of
    the kernel.
    """
    cell, _ = tracking.TrackerFor(mesh).Locate(mesh, packets.X)
    return float((cell != packets.idx).double().mean())

def _PulseSim(mesh, n_packets=N_PACKETS):
    mesh.DefineSource(rp.emission.SourceSpec("pulse", emission_time="start"))
    mesh.source.pulse_energy = E_EMITTED * mesh.geometry.volume / mesh.geometry.volume.sum()
    return rp.Sim(mesh), rp.transport.IMC(n_packets={"pulse": n_packets})

# A closed sphere keeps all of its radiation energy, and the radiation field
# becomes isotropic and uniform in the three coordinates.  The packets go
# across the half-plane between the last and the first azimuth cell
def test_closed_sphere_with_a_full_circle_of_azimuth_cells():
    mesh, _ = GraySphere(n_cells=N_R, kappa_scat=3.0, phi_borders=FULL_PHI,
                         theta_borders=FULL_THETA)
    assert mesh.borders == {"r_outer": "open"}
    mesh.SetBorder("r_outer", "reflect")
    dt = 2.0 * T_CROSS
    # All packets start with one direction.  The outer border mirrors such a
    # beam to the line through the center in that direction.  The direction
    # is thus not in a cone or a half-plane of the mesh: on a line where two
    # faces meet, a packet goes across two faces at one point, and the kernel
    # finds only one of them
    packets = UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt)
    beam_direction = tch.nn.functional.normalize(
        tch.tensor([1.0, 0.3, 0.2], dtype=tch.float64), dim=0)
    packets.D = beam_direction.expand(N_PACKETS, 3)
    sim = SimWithPackets(mesh, packets)
    imc = rp.transport.IMC(n_packets={})
    for _ in range(8):
        imc(sim, dt)
        assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
        assert _FractionInOtherCell(mesh, sim.packets.shards[0]) < OTHER_CELL_FRACTION
    packets = sim.packets.shards[0]
    assert packets.n == N_PACKETS and sim.observer.n_escaped == 0
    radius = tch.linalg.vector_norm(packets.X, dim=1)
    assert float(radius.max()) < 1.0 + 1e-6
    cos_radial = (packets.X * packets.D).sum(dim=1) / radius
    assert abs(float(cos_radial.mean())) < 0.01
    assert abs(float((cos_radial ** 2).mean()) - 1.0 / 3.0) < 0.01
    assert float(packets.D.mean(dim=0).abs().max()) < 0.01
    # Uniform in volume:
    # - The mean of r^3 is 1/2
    # - The polar cosine is uniform in [-1, 1]
    # - Each azimuth cell has the same number of packets
    assert abs(float((radius ** 3).mean()) - 0.5) < 0.01
    cos_polar = packets.X[:, 2] / radius
    assert abs(float(cos_polar.mean())) < 0.01
    assert abs(float((cos_polar ** 2).mean()) - 1.0 / 3.0) < 0.01
    in_azimuth_cell = tch.bincount(packets.idx.long() % N_THETA, minlength=N_THETA) / packets.n
    assert float((in_azimuth_cell - 1.0 / N_THETA).abs().max()) < 0.005
    # A uniform isotropic field has J = c u / (4 pi) in each cell
    T_expected = (E_EMITTED / (4.0 / 3.0 * math.pi) / cst.a_rad) ** 0.25
    T_rad = mesh.radiation.T_rad.view(N_R, N_PHI, N_THETA)
    assert float((T_rad[2:] / T_expected - 1.0).abs().max()) < 0.04

# One azimuth cell that is the full circle has no azimuth face, so the mesh
# is the 2D mesh
def test_one_azimuth_cell_is_the_2d_mesh():
    mesh, _ = GraySphere(n_cells=N_R, kappa_scat=3.0, phi_borders=FULL_PHI,
                         theta_borders=[0.0, 2.0 * math.pi])
    mesh.SetBorder("r_outer", "reflect")
    dt = 2.0 * T_CROSS
    sim = SimWithPackets(mesh, UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(4):
        imc(sim, dt)
        assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
        assert _FractionInOtherCell(mesh, sim.packets.shards[0]) < OTHER_CELL_FRACTION
    T_expected = (E_EMITTED / (4.0 / 3.0 * math.pi) / cst.a_rad) ** 0.25
    T_rad = mesh.radiation.T_rad.view(N_R, N_PHI)
    assert float((T_rad[2:] / T_expected - 1.0).abs().max()) < 0.04

# A wedge between two reflecting cones and two reflecting half-planes is the
# same problem as the full sphere
def test_reflecting_wedge_keeps_its_energy():
    phi_borders = [0.6, 1.2, 1.8, 2.4]
    theta_borders = [0.5, 1.0, 1.5, 2.0]
    r_inner = 0.2
    mesh, _ = GraySphere(n_cells=N_R, r_inner=r_inner, kappa_scat=3.0, phi_borders=phi_borders,
                         theta_borders=theta_borders)
    assert all(mesh.borders[name] == "reflect"
               for name in ("r_inner", "phi_low", "phi_high", "theta_low", "theta_high"))
    mesh.SetBorder("r_outer", "reflect")
    dt = 2.0 * T_CROSS
    sim = SimWithPackets(mesh, UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(8):
        imc(sim, dt)
        assert abs(sim.packets.EnergySum() - E_EMITTED) < 1e-10
        assert _FractionInOtherCell(mesh, sim.packets.shards[0]) < OTHER_CELL_FRACTION
    packets = sim.packets.shards[0]
    assert packets.n == N_PACKETS and sim.observer.n_escaped == 0
    assert all(energy == 0.0 for energy in sim.border_energy.total.values())
    radius = tch.linalg.vector_norm(packets.X, dim=1)
    polar = tch.arccos((packets.X[:, 2] / radius).clamp(-1.0, 1.0))
    azimuth = tracking.Spherical_3D.Azimuth(packets.X)
    assert float(radius.min()) > r_inner * (1.0 - 1e-6) and float(radius.max()) < 1.0 + 1e-6
    assert float(polar.min()) > 0.6 - 1e-6 and float(polar.max()) < 2.4 + 1e-6
    assert float(azimuth.min()) > 0.5 - 1e-6 and float(azimuth.max()) < 2.0 + 1e-6
    # Uniform in volume:
    # - in r^3
    # - in the cosine of the polar angle
    # - in the azimuth
    assert abs(float((radius ** 3).mean()) - 0.5 * (1.0 + r_inner ** 3)) < 0.01
    assert abs(float(tch.cos(polar).mean()) - 0.5 * (math.cos(0.6) + math.cos(2.4))) < 0.01
    assert abs(float(azimuth.mean()) - 1.25) < 0.01
    assert abs(float(azimuth.var()) / (1.5 ** 2 / 12.0) - 1.0) < 0.02
    T_expected = (E_EMITTED / float(mesh.geometry.volume.sum()) / cst.a_rad) ** 0.25
    T_rad = mesh.radiation.T_rad.view(N_R, 3, 3)
    assert float((T_rad[2:] / T_expected - 1.0).abs().max()) < 0.04

# An open half-plane and an absorb half-plane let the radiation out of a
# wedge.  The wedge is symmetric about its middle half-plane, so the two
# borders get the same energy
def test_open_and_absorb_half_planes():
    theta_low, theta_high = 0.4, 1.6
    mesh, _ = GraySphere(n_cells=N_R, kappa_scat=3.0, theta_borders=[theta_low, 1.0, theta_high])
    mesh.SetBorder("theta_low", "open")
    mesh.SetBorder("theta_high", "absorb")
    mesh.SetBorder("r_outer", "reflect")
    dt = 2.0 * T_CROSS
    sim = SimWithPackets(mesh, UniformPackets(mesh, N_PACKETS, E_EMITTED, 1e15, dt))
    sim.Attach("observer", rp.transport.Observer(mesh.spectrum, keep_packets=True))
    imc = rp.transport.IMC(n_packets={})
    for _ in range(3):
        imc(sim, dt)
        assert _FractionInOtherCell(mesh, sim.packets.shards[0]) < OTHER_CELL_FRACTION
    absorbed = sim.border_energy.total["theta_high"]
    escaped = sim.observer.E_escaped
    assert absorbed > 0.1 * E_EMITTED and escaped > 0.1 * E_EMITTED
    assert abs(absorbed / escaped - 1.0) < 0.03
    assert abs(sim.packets.EnergySum() + absorbed + escaped - E_EMITTED) < 1e-10
    assert sim.border_energy.total["theta_low"] == 0.0
    assert sim.border_energy.total["r_outer"] == 0.0
    # Each escaped packet is on the half-plane of theta_low, and its
    # direction points out of the wedge
    X = tch.cat([packets.X for packets in sim.observer.packets])
    D = tch.cat([packets.D for packets in sim.observer.packets])
    in_plane = tch.tensor([math.cos(theta_low), math.sin(theta_low), 0.0], dtype=tch.float64)
    outward = tch.tensor([math.sin(theta_low), -math.cos(theta_low), 0.0], dtype=tch.float64)
    assert float((X @ outward).abs().max()) < 1e-8
    assert float((X @ in_plane).min()) > -1e-8
    assert bool((D @ outward > 0.0).all())

# A pulse in a sphere with scattering and an open outer border.  The problem
# has spherical symmetry, so these quantities agree with the 1D mesh:
# - the escaped energy
# - the energy in each shell
# - the directions of the escaped radiation
def test_3d_mesh_gives_the_result_of_the_1d_mesh():
    n_shells, n_steps, n_phi_observer, n_theta_observer = 10, 6, 2, 4

    def Run(mesh):
        sim, imc = _PulseSim(mesh)
        sim.Attach("observer", rp.transport.Observer(
            mesh.spectrum, n_phi=n_phi_observer, n_theta=n_theta_observer, phi_binning="cos"))
        escaped_fraction = []
        for _ in range(n_steps):
            imc(sim, 0.5 * T_CROSS)
            mesh.Advance(0.5 * T_CROSS)
            assert abs(sim.packets.EnergySum() + sim.observer.E_escaped - E_EMITTED) < 1e-10
            escaped_fraction.append(sim.observer.E_escaped / E_EMITTED)
        # Radiation energy of each shell, as the mean in the last time step
        E_cell = cst.a_rad * mesh.radiation.T_rad ** 4 * mesh.geometry.volume
        E_shell = E_cell.view(n_shells, -1).sum(dim=1).cpu().numpy()
        return np.array(escaped_fraction), E_shell, sim

    escaped_1d, E_shell_1d, _ = Run(GraySphere(n_cells=n_shells, kappa_scat=5.0)[0])
    mesh_3d, _ = GraySphere(n_cells=n_shells, kappa_scat=5.0, phi_borders=FULL_PHI,
                            theta_borders=FULL_THETA)
    escaped_3d, E_shell_3d, sim_3d = Run(mesh_3d)
    assert _FractionInOtherCell(mesh_3d, sim_3d.packets.shards[0]) < OTHER_CELL_FRACTION
    assert escaped_1d[0] > 0.05 and 0.5 < escaped_1d[-1] < 0.99
    assert float(np.abs(escaped_3d - escaped_1d).max()) < 0.006
    # The two inner shells have 1/125 of the volume and few packets
    assert float(np.abs(E_shell_3d / E_shell_1d - 1.0)[2:].max()) < 0.06
    # Each direction bin of the observer has the same solid angle
    E_direction = np.asarray(sim_3d.observer.Energy()).sum(axis=(0, 3))
    assert E_direction.shape == (n_phi_observer, n_theta_observer)
    assert float(np.abs(E_direction / E_direction.mean() - 1.0).max()) < 0.03

# Gamma-ray packets on the 3D mesh deposit their energy and continue as
# optical packets
def test_gamma_ray_energy_deposit_on_the_3d_mesh():
    mesh, _ = GraySphere(n_cells=N_R, kappa_scat=0.5, n_bins=30, phi_borders=FULL_PHI,
                         theta_borders=FULL_THETA)
    mesh.AttachComposition(rp.Composition(Z=[28], A=[56]))
    mesh.gas.mass_fraction = 1.0
    mesh.gas.density = 10.0
    rp.opacity.GammaRay()(mesh)
    grid = rp.SpectrumGrid(1e19, 1e21, 10)
    mesh.DefineSource(rp.emission.SourceSpec("decay", spectrum=grid, particle="gamma",
                                             emission_time="start"))
    E_emitted = 3.0
    mesh.source.decay_energy = E_emitted * mesh.geometry.volume / mesh.geometry.volume.sum()
    mesh.source.decay_spectrum[:, 4] = 1.0
    sim = rp.Sim(mesh)
    sim.Attach("observer", rp.transport.Observer(mesh.spectrum, keep_packets=True))
    imc = rp.transport.IMC(n_packets={"decay": 100000})
    dt = 0.5 / cst.c_light
    E_deposited_cell = tch.zeros(mesh.n_cells, device=mesh.device, dtype=tch.float64)
    for _ in range(2):
        imc(sim, dt)
        E_deposited_cell += mesh.radiation.E_gamma_deposited
        assert _FractionInOtherCell(mesh, sim.packets.shards[0]) < OTHER_CELL_FRACTION
    E_deposited = float(E_deposited_cell.sum())
    packets = sim.packets.shards[0]
    assert int(packets.gamma.sum()) > 1000 and int((~packets.gamma).sum()) > 1000
    E_optical_in_mesh = float(packets.E[~packets.gamma].sum())
    E_gamma_escaped = sum(float(escaped.E[escaped.gamma].sum())
                          for escaped in sim.observer.packets)
    E_optical_escaped = sim.observer.E_escaped - E_gamma_escaped
    assert abs((sim.packets.EnergySum() + sim.observer.E_escaped) / E_emitted - 1.0) < 1e-6
    # The deposited energy is the energy that is now in optical packets
    assert abs(E_deposited / (E_optical_in_mesh + E_optical_escaped) - 1.0) < 1e-6
    assert 0.2 * E_emitted < E_deposited < E_emitted
    # The deposit has the symmetry of the source: each azimuth cell has the
    # same part of it
    E_azimuth = E_deposited_cell.view(N_R, N_PHI, N_THETA).sum(dim=(0, 1))
    assert float((E_azimuth / E_azimuth.mean() - 1.0).abs().max()) < 0.05

# A wedge in homologous expansion.  The shell borders move between two
# transport steps, and the cones and the half-planes do not.  Radiation that
# scatters often cools as 1 / t
def test_homologous_wedge_gives_the_redshift_of_the_expansion():
    t_start, nu_start, E_start, n_packets = 1.0e5, 1.0e15, 3.0, 50000
    r_outer = 0.1 * cst.c_light * t_start
    mesh, opacity = GraySphere(n_cells=20, r_outer=r_outer, kappa_scat=400.0 / r_outer,
                               n_bins=400, nu_min=5e14, nu_max=2e15, flow="homologous",
                               t=t_start, phi_borders=[0.6, 1.2, 1.8, 2.4],
                               theta_borders=[0.5, 1.0, 1.5, 2.0])
    dt = 0.05 * t_start
    packets = UniformPackets(mesh, n_packets, E_start, nu_start, dt)
    # The packets start far from the open outer border
    packets.X = packets.X * 0.4
    packets.idx = tracking.Spherical_3D.Locate(mesh, packets.X)[0]
    sim = SimWithPackets(mesh, packets)
    imc = rp.transport.IMC(n_packets={})
    for _ in range(6):
        imc(sim, dt)
        assert _FractionInOtherCell(mesh, sim.packets.shards[0]) < OTHER_CELL_FRACTION
        mesh.Advance(dt)
        # The density decreases with the expansion, so the opacity changes
        opacity(mesh)
    packets = sim.packets.shards[0]
    assert sim.observer.n_escaped == 0 and packets.n == n_packets
    velocity = mesh.flow.VelocityAt(packets.X, mesh.t)
    doppler = rp.utils.Relativity.DopplerFactor(packets.D, velocity)
    expected = t_start / mesh.t
    assert abs(float((packets.nu.to(tch.float64) * doppler).mean()) / nu_start / expected
               - 1.0) < 0.02
    assert abs(float((packets.E * doppler).sum()) / E_start / expected - 1.0) < 0.02
