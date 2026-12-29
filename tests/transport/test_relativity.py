import torch as tch
import radpy as rp
from radpy import constants as cst
from tests.support import GraySphere, UniformPackets, SimWithPackets, needs_library

# Phase 3 gate 2: with relativity off, packets on a homologous mesh keep
# their frequency

pytestmark = needs_library
T_START = 1.0e5
VELOCITY_OUTER = 0.1 * cst.c_light
NU_START = 1.0e15
E_START = 3.0

def _Run(relativity, optical_depth, border, radius_fraction=1.0):
    """
    Radiation with one frequency in a homologous sphere with scattering.
    The packets start in the cells inside of radius_fraction * r_outer.
    """
    r_outer = VELOCITY_OUTER * T_START
    mesh, opacity = GraySphere(n_cells=20, r_outer=r_outer, kappa_scat=optical_depth / r_outer,
                               n_bins=400, nu_min=5e14, nu_max=2e15, flow="homologous",
                               t=T_START)
    mesh.SetBorder("r_outer", border)
    dt = 0.05 * T_START
    packets = UniformPackets(mesh, 50000, E_START, NU_START, dt)
    radial = tch.nn.functional.normalize(packets.X, dim=1)
    packets.X = packets.X * radius_fraction
    packets.idx = (tch.linalg.vector_norm(packets.X, dim=1) / r_outer * 20).long().clamp(0, 19)
    sim = SimWithPackets(mesh, packets)
    imc = rp.transport.IMC(n_packets={}, relativity=relativity)
    for _ in range(6):
        imc(sim, dt)
        mesh.Advance(dt)
        # The density decreases with the expansion, so the opacity changes
        opacity(mesh)
    return mesh, sim

def test_relativity_off_keeps_the_frequency_on_a_moving_mesh():
    mesh, sim = _Run(relativity=False, optical_depth=10.0, border="reflect")
    packets = sim.packets.shards[0]
    assert mesh.t > 1.29 * T_START
    assert packets.n == 50000
    assert float((packets.nu.to(tch.float64) / NU_START - 1.0).abs().max()) < 1e-6
    assert abs(sim.packets.EnergySum() / E_START - 1.0) < 1e-10
    # The mean intensity is in the bin of the start frequency only
    J_bins = mesh.radiation.J_nu.sum(dim=0)
    start_bin = int(mesh.spectrum.FindBin(tch.tensor([NU_START], device=mesh.device,
                                                     dtype=tch.float64)))
    assert float(J_bins[start_bin] / J_bins.sum()) > 1.0 - 1e-12

# With relativity on, the expansion does work on the radiation.  Radiation
# that scatters often in a homologous flow cools as 1 / t: the comoving
# frequencies and the comoving energy decrease in that ratio.  The optical
# depth is large and the packets start far from the border, so no packet
# comes to the border
def test_relativity_on_gives_the_redshift_of_the_expansion():
    mesh, sim = _Run(relativity=True, optical_depth=400.0, border="open", radius_fraction=0.4)
    packets = sim.packets.shards[0]
    assert sim.observer.n_escaped == 0 and packets.n == 50000
    velocity = mesh.flow.VelocityAt(packets.X, mesh.t)
    doppler = rp.utils.Relativity.DopplerFactor(packets.D, velocity)
    nu_cmf = packets.nu.to(tch.float64) * doppler
    expected = T_START / mesh.t
    assert abs(float(nu_cmf.mean()) / NU_START / expected - 1.0) < 0.02
    assert abs(float((packets.E * doppler).sum()) / E_START / expected - 1.0) < 0.02
    # The packets move with the flow: they stay in the inner part of the mesh
    radius = tch.linalg.vector_norm(packets.X, dim=1)
    assert float(radius.max() / mesh.geometry.r_borders[-1]) < 0.9

def test_a_static_mesh_does_not_use_the_velocity():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=1.0)
    assert not rp.transport.IMC(n_packets={}).UsesVelocity(mesh)
    moving, _ = GraySphere(n_cells=4, kappa_scat=1.0, flow="homologous", t=1.0)
    assert rp.transport.IMC(n_packets={}).UsesVelocity(moving)
    assert not rp.transport.IMC(n_packets={}, relativity=False).UsesVelocity(moving)
