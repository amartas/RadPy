import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy.transport.IMC import DeviceMirrors, MeshMirror, tracking
from tests.support import GraySphere, UniformPackets, needs_library

# Phase 5 gate: a packet pool in shards on two or more transport devices, and
# a pool in host memory that goes to the device in batches, give the result
# of one pool on the device

pytestmark = needs_library
N_CELLS = 20
T_START = 2.0 * cst.day2s
DT = 0.25 * cst.day2s
N_STEPS = 4
N_SHARDS = 3
# Small, so that the packets of a step are in many batches
BATCH_SIZE = 137
TOLERANCE = 0.05

def _Run(n_packets, n_shards=1, batch_size=0):
    """
    A gray sphere in homologous expansion with its initial radiation and a
    heat source in one shell, in radiative equilibrium.
    """
    tch.manual_seed(1234)
    r_outer = 1.0e9 * T_START
    mesh, opacity = GraySphere(n_cells=N_CELLS, r_outer=r_outer, kappa_abs=0.1,
                               kappa_scat=0.2, density=1.0e-13, T_gas=1.0e4, n_bins=60,
                               flow="homologous", t=T_START)
    devices = [mesh.device] * n_shards if n_shards > 1 else None
    imc = rp.transport.IMC(n_packets={"initial": n_packets, "heat": n_packets},
                           devices=devices, batch_size=batch_size)
    find_T = rp.state.RadiativeEquilibrium()
    rp.emission.InitialRadiation()(mesh)
    mesh.DefineSource(rp.emission.SourceSpec("heat"))
    sim = rp.Sim(mesh)
    shard_sizes = []
    for _ in range(N_STEPS):
        mesh.source.heat_energy[N_CELLS // 4] = 2.0e44
        imc(sim, DT)
        shard_sizes.append([shard.n for shard in sim.packets.shards])
        mesh.Advance(DT)
        find_T(mesh)
        opacity(mesh)
    return dict(sim=sim, E_escaped=sim.observer.E_escaped, n_escaped=sim.observer.n_escaped,
                T_gas=mesh.gas.T_gas.cpu().numpy(), shard_sizes=shard_sizes,
                E_packets=sim.packets.EnergySum())

@pytest.fixture(scope="module")
def one_pool():
    return _Run(20000)

def test_shards_give_the_result_of_one_pool(one_pool):
    shards = _Run(20000, n_shards=N_SHARDS)
    pool = shards["sim"].packets
    assert pool.multi and pool.n_shards == N_SHARDS
    assert all(len(sizes) == N_SHARDS for sizes in shards["shard_sizes"])
    assert all(len(sizes) == 1 for sizes in one_pool["shard_sizes"])
    home = shards["sim"].mesh.device
    assert all(shard.device == home for shard in pool.shards)
    # The packets go to the shards in turn, so the shards have almost the same
    # number of packets and no shard holds all packets
    for sizes in shards["shard_sizes"]:
        assert max(sizes) - min(sizes) <= 0.1 * max(sizes) + 2
    relative = abs(shards["E_escaped"] / one_pool["E_escaped"] - 1.0)
    print(f"escaped energy, {N_SHARDS} shards / one pool - 1 = {relative:.3%}")
    assert relative < TOLERANCE
    T_ratio = shards["T_gas"] / one_pool["T_gas"]
    assert np.median(np.abs(T_ratio - 1.0)) < 0.02
    assert np.percentile(np.abs(T_ratio - 1.0), 90) < 0.1

def test_batches_give_the_result_of_one_pool(one_pool):
    batches = _Run(1000, batch_size=BATCH_SIZE)
    reference = _Run(1000)
    pool = batches["sim"].packets
    # The packets stay in host memory
    assert pool.shards[0].device == tch.device("cpu")
    assert reference["sim"].packets.shards[0].device.type == "cuda"
    assert pool.n > 5 * BATCH_SIZE
    relative = abs(batches["E_escaped"] / reference["E_escaped"] - 1.0)
    print(f"escaped energy, batches / one pool - 1 = {relative:.3%}")
    assert relative < TOLERANCE
    assert abs(batches["E_escaped"] / one_pool["E_escaped"] - 1.0) < 2.0 * TOLERANCE

# Shards and batches keep the exact energy balance of a static sphere
@pytest.mark.parametrize("keywords", [dict(n_shards=N_SHARDS), dict(batch_size=BATCH_SIZE)],
                         ids=["shards", "batches"])
def test_energy_balance_with_shards_and_batches(keywords):
    mesh, _ = GraySphere(n_cells=10, kappa_scat=4.0)
    n_shards = keywords.get("n_shards", 1)
    imc = rp.transport.IMC(n_packets={"pulse": 5000},
                           devices=[mesh.device] * n_shards if n_shards > 1 else None,
                           batch_size=keywords.get("batch_size", 0))
    mesh.DefineSource(rp.emission.SourceSpec("pulse", emission_time="start"))
    sim = rp.Sim(mesh)
    E_emitted = 0.0
    for _ in range(5):
        mesh.source.pulse_energy = 1.0
        E_emitted += 10.0
        imc(sim, 0.5 / cst.c_light)
        assert abs(sim.packets.EnergySum() + sim.observer.E_escaped - E_emitted) < 1e-9
    assert sim.observer.E_escaped > 0.2 * E_emitted
    assert sim.packets.n + sim.observer.n_escaped == 5 * 5000

def test_the_first_transport_device_is_the_home_device_of_the_mesh():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=1.0)
    with pytest.raises(ValueError, match="home device"):
        rp.transport.IMC(n_packets={}, devices=["cpu"])(rp.Sim(mesh), 1.0)

# A mirror gives the tracking modules the geometry on a second device
def test_mesh_mirror():
    mesh, _ = GraySphere(n_cells=8, r_inner=0.2, kappa_scat=1.0,
                         phi_borders=[0.5, 1.0, 1.5, 2.0])
    packets = UniformPackets(mesh, 2000, 1.0, 1e15, 1.0)
    tracker = tracking.TrackerFor(mesh)
    mirror = MeshMirror(mesh, "cpu")
    assert mirror.geometry.r_borders.device == tch.device("cpu")
    assert mesh.geometry.r_borders.device.type == "cuda"
    assert mirror.n_cells == mesh.n_cells and mirror.borders is mesh.borders
    cell, face = tracker.Locate(mirror, packets.X.cpu())
    assert tch.equal(cell, packets.idx.cpu().long())
    assert tch.equal(cell, tracker.Locate(mesh, packets.X)[0].cpu())
    mirrors = DeviceMirrors()
    assert mirrors.Mesh(mesh, mesh.device) is mesh
    assert isinstance(mirrors.Mesh(mesh, "cpu"), MeshMirror)

# A copy of a tensor on a second device is valid until the tensor changes
def test_device_mirrors_copy_a_tensor_again_only_after_a_change():
    mesh, _ = GraySphere(n_cells=4, kappa_scat=1.0)
    mirrors = DeviceMirrors()
    alpha_scat = mesh.opacity.alpha_scat
    assert mirrors.Tensor(alpha_scat, mesh.device) is alpha_scat
    copy = mirrors.Tensor(alpha_scat, "cpu")
    assert copy.device == tch.device("cpu") and tch.equal(copy, alpha_scat.cpu())
    assert mirrors.Tensor(alpha_scat, "cpu") is copy
    # A field write changes the tensor in place, so the mirror makes a new copy
    mesh.opacity.alpha_scat = 2.0 * alpha_scat
    assert mesh.opacity.alpha_scat is alpha_scat
    new_copy = mirrors.Tensor(alpha_scat, "cpu")
    assert new_copy is not copy and tch.equal(new_copy, alpha_scat.cpu())
    assert mirrors.Tensor(alpha_scat, "cpu") is new_copy
