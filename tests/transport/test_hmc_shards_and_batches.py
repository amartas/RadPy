import numpy as np
import pytest
import torch as tch
import radpy as rp
from tests.support import GraySphere, ShellPackets, SimWithPackets, needs_library
from tests.reference import test_ten_group_outflow as ten_group

# The HMC operator with a packet pool in shards on two or more transport
# devices, and with a pool in host memory that goes to the device in batches,
# gives the result of one pool on the device

pytestmark = needs_library
N_SHARDS = 3
# Small, so that the packets of a pass are in many batches
BATCH_SIZE = 7919
CASES = dict(shards=dict(n_shards=N_SHARDS), batches=dict(batch_size=BATCH_SIZE))

def _Devices(mesh, n_shards):
    return [mesh.device] * n_shards if n_shards > 1 else None

def _CellCounts(sim, n_cells):
    """(n_cells,) number of the packets of all shards in each cell."""
    return sum(tch.bincount(shard.idx.long().cpu(), minlength=n_cells)
               for shard in sim.packets.shards if shard.n > 0).double()

# The diffusing pulse with all pairs in the region
N_PULSE_CELLS, PULSE_CELL_WIDTH, N_PULSE_PACKETS, N_PULSE_STEPS = 150, 2.0, 200000, 40

def _RunPulse(n_shards=1, batch_size=0):
    mesh, _ = GraySphere(n_cells=N_PULSE_CELLS, r_outer=N_PULSE_CELLS * PULSE_CELL_WIDTH,
                         kappa_scat=1.0e3, density=1.0, T_gas=1.0e3, n_bins=100)
    dt = 1.0e-6
    hmc = rp.transport.HMC(
        rp.transport.IMC(n_packets={}, devices=_Devices(mesh, n_shards), batch_size=batch_size),
        rp.transport.DDMC())
    sim = SimWithPackets(mesh, ShellPackets(mesh, N_PULSE_PACKETS, 2.5 * PULSE_CELL_WIDTH,
                                            1.0e3, float(mesh.spectrum.nu[50]), dt),
                         n_shards, batch_size)
    for _ in range(N_PULSE_STEPS):
        hmc(sim, dt)
        mesh.Advance(dt)
    return sim

@pytest.fixture(scope="module")
def pulse_one_pool():
    return _RunPulse()

@pytest.mark.parametrize("case", CASES)
def test_diffusing_pulse(pulse_one_pool, case):
    sim = _RunPulse(**CASES[case])
    pool = sim.packets
    if case == "shards":
        assert pool.multi and pool.n_shards == N_SHARDS
        sizes = [shard.n for shard in pool.shards]
        assert max(sizes) - min(sizes) <= 0.1 * max(sizes) + 2
    else:
        # The packets stay in host memory
        assert pool.shards[0].device == tch.device("cpu")
        assert pool.n > 5 * BATCH_SIZE
    assert pool.n == N_PULSE_PACKETS and abs(pool.EnergySum() / 1.0e3 - 1.0) < 1e-9
    assert sim.stats["n_ddmc_census"] == N_PULSE_PACKETS * N_PULSE_STEPS
    count = _CellCounts(sim, N_PULSE_CELLS)
    count_one_pool = _CellCounts(pulse_one_pool, N_PULSE_CELLS)
    has_packets = (count + count_one_pool) > 200
    assert int(has_packets.sum()) >= 10
    deviation = ((count - count_one_pool) / tch.sqrt(count + count_one_pool))[has_packets]
    print(f"{case}: deviations of the packet counts: largest "
          f"{float(deviation.abs().max()):.2f}, root mean square "
          f"{float(deviation.pow(2).mean().sqrt()):.2f}")
    assert float(deviation.abs().max()) < 5.0
    assert float(deviation.pow(2).mean().sqrt()) < 2.0

# A short run of the ten-group outflow problem (tests/reference)
N_OUTFLOW_STEPS, N_OUTFLOW_PACKETS = 6, 60000

@pytest.fixture(scope="module")
def outflow_one_pool():
    return [ten_group.Run("hmc", N_OUTFLOW_STEPS, N_OUTFLOW_PACKETS, seed=seed)
            for seed in (11, 12)]

@pytest.mark.parametrize("case", CASES)
def test_ten_group_outflow(outflow_one_pool, case):
    keywords = CASES[case]
    mesh_device = rp.settings.ResolveDevice(None)
    run = ten_group.Run("hmc", N_OUTFLOW_STEPS, N_OUTFLOW_PACKETS, seed=13,
                        devices=[mesh_device] * keywords.get("n_shards", 1)
                        if "n_shards" in keywords else None,
                        batch_size=keywords.get("batch_size", 0))
    assert run["stats"]["n_ddmc_packets"] > N_OUTFLOW_PACKETS
    assert run["stats"]["n_ddmc_face"] > 0 and run["stats"]["n_imc_substeps"] > 0
    one_pool, one_pool_second_seed = outflow_one_pool
    # The noise is the difference between two seeds of the run with one pool
    for quantity in ("energy_density", "T_gas"):
        reference = one_pool[quantity][-1]
        signal = reference > 0.05 * reference.max()
        difference = np.abs(run[quantity][-1] / reference - 1.0)[signal].mean()
        noise = np.abs(one_pool_second_seed[quantity][-1] / reference - 1.0)[signal].mean()
        print(f"{case}, {quantity}: mean difference {difference:.4f}, noise {noise:.4f}")
        assert difference < 2.0 * noise + 0.002
    luminosity = [data["luminosity"].sum() for data in (run, one_pool, one_pool_second_seed)]
    difference = abs(luminosity[0] / luminosity[1] - 1.0)
    noise = abs(luminosity[2] / luminosity[1] - 1.0)
    print(f"{case}, luminosity: difference {difference:.4f}, noise {noise:.4f}")
    assert difference < 0.02
