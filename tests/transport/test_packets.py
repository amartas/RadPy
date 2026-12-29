import pytest
import torch as tch
from radpy.transport.IMC import Packets, PacketPool, PacketFieldSpec, CatPackets
from tests.support import needs_cuda

def _Numbered(n_packets, device="cpu", first=0):
    packets = Packets(n_packets, device=device)
    packets.E = tch.arange(first, first + n_packets, dtype=tch.float64)
    packets.idx = 0
    return packets

def test_new_packets_have_the_standard_fields():
    packets = Packets(5, device="cpu")
    assert packets.n == 5
    assert packets.X.shape == (5, 3) and packets.X.dtype == tch.float64
    assert packets.nu.dtype == tch.float32 and packets.idx.dtype == tch.int32
    assert packets.gamma.dtype == tch.bool
    assert bool((packets.idx == -1).all())
    assert bool(tch.isnan(packets.t_escape).all())

def test_field_write_keeps_the_data_type():
    packets = Packets(3, device="cpu")
    packets.nu = tch.tensor([1.0, 2.0, 3.0], dtype=tch.float64)
    assert packets.nu.dtype == tch.float32
    packets.gamma = True
    assert bool(packets.gamma.all())
    with pytest.raises(AttributeError, match="no field"):
        packets.stokes = 1.0
    with pytest.raises(AttributeError, match="no field"):
        packets.stokes

def test_packet_field_maker():
    packets = Packets(4, device="cpu")
    stokes = PacketFieldSpec("stokes", tch.float32, (3,), fill=0.5)
    assert packets.Require(stokes).shape == (4, 3)
    assert float(packets.stokes.min()) == 0.5
    packets.Require(stokes)
    with pytest.raises(ValueError, match="exists with the data type"):
        packets.Require(PacketFieldSpec("stokes", tch.float64, (3,)))
    selected = packets.Select(tch.tensor([True, False, True, False]))
    assert selected.stokes.shape == (2, 3)

def test_select_slice_and_cat():
    packets = _Numbered(6)
    assert packets.Select(packets.E > 2.5).E.tolist() == [3.0, 4.0, 5.0]
    assert packets.Select(tch.tensor([4, 1])).E.tolist() == [4.0, 1.0]
    assert packets.Slice(1, None, 2).E.tolist() == [1.0, 3.0, 5.0]
    joined = CatPackets([packets, _Numbered(2, first=10)])
    assert joined.E.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 11.0]
    assert CatPackets([]) is None
    assert CatPackets([Packets(0, device="cpu"), packets]).n == 6
    assert packets.EnergySum() == 15.0

def test_pool_refreshes_the_time_of_packets_in_the_mesh():
    pool = PacketPool(["cpu"])
    packets = _Numbered(4)
    packets.idx = tch.tensor([0, 3, -1, -2], dtype=tch.int32)
    packets.t_escape = tch.tensor([float("nan"), 5.0, float("nan"), 7.0])
    pool.Append(packets)
    pool.RefreshTime(2.5)
    assert pool.shards[0].t_remaining.tolist() == [2.5, 0.0, 0.0, 0.0]

# Two or more shards get the packets in turn, so each shard has the same
# distribution of cells
@needs_cuda
def test_pool_gives_packets_to_the_shards_in_turn():
    device = tch.device("cuda", tch.cuda.current_device())
    pool = PacketPool([device] * 3)
    assert pool.multi and pool.n_shards == 3
    pool.Append(_Numbered(10, device=device))
    assert [shard.n for shard in pool.shards] == [4, 3, 3]
    assert pool.shards[1].E.tolist() == [1.0, 4.0, 7.0]
    pool.Append(_Numbered(3, device=device, first=100))
    assert pool.n == 13 and len(pool) == 13
    assert sorted(pool.Gather().E.tolist()) == sorted(list(range(10)) + [100, 101, 102])
    assert pool.EnergySum() == 45.0 + 303.0
    pool.Require(PacketFieldSpec("line", tch.int32, fill=-1))
    assert all(shard.line.shape == (shard.n,) for shard in pool.shards)
    pool.Append(_Numbered(3, device=device))
    assert pool.Gather().line.shape == (16,)

def test_pool_with_shards_keeps_packets_on_the_transport_devices():
    with pytest.raises(ValueError, match="one or more devices"):
        PacketPool([])
    pool = PacketPool(["cpu"], storage_device="cpu")
    assert not pool.multi
