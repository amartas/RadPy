import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy.transport.IMC import Packets

DEVICE = "cpu"

def _Spectrum():
    return rp.SpectrumGrid(1e14, 1e16, 20, device=DEVICE)

def _Escaped(t_escape, nu=1.1e15, E=1.0, D=(0.0, 0.0, 1.0)):
    t_escape = tch.as_tensor(t_escape, dtype=tch.float32).reshape(-1)
    packets = Packets(int(t_escape.numel()), device=DEVICE)
    packets.t_escape = t_escape
    packets.nu = tch.as_tensor(nu, dtype=tch.float32).expand_as(t_escape)
    packets.E = tch.as_tensor(E, dtype=tch.float64).expand_as(t_escape)
    packets.D = tch.as_tensor(D, dtype=tch.float64).expand(t_escape.numel(), 3)
    packets.idx = -2
    return packets

def test_default_observer_has_one_time_bin_for_all_times():
    observer = rp.transport.Observer(_Spectrum())
    observer.Add(_Escaped([-5.0, 0.0, 1e9], E=2.0))
    energy = observer.Energy()
    assert energy.shape == (1, 1, 1, 20)
    assert energy.sum() == 6.0 and observer.E_escaped == 6.0 and observer.n_escaped == 3
    assert energy[0, 0, 0, 10] == 6.0
    with pytest.raises(ValueError, match="one time bin"):
        observer.Luminosity()

def test_packets_outside_the_frequency_grid_count_only_in_the_total():
    observer = rp.transport.Observer(_Spectrum())
    observer.Add(_Escaped([0.0, 0.0], nu=tch.tensor([1e13, 1.1e15])))
    assert observer.Energy().sum() == 1.0 and observer.E_escaped == 2.0
    assert observer.n_binned == 1

def test_linear_time_bins_grow():
    observer = rp.transport.Observer(_Spectrum(), time_binning="linear", t_min=10.0,
                                     dt_bin=2.0)
    observer.Add(_Escaped([10.5, 13.0, 9.0]))
    assert observer.n_t == 2
    assert observer.Energy()[:, 0, 0, :].sum(axis=1).tolist() == [1.0, 1.0]
    observer.Add(_Escaped([20.0, 25.9]))
    assert observer.n_t == 8
    assert np.allclose(observer.t_edges, 10.0 + 2.0 * np.arange(9))
    per_bin = observer.Energy().sum(axis=(1, 2, 3))
    assert per_bin.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]
    assert np.allclose(observer.BolometricLuminosity(), per_bin / 2.0)
    assert np.allclose(observer.t_centers, 11.0 + 2.0 * np.arange(8))

def test_a_time_range_with_an_end_has_a_constant_number_of_bins():
    observer = rp.transport.Observer(_Spectrum(), time_binning="linear", t_min=0.0,
                                     t_max=10.0, dt_bin=2.5)
    assert observer.n_t == 4
    observer.Add(_Escaped([1.0, 9.9, 10.0, 50.0]))
    assert observer.n_t == 4
    assert observer.Energy().sum(axis=(1, 2, 3)).tolist() == [1.0, 0.0, 0.0, 1.0]
    assert observer.E_escaped == 4.0

def test_log_time_bins():
    observer = rp.transport.Observer(_Spectrum(), time_binning="log", t_min=100.0,
                                     t_max=200.0, dt_fraction=0.05)
    assert observer.n_t == math.ceil(math.log(2.0) / math.log(1.05))
    assert np.allclose(observer.t_edges, 100.0 * 1.05 ** np.arange(observer.n_t + 1))
    assert np.allclose(observer.t_centers, np.sqrt(observer.t_edges[:-1]
                                                   * observer.t_edges[1:]))
    observer.Add(_Escaped([100.0, 104.9, 105.1, 150.0]))
    per_bin = observer.Energy().sum(axis=(1, 2, 3))
    assert per_bin[0] == 2.0 and per_bin[1] == 1.0
    assert per_bin[int(math.log(1.5) / math.log(1.05))] == 1.0
    growing = rp.transport.Observer(_Spectrum(), time_binning="log", t_min=100.0,
                                    dt_fraction=0.05)
    growing.Add(_Escaped([1000.0]))
    assert growing.t_edges[-1] > 1000.0 >= growing.t_edges[-2]
    assert growing.Energy().sum(axis=(1, 2, 3))[-1] == 1.0

def test_direction_bins():
    observer = rp.transport.Observer(_Spectrum(), n_phi=4, n_theta=2, phi_binning="cos")
    directions = tch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.1],
                             [0.0, -1.0, 0.1]], dtype=tch.float64)
    packets = _Escaped([0.0] * 4)
    packets.D = directions
    observer.Add(packets)
    energy = observer.Energy()[0].sum(axis=2)
    assert energy[0].sum() == 1.0 and energy[3].sum() == 1.0
    # cos(phi) = 0.1 is in the second of four bins of equal solid angle.
    # The azimuth of -y is 3 pi / 2, which is in the second azimuth bin
    assert energy[1].tolist() == [1.0, 1.0]
    assert np.allclose(observer.solid_angle.sum(), 4.0 * np.pi)
    assert np.allclose(observer.solid_angle, np.pi / 2.0)

# The luminosity is the energy for each unit of time and frequency for an
# observer who assumes an isotropic source
def test_luminosity_normalization():
    observer = rp.transport.Observer(_Spectrum(), time_binning="linear", t_min=0.0,
                                     t_max=4.0, dt_bin=1.0, n_phi=2, phi_binning="cos")
    observer.Add(_Escaped([0.5, 0.6, 2.5], E=3.0))
    luminosity = observer.Luminosity()
    assert luminosity.shape == (4, 2, 1, 20)
    energy_back = (luminosity * observer.dnu[None, None, None, :]
                   * observer.dt_bins[:, None, None, None]
                   * (observer.solid_angle / (4.0 * np.pi))[None, :, :, None]).sum()
    assert abs(energy_back - 9.0) < 1e-12

def test_keep_packets():
    observer = rp.transport.Observer(_Spectrum(), keep_packets=True)
    observer.Add(_Escaped([1.0, 2.0]))
    observer.Add(_Escaped([3.0]))
    assert [packets.n for packets in observer.packets] == [2, 1]
    assert rp.transport.Observer(_Spectrum()).packets == []

def test_bad_arguments():
    for keywords in (dict(time_binning="linear", t_min=0.0),
                     dict(time_binning="log", t_min=0.0, dt_fraction=0.05),
                     dict(time_binning="log", t_min=1.0, dt_fraction=1.5),
                     dict(time_binning="linear", dt_bin=1.0),
                     dict(time_binning="weeks"), dict(n_phi=0), dict(phi_binning="sin"),
                     dict(time_binning="linear", t_min=5.0, t_max=1.0, dt_bin=1.0)):
        with pytest.raises(ValueError):
            rp.transport.Observer(_Spectrum(), **keywords)
