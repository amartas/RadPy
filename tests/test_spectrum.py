import numpy as np
import pytest
import torch as tch
import radpy as rp

DEVICE = "cpu"

def test_log_grid():
    grid = rp.SpectrumGrid(1e14, 1e16, 20, spacing="log", device=DEVICE)
    assert grid.nu_edges.shape == (21,) and grid.nu.shape == (20,) and grid.n_bins == 20
    ratio = grid.nu_edges[1:] / grid.nu_edges[:-1]
    assert tch.allclose(ratio, ratio[0].expand(20), rtol=1e-12)
    assert abs(float(grid.nu_edges[0]) / 1e14 - 1.0) < 1e-12
    assert abs(float(grid.nu_edges[-1]) / 1e16 - 1.0) < 1e-12
    assert tch.allclose(grid.nu, tch.sqrt(grid.nu_edges[:-1] * grid.nu_edges[1:]))
    assert tch.allclose(grid.dnu.sum(), tch.tensor(1e16 - 1e14, dtype=tch.float64))

def test_linear_grid():
    grid = rp.SpectrumGrid(1e14, 3e14, 4, spacing="linear", device=DEVICE)
    assert np.allclose(grid.nu_edges.numpy(), [1e14, 1.5e14, 2e14, 2.5e14, 3e14])
    assert np.allclose(grid.nu.numpy(), [1.25e14, 1.75e14, 2.25e14, 2.75e14])
    assert np.allclose(grid.dnu.numpy(), 0.5e14)

def test_find_bin_and_sample_in_bin():
    grid = rp.SpectrumGrid(1e14, 3e14, 4, spacing="linear", device=DEVICE)
    nu = tch.tensor([0.5e14, 1.2e14, 2.6e14, 9e14], dtype=tch.float64)
    assert grid.FindBin(nu).tolist() == [-1, 0, 3, 4]
    sample = grid.SampleInBin(tch.tensor([0, 3]), tch.tensor([0.5, 0.0], dtype=tch.float64))
    assert np.allclose(sample.numpy(), [1.25e14, 2.5e14])

def test_input_checks():
    with pytest.raises(ValueError, match="spacing"):
        rp.SpectrumGrid(1e14, 1e16, 20, spacing="edges", device=DEVICE)
    with pytest.raises(ValueError, match="nu_min"):
        rp.SpectrumGrid(1e16, 1e14, 20, device=DEVICE)
    with pytest.raises(ValueError, match="bins"):
        rp.SpectrumGrid(1e14, 1e16, 0, device=DEVICE)

@pytest.mark.skipif(not tch.cuda.is_available(), reason="This test needs a CUDA device.")
def test_copy_on_a_different_device():
    grid = rp.SpectrumGrid(1e14, 1e16, 20, device=DEVICE)
    copy = grid.To("cuda:0")
    assert copy.nu_edges.is_cuda and copy.n_bins == 20
    assert grid.To("cuda:0") is copy and copy.To("cpu") is grid
    assert tch.equal(copy.nu_edges.cpu(), grid.nu_edges)
