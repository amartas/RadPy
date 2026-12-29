import math
import torch as tch
from radpy import constants as cst
from radpy.utils import Planck as plk
from tests.support import needs_cuda

F64 = tch.float64

def _LogEdges(nu_min, nu_max, n_bins, device="cpu"):
    return tch.logspace(math.log10(nu_min), math.log10(nu_max), n_bins + 1,
                        dtype=F64, device=device)

# The frequency integral of B_nu is sigma_SB T^4 / pi
def test_planck_integral():
    nu_edges = _LogEdges(1e8, 1e20, 2000)
    nu = tch.sqrt(nu_edges[:-1] * nu_edges[1:])
    temperature = tch.tensor([5000.0, 1e4, 1e5], dtype=F64)
    integral = tch.trapezoid(plk.Planck(nu, temperature), x=nu, dim=1)
    expected = cst.sigma_SB * temperature ** 4 / math.pi
    assert float(((integral - expected) / expected).abs().max()) < 1e-2

def test_bin_fractions_sum_to_one():
    nu_edges = _LogEdges(1e6, 1e22, 3000)
    temperature = tch.logspace(2, 8, 61, dtype=F64)
    fraction = plk.PlanckFractionPerBin(nu_edges, temperature)
    assert float((fraction.sum(dim=1) - 1.0).abs().max()) < 1e-5
    assert bool((fraction >= 0.0).all())

# The bin integral agrees with a fine trapezoid integral of B_nu in each bin.
# The test uses only the bins below h nu / kT = 30, because the trapezoid
# integral is not accurate in the far Wien tail.  The lower series stops at
# the x^11 term, which gives a relative error of approximately 2e-5 for a bin
# that ends near h nu / kT = 2
def test_bin_integral_matches_quadrature():
    nu_edges = _LogEdges(1e13, 1e17, 40)
    temperature = tch.tensor([3000.0, 2.0e4, 3.0e5], dtype=F64)
    integral = plk.PlanckBinIntegral(nu_edges, temperature)
    n_sub = 2001
    for bin_index in range(nu_edges.numel() - 1):
        nu = tch.linspace(float(nu_edges[bin_index]), float(nu_edges[bin_index + 1]), n_sub,
                          dtype=F64)
        reference = tch.trapezoid(plk.Planck(nu, temperature), x=nu, dim=1)
        in_range = cst.h_planck * nu_edges[bin_index] / (cst.kB * temperature) < 30.0
        relative = ((integral[:, bin_index] - reference).abs() / reference)[in_range]
        assert relative.numel() == 0 or float(relative.max()) < 5e-5

def test_weighted_sum_matches_dense_sum():
    n_cells, n_bins = 40, 600
    nu_edges = _LogEdges(1e13, 1e17, n_bins)
    temperature = tch.logspace(2, 6, n_cells, dtype=F64)
    weights = (tch.rand(n_cells, n_bins, dtype=F64)
               * 10.0 ** tch.randint(-20, 5, (n_cells, n_bins)))
    dense = (weights * plk.PlanckBinIntegral(nu_edges, temperature)).sum(dim=-1)
    assert tch.allclose(plk.PlanckWeightedSum(weights, nu_edges, temperature), dense,
                        rtol=1e-12, atol=0.0)

@needs_cuda
def test_bin_fractions_agree_between_devices():
    nu_edges = _LogEdges(1e6, 1e22, 3000)
    temperature = tch.logspace(2, 8, 61, dtype=F64)
    host = plk.PlanckFractionPerBin(nu_edges, temperature)
    device = plk.PlanckFractionPerBin(nu_edges.cuda(), temperature.cuda()).cpu()
    signal = host > 1e-280
    assert float(((device - host).abs() / host)[signal].max()) < 1e-10
