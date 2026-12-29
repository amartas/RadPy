import math
import torch as tch
from radpy import constants as cst
from radpy.utils import Relativity as rel
from radpy.utils import Sampling as smp

N_SAMPLES = 1024
BETA = 0.05
F64 = tch.float64

# BoostToCMF and BoostToLab are inverse functions
def test_boost_round_trip():
    nu = tch.full((N_SAMPLES,), 5e14, dtype=F64)
    D = smp.IsotropicDirections(N_SAMPLES, device="cpu")
    velocity = BETA * cst.c_light * smp.IsotropicDirections(N_SAMPLES, device="cpu")
    nu_cmf, D_cmf = rel.BoostToCMF(nu, D, velocity)
    nu_back, D_back = rel.BoostToLab(nu_cmf, D_cmf, velocity)
    assert float(((nu_back - nu) / nu).abs().max()) < 1e-12
    assert float(tch.linalg.vector_norm(D_back - D, dim=1).max()) < 1e-10

def test_doppler_factor_is_the_frequency_ratio():
    nu = tch.full((N_SAMPLES,), 5e14, dtype=F64)
    D = smp.IsotropicDirections(N_SAMPLES, device="cpu")
    velocity = BETA * cst.c_light * smp.IsotropicDirections(N_SAMPLES, device="cpu")
    nu_cmf, D_cmf = rel.BoostToCMF(nu, D, velocity)
    assert tch.allclose(nu_cmf / nu, rel.DopplerFactor(D, velocity), rtol=1e-13)
    assert tch.allclose(tch.linalg.vector_norm(D_cmf, dim=1),
                        tch.ones(N_SAMPLES, dtype=F64), rtol=1e-13)

# A photon along the velocity has the longitudinal Doppler shift and no
# aberration.  A photon at a right angle has the transverse shift and the
# aberration cos(theta') = -beta
def test_known_shifts():
    lorentz_factor = 1.0 / math.sqrt(1.0 - BETA ** 2)
    velocity = tch.tensor([[0.0, 0.0, BETA * cst.c_light]] * 2, dtype=F64)
    D = tch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=F64)
    nu = tch.tensor([1.0e15, 1.0e15], dtype=F64)
    nu_cmf, D_cmf = rel.BoostToCMF(nu, D, velocity)
    assert abs(float(nu_cmf[0]) / 1e15 - lorentz_factor * (1.0 - BETA)) < 1e-13
    assert abs(float(nu_cmf[1]) / 1e15 - lorentz_factor) < 1e-13
    assert tch.allclose(D_cmf[0], D[0], atol=1e-13)
    assert abs(float(D_cmf[1, 2]) + BETA) < 1e-13

def test_isotropic_directions_have_zero_mean():
    D = smp.IsotropicDirections(200000, device="cpu")
    assert tch.allclose(tch.linalg.vector_norm(D, dim=1),
                        tch.ones(200000, dtype=F64), rtol=1e-12)
    assert float(D.mean(dim=0).abs().max()) < 0.01
    assert abs(float((D[:, 2] ** 2).mean()) - 1.0 / 3.0) < 0.01

def test_optical_depth_samples_are_exponential():
    tau = smp.SampleOpticalDepth(200000, device="cpu")
    assert abs(float(tau.mean()) - 1.0) < 0.02
    assert abs(float((tau > 1.0).double().mean()) - math.exp(-1.0)) < 0.01

def test_cumulative_row_samples_follow_the_weights():
    weights = tch.tensor([[1.0, 0.0, 3.0], [0.0, 5.0, 5.0]], dtype=F64)
    cumulative = tch.cumsum(weights, dim=1)
    n_samples = 100000
    row_index = tch.arange(n_samples) % 2
    column = smp.SampleCumulativeRows(cumulative, row_index,
                                      tch.rand(n_samples, dtype=F64))
    for row in range(2):
        counts = tch.bincount(column[row_index == row], minlength=3).double()
        expected = weights[row] / weights[row].sum()
        assert float((counts / counts.sum() - expected).abs().max()) < 0.01
