import math
import torch as tch
from .. import constants as cst

# Number of terms of the series for the upper Planck integral
PLANCK_SERIES_TERMS = 32
# A bin whose upper edge is below this h nu / kT uses the lower series
PLANCK_X_SWITCH = 2.0
PLANCK_15_OVER_PI4 = 15.0 / math.pi ** 4
# Frequency integral of the Planck function divided by T^4
PLANCK_TOTAL_COEFFICIENT = cst.a_rad * cst.c_light / (4.0 * math.pi)

def Planck(nu, temperature):
    """
    Planck function B_nu(T).

    Parameters
    ----------
    nu : tch.Tensor
        (n_nu,) frequencies [Hz].
    temperature : tch.Tensor
        (n_T,) temperatures [K], or a scalar tensor.

    Returns
    -------
    tch.Tensor
        (n_T, n_nu) specific intensity [erg s^-1 cm^-2 Hz^-1 sr^-1].
    """
    if temperature.ndim == 0:
        temperature = temperature[None]
    log_prefactor = (math.log(2.0 * cst.h_planck) + 3.0 * tch.log(nu)
                     - 2.0 * math.log(cst.c_light))
    # The clamp prevents an overflow of the exponential
    exponent = (cst.h_planck * nu[None, :]
                / (cst.kB * temperature[:, None])).clamp(max=700.0)
    return tch.exp(log_prefactor[None, :]) / tch.expm1(exponent)

# Fraction of the Planck integral above x = h nu / kT, from the series
# sum_n exp(-n x) (x^3 / n + 3 x^2 / n^2 + 6 x / n^3 + 6 / n^4)
def _UpperPlanckFraction(h_nu_over_kT):
    h_nu_over_kT = h_nu_over_kT.clamp(min=0.0, max=1.0e3)
    h_nu_over_kT_squared = h_nu_over_kT * h_nu_over_kT
    h_nu_over_kT_cubed = h_nu_over_kT_squared * h_nu_over_kT
    exp_minus_h_nu_over_kT = tch.exp(-h_nu_over_kT)
    exp_minus_n_h_nu_over_kT = exp_minus_h_nu_over_kT.clone()
    total = tch.zeros_like(h_nu_over_kT)
    for n in range(1, PLANCK_SERIES_TERMS + 1):
        inverse_n = 1.0 / n
        total += exp_minus_n_h_nu_over_kT * (h_nu_over_kT_cubed * inverse_n
                                             + 3.0 * h_nu_over_kT_squared * inverse_n ** 2
                                             + 6.0 * h_nu_over_kT * inverse_n ** 3
                                             + 6.0 * inverse_n ** 4)
        exp_minus_n_h_nu_over_kT *= exp_minus_h_nu_over_kT
    return PLANCK_15_OVER_PI4 * total

# Fraction of the Planck integral below x, from the Bernoulli expansion of
# u^3 / (exp(u) - 1)
def _LowerPlanckFraction(h_nu_over_kT):
    h_nu_over_kT = h_nu_over_kT.clamp(min=0.0)
    h_nu_over_kT_squared = h_nu_over_kT * h_nu_over_kT
    h_nu_over_kT_cubed = h_nu_over_kT_squared * h_nu_over_kT
    series = (
        h_nu_over_kT_cubed / 3.0 - h_nu_over_kT_cubed * h_nu_over_kT / 8.0
        + h_nu_over_kT_cubed * h_nu_over_kT_squared / 60.0
        - h_nu_over_kT_cubed * h_nu_over_kT_squared * h_nu_over_kT_squared / 5040.0
        + h_nu_over_kT_cubed * h_nu_over_kT_cubed * h_nu_over_kT_cubed / 272160.0
        - h_nu_over_kT_cubed * h_nu_over_kT_cubed * h_nu_over_kT_cubed * h_nu_over_kT_squared
        / 13305600.0)
    return PLANCK_15_OVER_PI4 * series

def PlanckFractionPerBin(nu_edges, temperature):
    """
    Fraction of the frequency-integrated Planck function in each bin.

    Parameters
    ----------
    nu_edges : tch.Tensor
        (n_bins + 1,) bin edges [Hz].
    temperature : tch.Tensor
        (n_cells,) temperatures [K].

    Returns
    -------
    tch.Tensor
        (n_cells, n_bins) fractions.  A row sums to one when the bins cover
        the full spectrum.
    """
    x_edges = (cst.h_planck * nu_edges[None, :]
               / (cst.kB * temperature[:, None].clamp_min(1.0)))
    upper = _UpperPlanckFraction(x_edges)
    lower = _LowerPlanckFraction(x_edges)
    fraction_from_upper = upper[:, :-1] - upper[:, 1:]
    fraction_from_lower = lower[:, 1:] - lower[:, :-1]
    use_lower = x_edges[:, 1:] < PLANCK_X_SWITCH
    return tch.where(use_lower, fraction_from_lower,
                     fraction_from_upper).clamp_min(0.0)

def PlanckBinIntegral(nu_edges, temperature):
    """
    Integral of the Planck function B_nu(T) across each bin.

    Returns
    -------
    tch.Tensor
        (n_cells, n_bins) integrals [erg s^-1 cm^-2 sr^-1].
    """
    total = PLANCK_TOTAL_COEFFICIENT * temperature[:, None] ** 4
    return total * PlanckFractionPerBin(nu_edges, temperature)

def PlanckWeightedSum(weights, nu_edges, temperature):
    """
    Sum across the bins of weights times the bin integral of B_nu(T).

    Parameters
    ----------
    weights : tch.Tensor
        (n_cells, n_bins) weights, for example an absorption coefficient.
    nu_edges : tch.Tensor
        (n_bins + 1,) bin edges [Hz].
    temperature : tch.Tensor
        (n_cells,) temperatures [K].

    Returns
    -------
    tch.Tensor
        (n_cells,) weighted sums.
    """
    return (weights * PlanckBinIntegral(nu_edges, temperature)).sum(dim=-1)
