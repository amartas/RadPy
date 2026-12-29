import math
import torch as tch
from ... import settings as stg

# Below this E / m_e c^2, the exact total cross section loses its leading
# terms to rounding, and a Taylor series replaces it
SERIES_LIMIT = 1e-2

def DifferentialCrossSection(cos_scatter, E_over_m_e):
    """
    Klein-Nishina differential cross section d sigma / d cos(theta), without
    its constant factor, for the photon energy E = E_over_m_e * m_e c^2.
    """
    energy_ratio = 1.0 / (1.0 + E_over_m_e * (1.0 - cos_scatter))
    return 0.5 * energy_ratio * energy_ratio * (1.0 / energy_ratio + energy_ratio - 1.0
                                                + cos_scatter * cos_scatter)

def TotalCrossSection(E_over_m_e):
    """
    Klein-Nishina total cross section divided by the Thomson cross section:

        K(x) = 3/4 ((1 + x) / x^3 (2 x (1 + x) / (1 + 2 x) - ln(1 + 2 x))
                    + ln(1 + 2 x) / (2 x) - (1 + 3 x) / (1 + 2 x)^2)

    with x = E / (m_e c^2).  The Compton scattering coefficient is
    n_e sigma_T K(x).
    """
    E_over_m_e_clamped = E_over_m_e.clamp_min(SERIES_LIMIT)
    log_term = tch.log1p(2.0 * E_over_m_e_clamped)
    one_plus_2_E_over_m_e = 1.0 + 2.0 * E_over_m_e_clamped
    exact = 0.75 * (
        (1.0 + E_over_m_e_clamped)
        / (E_over_m_e_clamped * E_over_m_e_clamped * E_over_m_e_clamped)
        * (2.0 * E_over_m_e_clamped * (1.0 + E_over_m_e_clamped) / one_plus_2_E_over_m_e
           - log_term)
        + log_term / (2.0 * E_over_m_e_clamped)
        - (1.0 + 3.0 * E_over_m_e_clamped) / (one_plus_2_E_over_m_e * one_plus_2_E_over_m_e))
    series = 1.0 + E_over_m_e * (-2.0 + E_over_m_e * (5.2 + E_over_m_e
                                 * (-13.3 + E_over_m_e * (1144.0 / 35.0))))
    return tch.where(E_over_m_e < SERIES_LIMIT, series, exact)

def BuildScatterTable(x_min=1e-4, x_max=100.0, n_x=128, n_cos=4096, n_u=512, device=None,
                      dtype=None):
    """
    Table of the inverse cumulative distribution of the Klein-Nishina
    scattering cosine.

    For each x = E / (m_e c^2) on a grid with a constant ratio, the function
    integrates the differential cross section across cos(theta) with the
    trapezoid rule, and inverts the cumulative distribution at n_u uniform
    probabilities.  A table is much faster than a rejection method on a GPU.

    Parameters
    ----------
    x_min, x_max : float
        Range of x in the table.
    n_x : int
        Number of x values.
    n_cos : int
        Number of cos(theta) points of the integral.
    n_u : int
        Number of probabilities in each row.

    Returns
    -------
    cos_table : tch.Tensor
        (n_x, n_u) cos(theta) at the probability u_k for the energy x_i.
    log_x : tch.Tensor
        (n_x,) ln(x) of the rows.
    """
    device = stg.ResolveDevice(device)
    dtype = dtype or stg.DTYPE
    log_x = tch.linspace(math.log(x_min), math.log(x_max), n_x, device=device, dtype=dtype)
    E_over_m_e = tch.exp(log_x)
    cos_grid = tch.linspace(-1.0, 1.0, n_cos, device=device, dtype=dtype)
    d_cos = 2.0 / (n_cos - 1)
    cross_section = DifferentialCrossSection(cos_grid[None, :], E_over_m_e[:, None])
    interval = 0.5 * (cross_section[:, :-1] + cross_section[:, 1:]) * d_cos
    cumulative = tch.zeros_like(cross_section)
    cumulative[:, 1:] = tch.cumsum(interval, dim=1)
    cumulative = cumulative / cumulative[:, -1:].clamp_min(1e-300)
    probability = tch.linspace(0.0, 1.0, n_u, device=device, dtype=dtype)
    probability = probability[None, :].expand(n_x, -1).contiguous()
    upper = tch.searchsorted(cumulative, probability).clamp(1, n_cos - 1)
    lower = upper - 1
    cumulative_low = tch.gather(cumulative, 1, lower)
    cumulative_high = tch.gather(cumulative, 1, upper)
    weight = (probability - cumulative_low) / (cumulative_high - cumulative_low).clamp_min(1e-30)
    cos_table = (cos_grid[lower] + (cos_grid[upper] - cos_grid[lower]) * weight).clamp(-1.0, 1.0)
    return cos_table, log_x

def SampleScatterCos(E_over_m_e, uniform, cos_table, log_x):
    """
    Scattering cosine for each photon energy from the table of
    BuildScatterTable, with linear interpolation in ln(x) and in the
    probability.

    Parameters
    ----------
    E_over_m_e : tch.Tensor
        (N,) photon energies in units of m_e c^2.
    uniform : tch.Tensor
        (N,) uniform random numbers in [0, 1].
    """
    n_x, n_u = cos_table.shape
    log_x_value = tch.log(E_over_m_e.clamp_min(1e-30)).clamp(log_x[0], log_x[-1])
    row = tch.searchsorted(log_x, log_x_value).clamp(1, n_x - 1)
    row_weight = (log_x_value - log_x[row - 1]) / (log_x[row] - log_x[row - 1]).clamp_min(1e-30)
    column_position = uniform.clamp(0.0, 1.0) * (n_u - 1)
    column = column_position.long().clamp(0, n_u - 2)
    column_weight = column_position - column.to(uniform.dtype)
    cos_low = (cos_table[row - 1, column]
               + (cos_table[row - 1, column + 1] - cos_table[row - 1, column]) * column_weight)
    cos_high = (cos_table[row, column]
                + (cos_table[row, column + 1] - cos_table[row, column]) * column_weight)
    return cos_low + (cos_high - cos_low) * row_weight
