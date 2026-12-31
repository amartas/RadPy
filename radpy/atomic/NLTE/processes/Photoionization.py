import copy
import math
import torch as tch
from .... import constants as cst
from ...BoundFreeCrossSection import BoundFreeSigma

# Largest number of elements of the (levels x frequencies) temporary tensors
# of the weight tables
_WEIGHT_ELEMENT_BUDGET = 8 * 1024 * 1024
# Largest number of levels in one matrix product of the recombination
# coefficients
_RECOMBINATION_LEVELS_PER_PRODUCT = 512
# Largest number of elements of the 64-bit part of a weight table in one
# product
_PRODUCT_ELEMENT_BUDGET = 32 * 1024 * 1024
_SMALLEST_VALUE = 1e-300
# A level with a threshold above this frequency [Hz] (a level of a bare
# nucleus) gets no recombination coefficient
_RECOMBINATION_NU_MAX = 1e19
# Width in ln(nu_threshold) of a group of levels that use one matrix of
# exponentials.  The exponent of the correction for each level is less than
# this value times h nu_threshold / kT
_RECOMBINATION_GROUP_WIDTH = 0.01
_EXPONENT_MAX = 700.0

class ScaledTable:
    """
    A table (n_rows, n_columns) of 64-bit values, held as 32-bit rows and one
    64-bit scale for each row.  The values of a row have a small range, and the
    rows have a very large range.
    """

    def __init__(self, n_rows, n_columns, device, dtype):
        self.n_rows, self.n_columns = int(n_rows), int(n_columns)
        self.rows = tch.zeros((self.n_rows, self.n_columns), device=device, dtype=tch.float32)
        self.scale = tch.ones((self.n_rows,), device=device, dtype=dtype)

    def To(self, device):
        """The same table on a different device."""
        table = copy.copy(self)
        table.rows, table.scale = self.rows.to(device), self.scale.to(device)
        return table

    def Put(self, row_slice, values):
        """Store the 64-bit values (n, n_columns) of the rows `row_slice`."""
        scale = values.abs().amax(dim=1).clamp_min(_SMALLEST_VALUE)
        self.scale[row_slice] = scale
        self.rows[row_slice] = (values / scale[:, None]).to(tch.float32)

    def Row(self, row):
        """(n_columns,) 64-bit values of one row."""
        return self.rows[row].to(self.scale.dtype) * self.scale[row]

    def Product(self, field):
        """
        (n_cells, n_rows) product of `field` (n_cells, n_columns) with the
        transpose of the table, in 64-bit floats.
        """
        n_cells = field.shape[0]
        product = tch.empty((n_cells, self.n_rows), device=field.device, dtype=field.dtype)
        rows_per_chunk = max(1, _PRODUCT_ELEMENT_BUDGET // max(1, self.n_columns))
        for first in range(0, self.n_rows, rows_per_chunk):
            rows = slice(first, min(self.n_rows, first + rows_per_chunk))
            product[:, rows] = ((field @ self.rows[rows].to(field.dtype).T)
                                * self.scale[rows][None, :])
        return product

def PhotoionizationWeights(atomic_data, table, nu_threshold, spectrum, dln_nu):
    """
    Integrals of the photoionization cross section of each level across each
    frequency bin
        W[l, b] = integral of sigma_l(nu) / (h nu) dnu.
    The photoionization rate of the level is 4 pi sum_b W[l, b] J_nu[b].

    The integral of a bin starts at the larger of the bin edge and the
    threshold.  It uses the trapezoid rule on intervals with equal steps in
    ln(nu), which are not larger than dln_nu.

    The bound-free opacity uses the cross section at the center of each bin. A
    bin with its center below the threshold of a level is thus transparent for
    that level, and its J_nu holds mostly radiation that came from below the
    threshold.  The weight of the part of this bin above the threshold goes to
    the next bin, whose J_nu is the radiation of the continuum.

    Parameters
    ----------
    atomic_data : AtomicData
    table : tch.Tensor
        (n_levels,) photoionization table of each level, or -1.
    nu_threshold : tch.Tensor
        (n_levels,) threshold frequency [Hz].
    spectrum : SpectrumGrid
    dln_nu : float

    Returns
    -------
    ScaledTable
        (n_levels, n_bins) [cm^2 erg^-1]
    """
    n_levels, n_bins = int(table.numel()), spectrum.n_bins
    device, dtype = nu_threshold.device, nu_threshold.dtype
    nu_edges = spectrum.nu_edges
    widest_bin = float(tch.log(nu_edges[1:] / nu_edges[:-1]).max())
    n_steps = max(2, int(math.ceil(widest_bin / dln_nu)))
    weights = ScaledTable(n_levels, n_bins, device, dtype)
    fraction = tch.arange(n_steps + 1, device=device, dtype=dtype) / n_steps
    levels_per_chunk = max(1, _WEIGHT_ELEMENT_BUDGET // (n_bins * (n_steps + 1)))
    for first in range(0, n_levels, levels_per_chunk):
        rows = slice(first, min(n_levels, first + levels_per_chunk))
        n_rows = rows.stop - rows.start
        nu_low = tch.maximum(nu_edges[:-1][None, :], nu_threshold[rows][:, None])
        nu_high = nu_edges[1:][None, :].expand(n_rows, n_bins)
        is_above_threshold = nu_low < nu_high
        nu_low = tch.where(is_above_threshold, nu_low, nu_high)
        ratio = nu_high / nu_low
        nu = nu_low[:, :, None] * ratio[:, :, None] ** fraction[None, None, :]
        sigma = BoundFreeSigma(atomic_data, table[rows], nu.reshape(n_rows, -1),
                               nu_threshold[rows]).reshape(n_rows, n_bins, n_steps + 1)
        # d nu / (h nu) = d ln(nu) / h
        step = tch.log(ratio) / n_steps
        weight = ((sigma.sum(dim=-1) - 0.5 * (sigma[..., 0] + sigma[..., -1]))
                  * step / cst.h_planck)
        weight = tch.where(is_above_threshold, weight, tch.zeros_like(weight))
        _MoveThresholdBin(weight, nu_threshold[rows], spectrum)
        weights.Put(rows, weight)
    return weights

def _MoveThresholdBin(weight, nu_threshold, spectrum):
    """
    Move the weight of the bin that holds the threshold to the next bin, for
    each level with a threshold above the center of that bin.
    """
    nu_edges = spectrum.nu_edges
    threshold_bin = tch.bucketize(nu_threshold, nu_edges) - 1
    has_next_bin = (threshold_bin >= 0) & (threshold_bin < spectrum.n_bins - 1)
    threshold_bin = threshold_bin.clamp(0, spectrum.n_bins - 2)
    rows = (has_next_bin & (nu_threshold > nu_edges[threshold_bin])
            & (spectrum.nu[threshold_bin] < nu_threshold)).nonzero(as_tuple=False).squeeze(1)
    if rows.numel() == 0:
        return
    columns = threshold_bin[rows]
    weight[rows, columns + 1] += weight[rows, columns]
    weight[rows, columns] = 0.0

def RecombinationCoefficients(atomic_data, table, nu_threshold, level_weight, parent_weight,
                              log10_T, dln_nu, x_max):
    """
    Coefficients of the spontaneous radiative recombination into each level on
    a grid of log10(T) from the Milne relation with the photoionization cross
    sections:
        alpha_l(T) = g_l / (2 g_+) (h^2 / (2 pi m_e k T))^(3/2) (8 pi / c^2)
                     integral of sigma_l(nu) nu^2 exp(-h (nu - nu_threshold) / k T) dnu
    All levels use one frequency grid with the step dln_nu in ln(nu).  The
    first interval of each level starts at its threshold.  The grid goes to
    x_max kT above the highest threshold at the highest temperature.  The
    function computes the temperature dependence with one matrix product for
    each group of levels with adjacent thresholds.

    Parameters
    ----------
    atomic_data : AtomicData
    table : tch.Tensor
        (n_levels,) photoionization table of each level, or -1.
    nu_threshold : tch.Tensor
        (n_levels,) threshold frequency [Hz].
    level_weight, parent_weight : tch.Tensor
        (n_levels,) statistical weight of the level and of the ground state
        of the next ion.
    log10_T : tch.Tensor
        (n_T,) temperature grid.
    dln_nu : float
    x_max : float

    Returns
    -------
    tch.Tensor
        (n_levels, n_T) [cm^3 s^-1]
    """
    device, dtype = nu_threshold.device, nu_threshold.dtype
    n_levels, n_T = int(table.numel()), int(log10_T.numel())
    kT = cst.kB * 10.0 ** log10_T
    thermal_volume = (cst.h_planck ** 2 / (2.0 * math.pi * cst.m_e * kT)) ** 1.5
    coefficient = tch.zeros((n_levels, n_T), device=device, dtype=dtype)
    has_coefficient = (table >= 0) & (nu_threshold > 0) & (nu_threshold < _RECOMBINATION_NU_MAX)
    if not bool(has_coefficient.any()):
        return coefficient
    nu_first = float(nu_threshold[has_coefficient].min())
    nu_last = (float(nu_threshold[has_coefficient].max())
               + x_max * float(kT.max()) / cst.h_planck)
    n_nu = int(math.ceil(math.log(nu_last / nu_first) / dln_nu)) + 2
    nu = nu_first * tch.exp(dln_nu * tch.arange(n_nu, device=device, dtype=dtype))
    # Trapezoid weights of the frequency grid
    quadrature_weight = tch.zeros_like(nu)
    quadrature_weight[:-1] += 0.5 * (nu[1:] - nu[:-1])
    quadrature_weight[1:] += 0.5 * (nu[1:] - nu[:-1])
    order = has_coefficient.nonzero(as_tuple=False).squeeze(1)
    order = order[tch.argsort(nu_threshold[order])]
    group = tch.floor(tch.log(nu_threshold[order] / nu_first)
                      / _RECOMBINATION_GROUP_WIDTH).to(tch.long)
    group_bounds = tch.cat([
        tch.tensor([0], device=device),
        (group[1:] != group[:-1]).nonzero(as_tuple=False).squeeze(1) + 1,
        tch.tensor([order.numel()], device=device)]).tolist()
    chunks = [(first, min(group_last, first + _RECOMBINATION_LEVELS_PER_PRODUCT))
              for group_first, group_last in zip(group_bounds[:-1], group_bounds[1:])
              for first in range(group_first, group_last, _RECOMBINATION_LEVELS_PER_PRODUCT)]
    for first, last in chunks:
        level = order[first:last]
        nu_threshold_chunk = nu_threshold[level]
        nu_group = float(nu_threshold_chunk.min())
        first_node = int(tch.searchsorted(nu, tch.tensor([nu_group], device=device,
                                                         dtype=dtype)))
        nodes = nu[first_node:]
        sigma = BoundFreeSigma(atomic_data, table[level],
                               nodes[None, :].expand(level.numel(), -1), nu_threshold_chunk)
        integrand = sigma * nodes[None, :] ** 2 * quadrature_weight[first_node:][None, :]
        # The first node above each threshold is the end of an interval that
        # starts at the threshold
        node_above = tch.searchsorted(nodes, nu_threshold_chunk.contiguous()).clamp(
            0, nodes.numel() - 2)
        nu_above = nodes[node_above]
        sigma_above = sigma.gather(1, node_above[:, None]).squeeze(1)
        integrand.scatter_(
            1, node_above[:, None],
            (sigma_above * nu_above ** 2
             * 0.5 * (nodes[node_above + 1] - nu_threshold_chunk))[:, None])
        sigma_threshold = BoundFreeSigma(atomic_data, table[level], nu_threshold_chunk[:, None],
                                         nu_threshold_chunk).squeeze(1)
        threshold_term = (sigma_threshold * nu_threshold_chunk ** 2
                          * 0.5 * (nu_above - nu_threshold_chunk))
        # exp(-h (nu - nu_threshold) / kT) is the product of a matrix for the
        # group and a correction for each level
        exponential = tch.exp(-cst.h_planck * (nodes[:, None] - nu_group) / kT[None, :])
        correction = tch.exp((cst.h_planck * (nu_threshold_chunk[:, None] - nu_group)
                              / kT[None, :]).clamp_max(_EXPONENT_MAX))
        integral = (integrand @ exponential) * correction + threshold_term[:, None]
        coefficient[level] = ((level_weight[level] / (2.0 * parent_weight[level]))[:, None]
                              * thermal_volume[None, :] * (8.0 * math.pi / cst.c_light ** 2)
                              * integral)
    return coefficient

def InterpolateLogT(table, log10_T, T_gas):
    """
    (n_cells, n_rows) values of a table (n_rows, n_T) at the temperatures T_gas
    with a linear interpolation of ln(value) in log10(T).
    """
    log10_T_gas = tch.log10(T_gas.clamp_min(1.0))
    n_T = log10_T.numel()
    node = tch.searchsorted(log10_T, log10_T_gas.contiguous()).clamp(1, n_T - 1)
    weight = ((log10_T_gas - log10_T[node - 1])
              / (log10_T[node] - log10_T[node - 1])).clamp(0.0, 1.0)
    log_low = tch.log(table[:, node - 1].clamp_min(_SMALLEST_VALUE))
    log_high = tch.log(table[:, node].clamp_min(_SMALLEST_VALUE))
    return tch.exp(log_low * (1.0 - weight)[None, :]
                   + log_high * weight[None, :]).T.contiguous()
