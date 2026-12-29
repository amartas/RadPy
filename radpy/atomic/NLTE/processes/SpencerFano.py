from dataclasses import dataclass
import math
import torch as tch
from .... import constants as cst
from ....kokkos.Library import PointerKeeper
from .. import Kernel

# Degradation of fast electrons in a gas, and the fraction of their energy
# that goes to each channel.
#
# The solver finds the degradation spectrum y(E) of each cell from the
# integral form of the Spencer-Fano equation (Kozma and Fransson 1992,
# ApJ 390, 602, eq. 7).  radpy_nlte.h gives the equation and its
# discretization.  A fast electron loses energy in three channels:
#
# 1. Ionization.  The atomic data gives the cross section of each ion and the
#    distribution of the energy of the secondary electron.
# 2. Excitation of a line.  The atomic data gives the cross section of each
#    line.
# 3. Coulomb collisions with the thermal electrons, which heat the gas
#    (Kozma and Fransson 1992, eqs. 1 to 3).
#
# An ion or a line without a cross section in the atomic data has no channel.
#
# The source is one electron for each cm^3 and each second, with an energy in
# the top part of the grid.  The results are thus the fraction of the
# deposited energy in each channel, and the rate of each channel for each
# target atom and each unit of the deposition rate.

# The Coulomb logarithm has one form above this electron energy [eV] and one
# form below it
_LOSS_LOGARITHM_ENERGY_SPLIT = 14.0
_LOSS_LOGARITHM_MIN = 0.1
# exp(Euler constant), in the Coulomb logarithm of the slow electrons
_EXP_EULER_GAMMA = 1.7810724179901979
# The source electrons have a uniform distribution of energy from this
# fraction of the largest energy of the grid to that energy
_SOURCE_LOW_FRACTION = 0.97
# Number of energy bins of the lines for the degradation
N_EXCITATION_BINS = 48
# Largest number of lines in one matrix product of the bin cross sections
_LINES_PER_CHUNK = 8192
# Memory of the ionization term for the grid points of one kernel launch
# [bytes]
_IONIZATION_KERNEL_BYTES = 64 * 2 ** 20
_SMALLEST_ENERGY = 1e-30

@dataclass
class IonizationChannels:
    """
    The ions that fast electrons can ionize, and their data.

    Attributes
    ----------
    potential : tch.Tensor
        (n_channels,) ionization potential [eV].
    u : tch.Tensor
        (n_u,) grid of the electron energy in units of the potential.  The
        first point is 1.
    share : tch.Tensor
        (n_share,) grid of the energy of the secondary electron, as a
        fraction of its largest value (E - potential) / 2.
    sigma : tch.Tensor
        (n_channels, n_u) ionization cross section at E = u * potential
        [cm^2].
    cdf : tch.Tensor
        (n_channels, n_u, n_share) cumulative distribution of the energy of
        the secondary electron at E = u * potential.
    """
    potential: tch.Tensor
    u: tch.Tensor
    share: tch.Tensor
    sigma: tch.Tensor
    cdf: tch.Tensor

    @property
    def n_channels(self):
        return int(self.potential.numel())

@dataclass
class ExcitationLines:
    """
    The lines that fast electrons can excite, and their data.

    Attributes
    ----------
    u : tch.Tensor
        (n_u,) grid of the electron energy in units of the line energy.  The
        first point is 1.
    atomic_line : tch.Tensor
        (n_lines,) index of each line in the tensors of the atomic data.
    lower_state, upper_state : tch.Tensor
        (n_lines,) state of the lower and of the upper level in the network.
    energy : tch.Tensor
        (n_lines,) energy of the line [eV].
    sigma : tch.Tensor
        (n_lines, n_u) excitation cross section at E = u * energy [cm^2].
    """
    u: tch.Tensor
    atomic_line: tch.Tensor
    lower_state: tch.Tensor
    upper_state: tch.Tensor
    energy: tch.Tensor
    sigma: tch.Tensor

    @property
    def n_lines(self):
        return int(self.energy.numel())

@dataclass
class SpencerFanoFractions:
    """
    The result of the Spencer-Fano solve for a set of cells.

    Attributes
    ----------
    heating_fraction : tch.Tensor
        (n_cells,) fraction of the deposited energy that heats the thermal
        electrons: 1 minus the two other fractions.
    heating_fraction_direct : tch.Tensor
        (n_cells,) the same fraction from the integral of the Coulomb loss
        (Kozma and Fransson 1992, eq. 8).  The difference from
        heating_fraction is the error of the energy balance on the grid.
    ionization_fraction : tch.Tensor
        (n_cells, n_channels) fraction that goes to the ionization potential
        of each ion.
    excitation_fraction : tch.Tensor
        (n_cells,) fraction that goes to the excitation of all lines.
    ionization_coefficient : tch.Tensor
        (n_cells, n_channels) ionizations in one second for each ion and
        each unit of the deposition rate [cm^3 erg^-1].
    excitation_coefficient : tch.Tensor
        (n_cells, n_output_lines) excitations in one second for each atom in
        the lower level of each output line and each unit of the deposition
        rate [cm^3 erg^-1].
    energy : tch.Tensor
        (n_energy,) grid of the electron energy [eV].
    degradation_spectrum : tch.Tensor
        (n_cells, n_energy) flux of the fast electrons for each unit of
        energy, for a source of one electron in each cm^3 and each second
        [cm^-2 s^-1 eV^-1].
    """
    heating_fraction: tch.Tensor
    heating_fraction_direct: tch.Tensor
    ionization_fraction: tch.Tensor
    excitation_fraction: tch.Tensor
    ionization_coefficient: tch.Tensor
    excitation_coefficient: tch.Tensor
    energy: tch.Tensor
    degradation_spectrum: tch.Tensor

def ReducedGridWeights(u_grid, u):
    """
    Interpolation weights on a grid of the reduced energy u = E / threshold.
    The first point of the grid is the threshold, u = 1.  The interpolation
    is linear in u in the first interval and linear in log10(u - 1) above
    it.

    Parameters
    ----------
    u_grid : tch.Tensor
        (n_u,)
    u : tch.Tensor
        Reduced energies, of each shape.

    Returns
    -------
    node : tch.Tensor
        Lower grid point of each value.
    weight : tch.Tensor
        Weight of the grid point node + 1.
    is_in_grid : tch.Tensor
        False for a value at or below the threshold and for a value above
        the last point.
    """
    log10_grid = tch.log10(u_grid[1:] - 1.0)
    is_in_grid = (u > u_grid[0]) & (u <= u_grid[-1])
    log10_u = tch.log10(u.clamp(u_grid[1], u_grid[-1]) - 1.0)
    upper = tch.searchsorted(log10_grid, log10_u.contiguous()).clamp(1, log10_grid.numel() - 1)
    weight_log = (log10_u - log10_grid[upper - 1]) / (log10_grid[upper] - log10_grid[upper - 1])
    is_first_interval = u < u_grid[1]
    node = tch.where(is_first_interval, tch.zeros_like(upper), upper)
    weight = tch.where(is_first_interval, (u - u_grid[0]) / (u_grid[1] - u_grid[0]),
                       weight_log).clamp(0.0, 1.0)
    return node, weight, is_in_grid

def InterpolateReduced(table, u_grid, u):
    """
    (n_rows, n_values) values of the table (n_rows, n_u) at the reduced
    energies u (n_rows, n_values).  A value outside of the grid gives zero.
    """
    node, weight, is_in_grid = ReducedGridWeights(u_grid, u)
    value = tch.gather(table, 1, node) * (1.0 - weight) + tch.gather(table, 1, node + 1) * weight
    return tch.where(is_in_grid, value, tch.zeros_like(value))

def SecondaryCdfOnGrid(ionization, energy):
    """
    (n_channels, n_energy, n_share) distribution of the energy of the
    secondary electron of each ion at the energies of the grid.  At an
    energy outside of the table, the distribution is uniform.
    """
    n_share = ionization.share.numel()
    node, weight, is_in_grid = ReducedGridWeights(
        ionization.u, energy[None, :] / ionization.potential[:, None])
    node = node[:, :, None].expand(-1, -1, n_share)
    cdf = (tch.gather(ionization.cdf, 1, node) * (1.0 - weight)[:, :, None]
           + tch.gather(ionization.cdf, 1, node + 1) * weight[:, :, None])
    return tch.where(is_in_grid[:, :, None], cdf, ionization.share[None, None, :].expand_as(cdf))

def CoulombLossFunction(energy, n_e):
    """
    (n_cells, n_energy) energy that a fast electron loses to the thermal
    electrons for each unit of path [eV cm^-1] (Kozma and Fransson 1992,
    eqs. 1 to 3).

    The loss is n_e * (2 pi e^4 / E) * L, where L is the Coulomb logarithm:

    - ln(2 E / (hbar omega_p)) above 14 eV
    - ln(m_e v^3 / (exp(Euler constant) e^2 omega_p)) below 14 eV

    omega_p is the plasma frequency of the thermal electrons.

    Parameters
    ----------
    energy : tch.Tensor
        (n_energy,) [eV]
    n_e : tch.Tensor
        (n_cells,) [cm^-3]
    """
    energy_erg = energy[None, :] * cst.ev2erg
    omega_plasma = tch.sqrt(4.0 * math.pi * n_e * cst.e_charge ** 2 / cst.m_e)
    plasmon_energy = cst.hbar * omega_plasma * cst.erg2ev
    logarithm_fast = tch.log(2.0 * energy[None, :] / plasmon_energy[:, None])
    velocity = tch.sqrt(2.0 * energy_erg / cst.m_e)
    logarithm_slow = tch.log(cst.m_e * velocity ** 3
                             / (_EXP_EULER_GAMMA * cst.e_charge ** 2 * omega_plasma[:, None]))
    logarithm = tch.where(energy[None, :] > _LOSS_LOGARITHM_ENERGY_SPLIT, logarithm_fast,
                          logarithm_slow).clamp_min(_LOSS_LOGARITHM_MIN)
    return (n_e[:, None] * 2.0 * math.pi * cst.e_charge ** 4 / energy_erg) * logarithm * cst.erg2ev

def TrapezoidWeights(energy):
    """(n_energy,) weights of the trapezoid rule on the grid."""
    segment_width = energy[1:] - energy[:-1]
    weight = tch.zeros_like(energy)
    weight[:-1] += 0.5 * segment_width
    weight[1:] += 0.5 * segment_width
    return weight

def SegmentAndWeight(energy, value):
    """
    The segment of the grid that holds each value, and the weight for the
    interpolation of a cumulative integral in that segment.  The integral
    from a value to the top of the grid is
    cumulative[segment + 1] * (1 - weight) + cumulative[segment] * weight.

    Returns
    -------
    segment : tch.Tensor
        Lower grid point of the segment, with the shape of `value`.
    weight : tch.Tensor
        (energy[segment + 1] - value) / (segment width), in [0, 1].
    """
    n_energy = energy.numel()
    segment = (tch.searchsorted(energy, value.contiguous(), right=True) - 1).clamp(
        0, n_energy - 2)
    weight = ((energy[segment + 1] - value.clamp(max=energy[-1]))
              / (energy[segment + 1] - energy[segment])).clamp(0.0, 1.0)
    return segment, weight

def ExcitationWindows(energy, bin_energy):
    """
    Positions of the two ends of the excitation window of each bin at each
    grid point.  An electron in the window of the grid point k goes below
    E_k when it excites a line of the bin.  The window goes from the larger
    of E_k and the bin energy to E_k + bin energy.

    The march computes y_k from the grid points above k.  A window end in
    the segment k thus moves to the grid point k + 1:

    - For the top end, the window is narrower than the segment k, and the
      weights of the first segment give all of its integral.
    - For the bottom end, the window starts at the bin energy in the segment
      k, and the part between the bin energy and E_(k + 1) is not in the
      integral.  The cross sections are zero or small there, because the
      electron energy is near to the threshold.

    Parameters
    ----------
    energy : tch.Tensor
        (n_energy,) [eV]
    bin_energy : tch.Tensor
        (n_bins,) [eV]

    Returns
    -------
    dict
        Tensors (n_bins, n_energy - 1) with the names of the arguments of
        the kernel (radpy_nlte.h): window_top_segment, window_top_weight,
        window_bottom_segment, window_bottom_weight, first_segment_weight,
        and first_segment_weight_above.
    """
    n_energy = energy.numel()
    segment_width = energy[1:] - energy[:-1]
    point_above = tch.arange(1, n_energy, device=energy.device)

    def WindowEnd(value):
        segment, weight = SegmentAndWeight(energy, value)
        is_in_segment_of_point = segment < point_above[None, :]
        segment = tch.maximum(segment, point_above[None, :]).clamp(max=n_energy - 2)
        return segment, tch.where(is_in_segment_of_point, tch.ones_like(weight), weight)

    top_segment, top_weight = WindowEnd(
        (energy[:-1][None, :] + bin_energy[:, None]).clamp(max=energy[-1]))
    bottom_segment, bottom_weight = WindowEnd(
        tch.maximum(energy[:-1][None, :], bin_energy[:, None]))
    # The part of a window that starts at E_k in the segment k has the width
    # min(bin energy, segment width).  With a linear y * sigma in the
    # segment, its integral is
    # first_segment_weight * (y sigma)_k + first_segment_weight_above * (y sigma)_(k + 1)
    width = tch.minimum(bin_energy[:, None], segment_width[None, :])
    return dict(
        window_top_segment=top_segment, window_top_weight=top_weight,
        window_bottom_segment=bottom_segment, window_bottom_weight=bottom_weight,
        first_segment_weight=0.5 * width * (2.0 - width / segment_width[None, :]),
        first_segment_weight_above=0.5 * width ** 2 / segment_width[None, :])

def ExcitationBins(line_energy, n_bins=N_EXCITATION_BINS):
    """
    Bins of the line energy with equal steps in the logarithm.  In the
    degradation, all lines of a bin have the energy of the bin.

    Returns
    -------
    bin_energy : tch.Tensor
        (n_bins,) geometric mean of the two edges of each bin [eV].
    line_bin : tch.Tensor
        (n_lines,) bin of each line.
    """
    energy_low, energy_high = float(line_energy.min()), float(line_energy.max())
    if energy_high <= energy_low:
        energy_high = energy_low * 1.001
    edges = tch.logspace(math.log10(energy_low), math.log10(energy_high), n_bins + 1,
                         device=line_energy.device, dtype=line_energy.dtype)
    bin_energy = tch.sqrt(edges[:-1] * edges[1:])
    line_bin = (tch.searchsorted(edges, line_energy.contiguous()) - 1).clamp(0, n_bins - 1)
    return bin_energy, line_bin

def BinSigma(excitation, populations, energy, n_bins, line_bin, lines_per_chunk):
    """
    (n_cells, n_bins, n_energy) excitation cross section of each bin for
    each unit of volume [cm^-1]: the sum of n_lower * sigma(E) of the lines
    of the bin.
    """
    n_cells, n_energy = populations.shape[0], energy.numel()
    bin_sigma = tch.zeros((n_cells, n_bins, n_energy), device=energy.device, dtype=energy.dtype)
    line_order = tch.argsort(line_bin, stable=True)
    for first in range(0, excitation.n_lines, lines_per_chunk):
        lines = line_order[first:first + lines_per_chunk]
        sigma = InterpolateReduced(excitation.sigma[lines].to(energy.dtype), excitation.u,
                                   energy[None, :] / excitation.energy[lines][:, None])
        n_lower = populations[:, excitation.lower_state[lines]]
        bin_of_lines = line_bin[lines]
        for bin_index in bin_of_lines.unique().tolist():
            in_bin = (bin_of_lines == bin_index).nonzero(as_tuple=False).squeeze(1)
            bin_sigma[:, bin_index, :] += n_lower[:, in_bin] @ sigma[in_bin]
    return bin_sigma

def March(energy, trapezoid_weight, source_above, loss_function, ionization_potential,
          energy_available, ionization_sigma, secondary_cdf, share, n_ion, bin_energy,
          bin_sigma, windows):
    """
    Solve the degradation spectrum on the grid from the top down (Kokkos
    kernel, radpy_nlte.h).

    Parameters
    ----------
    energy, trapezoid_weight, source_above : tch.Tensor
        (n_energy,) the grid [eV], the weights of the trapezoid rule, and
        the number of source electrons above each point.
    loss_function : tch.Tensor
        (n_cells, n_energy) [eV cm^-1]
    ionization_potential : tch.Tensor
        (n_channels,) [eV]
    energy_available, ionization_sigma : tch.Tensor
        (n_channels, n_energy) energy minus potential [eV], and the cross
        section [cm^2].
    secondary_cdf : tch.Tensor
        (n_channels, n_energy, n_share)
    share : tch.Tensor
        (n_share,)
    n_ion : tch.Tensor
        (n_cells, n_channels) [cm^-3]
    bin_energy : tch.Tensor
        (n_bins,) [eV]
    bin_sigma : tch.Tensor
        (n_cells, n_bins, n_energy) [cm^-1]
    windows : dict
        The result of ExcitationWindows.

    Returns
    -------
    degradation_spectrum : tch.Tensor
        (n_cells, n_energy)
    bin_cumulative : tch.Tensor
        (n_cells, n_bins, n_energy) integral of the degradation spectrum
        times bin_sigma from each grid point to the top of the grid.
    """
    n_cells, n_energy = loss_function.shape
    n_channels, n_bins = ionization_sigma.shape[0], bin_sigma.shape[1]
    device = energy.device
    float64 = dict(device=device, dtype=tch.float64)
    share_plus_one = 1.0 + share.to(tch.float64)
    n_points_per_launch = max(1, min(n_energy - 1, _IONIZATION_KERNEL_BYTES
                                     // max(1, 8 * n_channels * n_energy)))
    ionization_kernel = tch.empty((max(1, n_points_per_launch * n_channels * n_energy),),
                                  **float64)
    degradation_spectrum = tch.zeros((n_cells, n_energy), **float64)
    bin_cumulative = tch.zeros((n_cells, n_bins, n_energy), **float64)
    keep = PointerKeeper()
    args = Kernel.NlteSpencerFanoArgs()
    args.energy = keep(energy, tch.float64)
    args.segment_width = keep(energy[1:] - energy[:-1], tch.float64)
    args.trapezoid_weight = keep(trapezoid_weight, tch.float64)
    args.source_above = keep(source_above, tch.float64)
    args.loss_function = keep(loss_function, tch.float64)
    args.n_cells, args.n_energy = n_cells, n_energy
    args.n_ions, args.n_share = n_channels, int(share.numel())
    args.ionization_potential = keep(ionization_potential, tch.float64)
    args.energy_available = keep(energy_available, tch.float64)
    args.ionization_sigma = keep(ionization_sigma, tch.float64)
    args.secondary_cdf = keep(secondary_cdf, tch.float64)
    args.share_plus_one = keep(share_plus_one, tch.float64)
    args.log10_share = keep(tch.log10(share_plus_one[1:] - 1.0), tch.float64)
    args.n_ion = keep(n_ion, tch.float64)
    args.n_bins = n_bins
    args.bin_energy = keep(bin_energy, tch.float64)
    args.bin_sigma = keep(bin_sigma, tch.float64)
    args.window_top_segment = keep(windows["window_top_segment"], tch.int64)
    args.window_top_weight = keep(windows["window_top_weight"], tch.float64)
    args.window_bottom_segment = keep(windows["window_bottom_segment"], tch.int64)
    args.window_bottom_weight = keep(windows["window_bottom_weight"], tch.float64)
    args.first_segment_weight = keep(windows["first_segment_weight"], tch.float64)
    args.first_segment_weight_above = keep(windows["first_segment_weight_above"], tch.float64)
    args.n_points_per_launch = n_points_per_launch
    args.ionization_kernel = ionization_kernel.data_ptr()
    args.degradation_spectrum = degradation_spectrum.data_ptr()
    args.bin_cumulative = bin_cumulative.data_ptr()
    Kernel.SpencerFano(args, device)
    return degradation_spectrum, bin_cumulative

@tch.no_grad()
def SolveSpencerFano(n_e, n_ion, ionization, excitation, populations, output_line,
                     n_energy=2400, energy_max=3000.0, energy_min=1.0,
                     lines_per_chunk=_LINES_PER_CHUNK):
    """
    Degradation spectrum of the fast electrons in each cell, and the
    fraction of the deposited energy in each channel.

    Parameters
    ----------
    n_e : tch.Tensor
        (n_cells,) density of the thermal electrons [cm^-3].
    n_ion : tch.Tensor
        (n_cells, n_channels) number density of each ion of `ionization`
        [cm^-3].
    ionization : IonizationChannels or None
        None for no ionization channel.
    excitation : ExcitationLines or None
        None for no excitation channel.
    populations : tch.Tensor
        (n_cells, n_states) number density of each state of the network
        [cm^-3], for the lower levels of the lines.
    output_line : tch.Tensor
        (n_output_lines,) positions in `excitation` of the lines that get an
        excitation coefficient.  All lines of `excitation` are in the
        degradation.
    n_energy : int
        Number of points of the energy grid.
    energy_max, energy_min : float
        Limits of the energy grid [eV].  The source electrons start in the
        top 3 percent of the grid.
    lines_per_chunk : int
        Largest number of lines in one matrix product.

    Returns
    -------
    SpencerFanoFractions
    """
    device, dtype = n_e.device, n_e.dtype
    n_cells = n_e.shape[0]
    energy = tch.logspace(math.log10(energy_min), math.log10(energy_max), n_energy,
                          device=device, dtype=dtype)
    trapezoid_weight = TrapezoidWeights(energy)
    loss_function = CoulombLossFunction(energy, n_e)

    # Ionization: the cross sections and the secondary distributions on the grid
    if ionization is None or ionization.n_channels == 0:
        potential = tch.zeros((0,), device=device, dtype=dtype)
        ionization_sigma = tch.zeros((0, n_energy), device=device, dtype=dtype)
        secondary_cdf = tch.zeros((0, n_energy, 2), device=device, dtype=dtype)
        share = tch.tensor([0.0, 1.0], device=device, dtype=dtype)
        n_ion = tch.zeros((n_cells, 0), device=device, dtype=dtype)
    else:
        potential = ionization.potential
        ionization_sigma = InterpolateReduced(ionization.sigma, ionization.u,
                                              energy[None, :] / potential[:, None])
        secondary_cdf = SecondaryCdfOnGrid(ionization, energy)
        share = ionization.share
    energy_available = (energy[None, :] - potential[:, None]).clamp_min(_SMALLEST_ENERGY)

    # Excitation: the cross section of each bin, and of each output line
    if excitation is None or excitation.n_lines == 0:
        bin_energy = tch.zeros((0,), device=device, dtype=dtype)
        bin_sigma = tch.zeros((n_cells, 0, n_energy), device=device, dtype=dtype)
        output_sigma = tch.zeros((0, n_energy), device=device, dtype=dtype)
    else:
        bin_energy, line_bin = ExcitationBins(excitation.energy)
        bin_sigma = BinSigma(excitation, populations, energy, bin_energy.numel(), line_bin,
                             lines_per_chunk)
        output_sigma = InterpolateReduced(
            excitation.sigma[output_line].to(dtype), excitation.u,
            energy[None, :] / excitation.energy[output_line][:, None])

    source_energy_low = _SOURCE_LOW_FRACTION * energy_max
    source_energy_mean = 0.5 * (1.0 + _SOURCE_LOW_FRACTION) * energy_max
    source_above = ((energy[-1] - energy.clamp(min=source_energy_low))
                    / (energy[-1] - source_energy_low)).clamp(0.0, 1.0)

    degradation_spectrum, bin_cumulative = March(
        energy, trapezoid_weight, source_above, loss_function, potential, energy_available,
        ionization_sigma, secondary_cdf, share, n_ion, bin_energy, bin_sigma,
        ExcitationWindows(energy, bin_energy))

    # Number of ionizations of each ion and of excitations of each output
    # line for each target atom and each source electron
    ionizations = degradation_spectrum @ (ionization_sigma * trapezoid_weight[None, :]).T
    excitations = ((degradation_spectrum * trapezoid_weight[None, :])
                   @ output_sigma.T).clamp_min(0.0)
    ionization_fraction = n_ion * potential[None, :] * ionizations / source_energy_mean
    if bin_energy.numel() > 0:
        # All electrons above the energy of a bin can excite its lines
        segment, weight = SegmentAndWeight(energy, bin_energy.clamp(max=energy[-1]))
        index = segment[None, :, None].expand(n_cells, -1, 1)
        excitations_of_bin = (
            tch.gather(bin_cumulative, 2, index + 1).squeeze(2) * (1.0 - weight)[None, :]
            + tch.gather(bin_cumulative, 2, index).squeeze(2) * weight[None, :])
        excitation_fraction = (bin_energy[None, :] * excitations_of_bin).sum(dim=1) \
            / source_energy_mean
    else:
        excitation_fraction = tch.zeros_like(n_e)
    heating_fraction = (1.0 - excitation_fraction - ionization_fraction.sum(dim=1)).clamp(0.0, 1.0)
    # The Coulomb loss on the grid, and the energy of the electrons that go
    # below the grid through the Coulomb loss
    heating_fraction_direct = (
        (degradation_spectrum * loss_function * trapezoid_weight[None, :]).sum(dim=1)
        + energy[0] * degradation_spectrum[:, 0] * loss_function[:, 0]) / source_energy_mean
    source_energy_erg = source_energy_mean * cst.ev2erg
    return SpencerFanoFractions(
        heating_fraction=heating_fraction, heating_fraction_direct=heating_fraction_direct,
        ionization_fraction=ionization_fraction, excitation_fraction=excitation_fraction,
        ionization_coefficient=ionizations / source_energy_erg,
        excitation_coefficient=excitations / source_energy_erg,
        energy=energy, degradation_spectrum=degradation_spectrum)
