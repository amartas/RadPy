import math
import torch as tch
from .... import constants as cst
from ....kokkos.Library import PointerKeeper
from ....mesh import StandardFields as fld
from .. import Kernel
from .Photoionization import (PhotoionizationWeights, RecombinationCoefficients,
                              InterpolateLogT)
from .RateProcess import RateProcess, SetLineArgs

# Limit of the exponent of exp(h nu_threshold / kT) in the stimulated
# recombination.  A level above this limit gets no stimulated recombination
_EXPONENT_MAX = 700.0

class RadiativeRates(RateProcess):
    """
    Radiative transitions.

    The process has two parts:

    - Bound-bound: absorption and emission (spontaneous and stimulated) in
      each line.  For a homologous mesh, each rate has the Sobolev escape
      probability beta = (1 - exp(-tau)) / tau:
      R_lu = beta B_lu J and R_ul = beta (A_ul + B_ul J).  For a mesh that
      is not homologous, beta is 1.
    - Bound-free: photoionization from each level into the ground state of
      the next ion, and spontaneous and stimulated recombination from that
      ground state.  The photoionization rate is the sum of J_nu of each
      bin times the integral of the cross section across the bin.  The
      coefficient of the spontaneous recombination comes from the Milne
      relation with the same cross section.

    J of a line is radiation.J_blue of the line when the mesh has this
    field, and radiation.J_nu of the bin of the line if not.  A line with a
    frequency outside the frequency grid has J = 0.

    The Sobolev optical depth depends on the populations.  The process
    gives the linear expansion of each escape probability at the
    populations of the call, so the solve of the rate equations is a
    Newton step.

    Parameters
    ----------
    bound_bound : bool
        Include the lines.
    bound_free : bool
        Include the photoionization and the recombination.
    use_J_blue : bool
        Use radiation.J_blue for the lines when the mesh has this field.
    cross_section_dln_nu : float
        Largest step in ln(nu) of the frequency integrals of the
        photoionization cross sections.
    recombination_log10_T_min, recombination_log10_T_max : float
        Range of the temperature grid of the recombination coefficients.
    recombination_log10_T_step : float
        Step of that grid.
    recombination_x_max : float
        The frequency integral of a recombination coefficient goes to this
        number of kT above the threshold.

    Notes
    -----
    Reads: radiation.J_nu, and radiation.J_blue when the mesh has it.
    """
    name = "radiative"
    reads = (fld.J_NU,)

    def __init__(self, bound_bound=True, bound_free=True, use_J_blue=True,
                 cross_section_dln_nu=5e-4, recombination_log10_T_min=2.0,
                 recombination_log10_T_max=7.0, recombination_log10_T_step=0.05,
                 recombination_x_max=40.0):
        self.bound_bound = bool(bound_bound)
        self.bound_free = bool(bound_free)
        self.use_J_blue = bool(use_J_blue)
        self.cross_section_dln_nu = float(cross_section_dln_nu)
        self.recombination_log10_T_min = float(recombination_log10_T_min)
        self.recombination_log10_T_max = float(recombination_log10_T_max)
        self.recombination_log10_T_step = float(recombination_log10_T_step)
        self.recombination_x_max = float(recombination_x_max)
        self._layout = None
        self._spectrum = None
        self._line_table = None

    def Prepare(self, layout, mesh):
        spectrum = mesh.spectrum
        if spectrum is None:
            raise ValueError("The radiative rates need a frequency grid "
                             "(mesh.AttachSpectrum).")
        if self._layout is not layout or self._spectrum is not spectrum:
            self.MakeTables(layout, spectrum)
            self._layout, self._spectrum = layout, spectrum
            self._line_table = None
        # The column of J for each line: the line in radiation.J_blue, or the
        # frequency bin in radiation.J_nu
        line_table = None
        if self.use_J_blue and mesh.Has(fld.J_BLUE):
            line_table = mesh.axes["lines"].coordinate
            mesh.Require(fld.J_BLUE, owner=type(self).__name__, access="read")
        if line_table is not self._line_table or self.line_J_column is None:
            atomic_line = layout.Lines().atomic_line
            if line_table is None:
                column = self.line_bin
            else:
                table_position = tch.full((layout.atomic_data.n_lines,), -1,
                                          device=layout.device, dtype=tch.long)
                table_position[line_table.atomic_line.to(layout.device)] = tch.arange(
                    line_table.n_lines, device=layout.device)
                column = table_position[atomic_line]
            self.line_J_column = column.to(tch.int32).contiguous()
            self._line_table = line_table
        self.J_line_field = fld.J_NU if line_table is None else fld.J_BLUE

    def MakeTables(self, layout, spectrum):
        """Make the tables of the lines and of the bound-free transitions."""
        data = layout.atomic_data
        device = layout.device
        # Lines
        atomic_line = layout.Lines().atomic_line
        line_nu = data.line_nu[atomic_line]
        self.line_A = data.line_A[atomic_line].contiguous()
        self.line_B_ul = (self.line_A * cst.c_light ** 2
                          / (2.0 * cst.h_planck * line_nu ** 3)).contiguous()
        self.line_weight_ratio = (data.level_weight[data.line_lower_level[atomic_line]]
                                  / data.level_weight[data.line_upper_level[atomic_line]]
                                  ).contiguous()
        # Sobolev optical depth for each unit of time and of the density
        # n_l - n_u g_l / g_u
        self.line_tau_coefficient = (data.line_cross_section[atomic_line]
                                     * cst.c_light / line_nu).contiguous()
        line_bin = spectrum.FindBin(line_nu)
        is_in_grid = (line_nu > spectrum.nu_min) & (line_nu < spectrum.nu_max)
        self.line_bin = tch.where(is_in_grid, line_bin.clamp(0, spectrum.n_bins - 1),
                                  tch.full_like(line_bin, -1))
        self.line_J_column = None
        # Bound-free transitions: the levels that have a ground state of a
        # next stage and a photoionization table
        state = (layout.state_parent >= 0).nonzero(as_tuple=False).squeeze(1)
        state = state[data.level_bound_free_table[layout.state_level[state]] >= 0]
        if not self.bound_free:
            state = state[:0]
        level = layout.state_level[state]
        parent = layout.state_parent[state]
        self.bound_free_state, self.parent_state = state, parent
        self.entry_ionization = layout.Entry(parent, state)
        self.entry_recombination = layout.Entry(state, parent)
        self.nu_threshold = ((data.ion_potential[data.level_ion[level]] - data.level_energy[level])
                             * cst.ev2erg / cst.h_planck).clamp_min(0.0)
        self.level_weight = data.level_weight[level]
        self.parent_weight = layout.state_parent_weight[state]
        table = data.level_bound_free_table[level]
        if self.home is None:
            self.photoionization_weights = PhotoionizationWeights(
                data, table, self.nu_threshold, spectrum, self.cross_section_dln_nu)
        else:
            self.photoionization_weights = self.home.photoionization_weights.To(device)
        n_T = int(round((self.recombination_log10_T_max - self.recombination_log10_T_min)
                        / self.recombination_log10_T_step)) + 1
        self.recombination_log10_T = (
            self.recombination_log10_T_min + self.recombination_log10_T_step
            * tch.arange(n_T, device=device, dtype=self.nu_threshold.dtype))
        if self.home is None:
            self.recombination_coefficient = RecombinationCoefficients(
                data, table, self.nu_threshold, self.level_weight, self.parent_weight,
                self.recombination_log10_T, self.cross_section_dln_nu, self.recombination_x_max)
        else:
            self.recombination_coefficient = self.home.recombination_coefficient.to(device)

    def BytesPerCell(self, layout, mesh):
        n_bound_free = int((layout.state_parent >= 0).sum()) if self.bound_free else 0
        return 8 * (4 * n_bound_free + 2 * mesh.spectrum.n_bins)

    def BlockTerms(self, cells):
        """
        The quantities that depend only on the radiation field and on the
        temperature, for all cells of the block.  The process computes them
        one time for each block.

        Returns
        -------
        dict
            J_line : (n_cells, n_columns) J for the lines.
            photoionization_rate : (n_cells, n_bound_free) [s^-1]
            recombination_coefficient : (n_cells, n_bound_free) rate of the
            spontaneous and stimulated recombination for each ion in the
            ground state of the next stage and each electron [cm^3 s^-1].
        """
        terms = cells.cache.get(self)
        if terms is not None:
            return terms
        block = cells.block
        terms = cells.cache[self] = {}
        if self.bound_bound:
            terms["J_line"] = getattr(block.radiation, self.J_line_field.name).to(
                tch.float64).contiguous()
        if self.bound_free_state.numel() == 0:
            return terms
        J_nu = block.radiation.J_nu.to(tch.float64)
        T_gas = block.gas.T_gas
        kT = cst.kB * T_gas
        weights = self.photoionization_weights
        terms["photoionization_rate"] = 4.0 * math.pi * weights.Product(J_nu)
        # Stimulated recombination: the Milne relation gives its rate as the
        # photoionization rate with J_nu exp(-h nu / kT), times the
        # Saha-Boltzmann ratio of the level to the ground state of the next
        # stage for each electron
        stimulated_integral = 4.0 * math.pi * weights.Product(
            J_nu * tch.exp(-cst.h_planck * self._spectrum.nu[None, :] / kT[:, None]))
        threshold_over_kT = cst.h_planck * self.nu_threshold[None, :] / kT[:, None]
        thermal_volume = (cst.h_planck ** 2 / (2.0 * math.pi * cst.m_e * kT)) ** 1.5
        saha_ratio = ((self.level_weight / (2.0 * self.parent_weight))[None, :]
                      * thermal_volume[:, None])
        stimulated = tch.where(
            threshold_over_kT < _EXPONENT_MAX,
            saha_ratio * tch.exp(threshold_over_kT.clamp_max(_EXPONENT_MAX))
            * stimulated_integral,
            tch.zeros_like(stimulated_integral))
        spontaneous = InterpolateLogT(self.recombination_coefficient,
                                      self.recombination_log10_T, T_gas)
        terms["recombination_coefficient"] = spontaneous + stimulated
        return terms

    def AddLineRates(self, cells, populations, rate_blocks):
        """Add the radiative rates of the lines to the rate matrix (Kokkos kernel)."""
        layout = cells.layout
        lines = layout.Lines()
        if lines.n_lines == 0:
            return
        J_line = self.BlockTerms(cells)["J_line"]
        keep = PointerKeeper()
        args = Kernel.NlteRadiativeLineArgs()
        SetLineArgs(args.lines, keep, cells, rate_blocks, with_source=cells.linearize)
        args.line_A = keep(self.line_A, tch.float64)
        args.line_B_ul = keep(self.line_B_ul, tch.float64)
        args.line_weight_ratio = keep(self.line_weight_ratio, tch.float64)
        args.line_tau_coefficient = keep(self.line_tau_coefficient, tch.float64)
        args.population = keep(populations, tch.float64)
        args.J_line = keep(J_line, tch.float64)
        args.line_J_column = keep(self.line_J_column, tch.int32)
        args.cell_J_row = keep(cells.BlockRows(), tch.int64)
        args.n_J_columns = int(J_line.shape[1])
        args.t_expansion = cells.t_expansion
        Kernel.RadiativeLineRates(args, cells.device)

    def AddRates(self, cells, populations, n_e, rate_blocks):
        if self.bound_bound:
            self.AddLineRates(cells, populations, rate_blocks)
        if self.bound_free_state.numel() > 0:
            terms = self.BlockTerms(cells)
            occupation = cells.occupation
            rate_blocks.AddPairs(
                self.entry_ionization,
                cells.Select(terms["photoionization_rate"]) * occupation[:, self.parent_state])
            rate_blocks.AddPairs(
                self.entry_recombination,
                n_e[:, None] * cells.Select(terms["recombination_coefficient"])
                * occupation[:, self.bound_free_state])
