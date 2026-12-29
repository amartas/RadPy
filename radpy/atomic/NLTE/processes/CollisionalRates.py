import math
import torch as tch
from .... import constants as cst
from ....kokkos.Library import PointerKeeper
from ... import CollisionStrength as col
from .. import Kernel
from .RateProcess import RateProcess, SetLineArgs

# Coefficient of the ionization rate of Shull and van Steenberg (1982), in
# the form of Pognan et al. (2023, eq. 2) [cm^3 s^-1 eV^2 K^(-1/2)]
_IONIZATION_RATE_COEFFICIENT = 1.3e-8
# Limit of the exponent of exp(-I / kT)
_EXPONENT_MAX = 700.0

def LineCollisionKind(atomic_data, atomic_line, allowed_oscillator_strength_min):
    """
    Source of the collision strength of each line in the form that the
    kernel reads:

    - the row of atomic_data.collision_strength for a line with data
    - -1 (neutral atom) or -2 (ion) for the formula of van Regemorter (1962)
    - -3 for the formula of Axelrod (1980)

    A line without data uses van Regemorter if its oscillator strength is
    not less than allowed_oscillator_strength_min.

    Returns
    -------
    kind : tch.Tensor
        (n_lines,) int32
    oscillator_strength : tch.Tensor
        (n_lines,) absorption oscillator strength f_lu.
    """
    data = atomic_data
    oscillator_strength = data.line_cross_section[atomic_line] * col.OSCILLATOR_PER_CROSS_SECTION
    is_neutral = data.ion_stage[data.line_ion[atomic_line]] == 0
    regemorter_kind = tch.where(is_neutral, -1, -2)
    kind = tch.where(oscillator_strength >= allowed_oscillator_strength_min, regemorter_kind, -3)
    row = data.line_collision_row[atomic_line]
    return tch.where(row >= 0, row, kind).to(tch.int32), oscillator_strength

def TableNode(log10_T_grid, T_gas):
    """
    Upper node and its weight for a linear interpolation in log10(T) on a
    temperature grid for each cell.
    """
    log10_T = tch.log10(T_gas.clamp_min(1.0))
    n_T = log10_T_grid.numel()
    node = tch.searchsorted(log10_T_grid, log10_T.contiguous()).clamp(1, n_T - 1)
    weight = ((log10_T - log10_T_grid[node - 1])
              / (log10_T_grid[node] - log10_T_grid[node - 1])).clamp(0.0, 1.0)
    return node, weight

class CollisionalRates(RateProcess):
    """
    Collisions with thermal electrons.

    The process has three parts:

    - Excitation and deexcitation in each line.  The effective collision
      strength comes from one of these sources:
      - the atomic data
      - the formula of van Regemorter (1962) for a permitted line without
        data
      - the formula of Axelrod (1980), Omega = 0.004 g_l g_u, for a
        forbidden line without data
    - Excitation and deexcitation between all pairs of levels of each ion
      with the collision strength of Axelrod.  The lines then give the
      difference between their collision strength and the Axelrod value.
    - Ionization from each level into the ground state of the next ion, and
      its inverse, the recombination with two electrons.  The rate
      coefficient comes from the atomic data, or from Shull and van
      Steenberg (1982) in the form of Pognan et al. (2023, eq. 2).

    Each pair of a rate and its inverse obeys detailed balance.  Thus this
    process alone gives the Saha-Boltzmann populations for each electron
    density.

    Parameters
    ----------
    bound_bound : bool
        Include the collisions in the lines and between all pairs of levels.
    ionization : bool
        Include the ionization and its inverse.
    all_pairs : bool
        Include the Axelrod collisions between all pairs of levels of each
        ion.
    allowed_oscillator_strength_min : float
        A line without collision data uses the formula of van Regemorter if
        its oscillator strength f_lu is not less than this value, and the
        formula of Axelrod if not.
    axelrod_coefficient : float
        Coefficient of the collision strength of Axelrod.
    ionization_F : float
        Parameter F of the ionization rate coefficient
        1.3e-8 F xi sqrt(T) I^-2 exp(-I / kT) / (1 + a kT / I), where I is
        the ionization energy of the level [eV].
    ionization_xi : float
        Parameter xi of the ionization rate coefficient.
    ionization_a : float
        Parameter a of the ionization rate coefficient.
    """
    name = "collisional"

    def __init__(self, bound_bound=True, ionization=True, all_pairs=True,
                 allowed_oscillator_strength_min=1e-3, axelrod_coefficient=0.004,
                 ionization_F=1.0, ionization_xi=1.0, ionization_a=0.1):
        self.bound_bound = bool(bound_bound)
        self.ionization = bool(ionization)
        self.all_pairs = bool(all_pairs) and self.bound_bound
        self.allowed_oscillator_strength_min = float(allowed_oscillator_strength_min)
        self.axelrod_coefficient = float(axelrod_coefficient)
        self.ionization_F = float(ionization_F)
        self.ionization_xi = float(ionization_xi)
        self.ionization_a = float(ionization_a)
        self._layout = None

    def Prepare(self, layout, mesh):
        if self._layout is layout:
            return
        data = layout.atomic_data
        device = layout.device
        # Lines
        lines = layout.Lines()
        atomic_line = lines.atomic_line
        self.line_energy = (cst.h_planck * data.line_nu[atomic_line]).contiguous()
        self.line_lower_weight = data.level_weight[data.line_lower_level[atomic_line]].contiguous()
        self.line_upper_weight = data.level_weight[data.line_upper_level[atomic_line]].contiguous()
        self.line_kind, oscillator_strength = LineCollisionKind(
            data, atomic_line, self.allowed_oscillator_strength_min)
        self.line_regemorter_coefficient = (
            col.BETHE_COEFFICIENT * oscillator_strength * self.line_lower_weight
            * cst.Ry / self.line_energy).contiguous()
        self.gaunt_tables = col.GauntTables(device)
        # All pairs of levels: the stages with two or more states that are
        # not bare
        has_all_pairs = ~layout.state_is_bare & (layout.stage_n_states.long()[layout.state_stage] > 1)
        first_state_of_stage = layout.stage_first_state[layout.state_stage]
        self.state_stage_first_state = tch.where(
            has_all_pairs, first_state_of_stage, tch.full_like(first_state_of_stage, -1)
        ).contiguous()
        self.state_stage_n_states = layout.stage_n_states[layout.state_stage].contiguous()
        self.state_energy = (layout.state_energy * cst.ev2erg).contiguous()
        self.has_all_pairs = bool(has_all_pairs.any())
        # Ionization: the levels that have a ground state of a next stage
        state = (layout.state_parent >= 0).nonzero(as_tuple=False).squeeze(1)
        if not self.ionization:
            state = state[:0]
        level = layout.state_level[state]
        parent = layout.state_parent[state]
        self.ionization_state, self.parent_state = state, parent
        self.entry_ionization = layout.Entry(parent, state)
        self.entry_recombination = layout.Entry(state, parent)
        # Ionization energy of each level [eV]
        self.ionization_energy = data.ion_potential[data.level_ion[level]] - data.level_energy[level]
        self.level_weight = data.level_weight[level]
        self.parent_weight = layout.state_parent_weight[state]
        self.ionization_row = data.level_ionization_collision_row[level]
        self.states_with_table = (self.ionization_row >= 0).nonzero(as_tuple=False).squeeze(1)
        self._layout = layout

    def BytesPerCell(self, layout, mesh):
        return 8 * 8 * layout.n_states

    def AddLineRates(self, cells, n_e, rate_blocks):
        """Add the collision rates of the lines to the rate matrix (Kokkos kernel)."""
        layout, data = cells.layout, cells.atomic_data
        lines = layout.Lines()
        if lines.n_lines == 0:
            return
        device = cells.device
        T_gas = cells.T_gas
        keep = PointerKeeper()
        args = Kernel.NlteCollisionalLineArgs()
        SetLineArgs(args.lines, keep, cells, rate_blocks, with_source=False)
        args.line_energy = keep(self.line_energy, tch.float64)
        args.line_lower_weight = keep(self.line_lower_weight, tch.float64)
        args.line_upper_weight = keep(self.line_upper_weight, tch.float64)
        args.line_regemorter_coefficient = keep(self.line_regemorter_coefficient, tch.float64)
        args.line_kind = keep(self.line_kind, tch.int32)
        n_collision_T = int(data.collision_log10_T.numel())
        if data.collision_strength.numel() > 0 and n_collision_T > 1:
            node, weight = TableNode(data.collision_log10_T, T_gas)
            args.collision_strength = keep(data.collision_strength, tch.float64)
        else:
            node = tch.ones((cells.n_cells,), device=device, dtype=tch.long)
            weight = tch.zeros_like(T_gas)
            args.collision_strength = None
        args.n_collision_T = n_collision_T
        args.cell_collision_node = keep(node, tch.int32)
        args.cell_collision_weight = keep(weight, tch.float64)
        args.kT = keep(cst.kB * T_gas, tch.float64)
        args.sqrt_T = keep(tch.sqrt(T_gas), tch.float64)
        args.n_e = keep(n_e, tch.float64)
        log_y, log_P_neutral, log_P_ion = self.gaunt_tables
        args.gaunt_log_y = keep(log_y, tch.float64)
        args.gaunt_log_P_neutral = keep(log_P_neutral, tch.float64)
        args.gaunt_log_P_ion = keep(log_P_ion, tch.float64)
        args.n_gaunt = int(log_y.numel())
        args.gaunt_y_low = col.GAUNT_Y[0]
        args.gaunt_y_high = col.GAUNT_Y[-1]
        args.sqrt3_over_2pi = col.SQRT3_OVER_2PI
        args.euler_gamma = col.EULER_GAMMA
        args.gaunt_P_high_neutral = col.GAUNT_P_HIGH_NEUTRAL
        args.gaunt_P_high_ion = col.GAUNT_P_HIGH_ION
        args.collision_strength_floor = col.COLLISION_STRENGTH_FLOOR
        args.collision_rate_coefficient = col.COLLISION_RATE_COEFFICIENT
        args.axelrod_coefficient = self.axelrod_coefficient
        args.subtract_all_pairs = int(self.all_pairs)
        Kernel.CollisionalLineRates(args, device)

    def AddAllPairsRates(self, cells, n_e, rate_blocks):
        """
        Add the Axelrod collisions between all pairs of levels of each ion to the rate matrix (Kokkos kernel).
        """
        layout = cells.layout
        T_gas = cells.T_gas
        keep = PointerKeeper()
        args = Kernel.NlteAllPairsArgs()
        args.occupation = keep(cells.occupation, tch.float64)
        args.n_cells = cells.n_cells
        args.n_states = layout.n_states
        args.rate = rate_blocks.rate.data_ptr()
        args.n_entries = layout.n_entries
        args.state_block_start = keep(layout.state_block_start, tch.int64)
        args.state_stage_first_state = keep(self.state_stage_first_state, tch.int32)
        args.state_stage_n_states = keep(self.state_stage_n_states, tch.int32)
        args.state_weight = keep(layout.state_weight, tch.float64)
        args.state_energy = keep(self.state_energy, tch.float64)
        args.kT = keep(cst.kB * T_gas, tch.float64)
        args.rate_coefficient = keep(
            (col.COLLISION_RATE_COEFFICIENT * self.axelrod_coefficient) * n_e / tch.sqrt(T_gas),
            tch.float64)
        Kernel.AllPairsRates(args, cells.device)

    def IonizationRates(self, cells, n_e):
        """
        Rates of the ionization by electron collisions and of its inverse.

        Returns
        -------
        ionization_rate : tch.Tensor
            (n_cells, n_levels_with_parent) for each atom in the level [s^-1].
        recombination_rate : tch.Tensor
            (n_cells, n_levels_with_parent) for each ion in the ground state
            of the next stage [s^-1].
        """
        data = cells.atomic_data
        T_gas = cells.T_gas
        sqrt_T = tch.sqrt(T_gas)
        kT_eV = (cst.kB * T_gas * cst.erg2ev)[:, None]
        ionization_energy = self.ionization_energy[None, :]
        # Rate coefficient without the Boltzmann factor [cm^3 s^-1]
        coefficient = ((_IONIZATION_RATE_COEFFICIENT * self.ionization_F * self.ionization_xi)
                       * sqrt_T[:, None] / ionization_energy ** 2
                       / (1.0 + self.ionization_a * kT_eV / ionization_energy))
        if self.states_with_table.numel() > 0:
            with_table = self.states_with_table
            node, weight = TableNode(data.collision_log10_T, T_gas)
            table = data.ionization_collision_strength[self.ionization_row[with_table]]
            strength = (table[:, node - 1] * (1.0 - weight)[None, :]
                        + table[:, node] * weight[None, :]).T
            coefficient[:, with_table] = (col.COLLISION_RATE_COEFFICIENT / sqrt_T[:, None]
                                          * strength / self.level_weight[with_table][None, :])
        ionization_rate = (coefficient
                           * tch.exp(-(ionization_energy / kT_eV).clamp_max(_EXPONENT_MAX))
                           * n_e[:, None])
        # Detailed balance with the Saha equation gives the inverse rate
        thermal_volume = (cst.h_planck ** 2 / (2.0 * math.pi * cst.m_e * cst.kB * T_gas)) ** 1.5
        recombination_rate = (coefficient * n_e[:, None] ** 2
                              * (self.level_weight / (2.0 * self.parent_weight))[None, :]
                              * thermal_volume[:, None])
        return ionization_rate, recombination_rate

    def AddRates(self, cells, populations, n_e, rate_blocks):
        if self.bound_bound:
            self.AddLineRates(cells, n_e, rate_blocks)
            if self.all_pairs and self.has_all_pairs:
                self.AddAllPairsRates(cells, n_e, rate_blocks)
        if self.ionization_state.numel() > 0:
            ionization_rate, recombination_rate = self.IonizationRates(cells, n_e)
            occupation = cells.occupation
            rate_blocks.AddPairs(self.entry_ionization,
                                 ionization_rate * occupation[:, self.parent_state])
            rate_blocks.AddPairs(self.entry_recombination,
                                 recombination_rate * occupation[:, self.ionization_state])
