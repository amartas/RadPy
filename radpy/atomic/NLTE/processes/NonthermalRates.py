from dataclasses import dataclass
import logging
import torch as tch
from .... import constants as cst
from ....mesh import StandardFields as fld
from .RateProcess import RateProcess
from .SpencerFano import (IonizationChannels, ExcitationLines, SpencerFanoFractions,
                          SolveSpencerFano, N_EXCITATION_BINS)

_log = logging.getLogger("radpy")

@dataclass
class NonthermalBlockRates:
    """
    The rates of the fast electrons for all cells of one block of the mesh.

    Attributes
    ----------
    deposition_rate : tch.Tensor
        (n_cells,) energy that the fast particles deposit in the gas
        [erg s^-1 cm^-3].
    ionization_rate : tch.Tensor
        (n_cells, n_channels) ionizations in one second for each ion of each
        ionization channel [s^-1].
    excitation_rate : tch.Tensor
        (n_cells, n_output_lines) excitations in one second for each atom in
        the lower level of each output line [s^-1].
    fractions : SpencerFanoFractions or None
        The result of the Spencer-Fano solve.  None for a block without
        deposition.
    """
    deposition_rate: tch.Tensor
    ionization_rate: tch.Tensor
    excitation_rate: tch.Tensor
    fractions: SpencerFanoFractions

class NonthermalRates(RateProcess):
    """
    Ionization and excitation by fast electrons.

    Gamma rays and leptons of the radioactive decay deposit their energy in
    the gas as fast electrons.  The process solves the Spencer-Fano equation
    for the degradation of these electrons (Kozma and Fransson 1992), which
    gives the fraction of the deposited energy that goes to ionization, to
    excitation, and to the heat of the thermal electrons.  The process adds
    two groups of rates:

    - Ionization from each level of an ion into the ground state of the next
      ion.  All levels of an ion have the rate of that ion.
    - Excitation in the lines.

    The cross sections come from the atomic data
    (atomic_data.nonthermal_ionization_sigma and
    atomic_data.nonthermal_excitation_sigma).  An ion or a line without a
    cross section has no rate.

    The fractions change slowly with the state of the gas.  The process thus
    solves the Spencer-Fano equation one time for each call of the NLTE
    operator, with the populations and the electron density at the start of
    the call, and it keeps the rates for all solves of the rate equations in
    that call.

    The rates have no inverse process, so they move the populations away
    from the Saha-Boltzmann populations.

    Parameters
    ----------
    deposition : sequence of FieldSpec
        Fields with the axis "cells" [erg s^-1 cm^-3].  The deposition rate
        of the fast particles is the sum of these fields.  The default is
        the deposition of the gamma rays, which a transport operator writes,
        and of the leptons, which the operator DecayEnergy writes.
    n_energy : int
        Number of points of the grid of the electron energy.
    energy_max, energy_min : float
        Limits of that grid [eV].  The fast electrons start at energy_max.
        The fractions change little with the start energy above
        approximately 1 keV.
    n_excitation_lines : int
        Largest number of lines that get an excitation rate.  The process
        selects the lines with the largest cross sections.  All lines with a
        cross section take energy from the fast electrons.

    Attributes
    ----------
    last_block_rates : list of NonthermalBlockRates
        The rates of each block of the mesh in the last call of the NLTE
        operator.

    Notes
    -----
    Reads: the fields of `deposition`.
    """
    name = "nonthermal"

    def __init__(self, deposition=(fld.GAMMA_DEPOSITION_RATE, fld.LEPTON_DEPOSITION_RATE),
                 n_energy=2400, energy_max=3000.0, energy_min=1.0, n_excitation_lines=2048):
        self.reads = tuple(deposition)
        self.n_energy = int(n_energy)
        self.energy_max = float(energy_max)
        self.energy_min = float(energy_min)
        self.n_excitation_lines = int(n_excitation_lines)
        self.last_block_rates = []
        self._layout = None

    def Prepare(self, layout, mesh):
        self.last_block_rates = []
        if self._layout is layout:
            return
        data = layout.atomic_data
        device = layout.device
        # Ionization channels: the stages that have a next stage in the
        # network and an ion with a cross section.  Each state of such a stage
        # has the rate of its channel
        state = (layout.state_parent >= 0).nonzero(as_tuple=False).squeeze(1)
        table_row = data.ion_nonthermal_row[data.level_ion[layout.state_level[state]]]
        state, table_row = state[table_row >= 0], table_row[table_row >= 0]
        channel_stage, self.state_channel = tch.unique(layout.state_stage[state],
                                                       return_inverse=True)
        ground_state = layout.stage_first_state.long()[channel_stage]
        channel_row = tch.zeros_like(channel_stage)
        channel_row[self.state_channel] = table_row
        self.ionization_state = state
        self.parent_state = layout.state_parent[state]
        self.entry_ionization = layout.Entry(self.parent_state, state)
        self.channel_element = layout.state_element[ground_state]
        self.channel_charge = layout.state_charge[ground_state]
        self.ionization = None
        if channel_stage.numel() > 0:
            channel_ion = data.level_ion[layout.state_level[ground_state]]
            self.ionization = IonizationChannels(
                potential=data.ion_potential[channel_ion].contiguous(),
                u=data.nonthermal_ionization_u, share=data.nonthermal_share,
                sigma=data.nonthermal_ionization_sigma[channel_row],
                cdf=data.nonthermal_secondary_cdf[channel_row])
        # Excitation: the lines of the network that have a cross section
        lines = layout.Lines()
        table_row = data.line_nonthermal_row[lines.atomic_line]
        network_line = (table_row >= 0).nonzero(as_tuple=False).squeeze(1)
        self.excitation = None
        self.output_line = tch.zeros((0,), device=device, dtype=tch.long)
        if network_line.numel() > 0:
            sigma = data.nonthermal_excitation_sigma[table_row[network_line]]
            atomic_line = lines.atomic_line[network_line]
            self.excitation = ExcitationLines(
                u=data.nonthermal_excitation_u, atomic_line=atomic_line,
                lower_state=lines.lower_state[network_line].long(),
                upper_state=lines.upper_state[network_line].long(),
                energy=(cst.h_planck * cst.erg2ev * data.line_nu[atomic_line]).contiguous(),
                sigma=sigma)
            # The output lines are the lines with the largest cross sections
            n_output_lines = min(self.n_excitation_lines, int(network_line.numel()))
            self.output_line = tch.argsort(sigma.amax(dim=1), descending=True)[:n_output_lines]
        self.output_upper_state = (self.excitation.upper_state[self.output_line]
                                   if self.excitation is not None else self.output_line)
        self.entry_excitation = lines.entry_excitation[network_line[self.output_line]]
        if self.ionization is None and self.excitation is None:
            _log.warning("NonthermalRates: the atomic data has no cross sections for fast "
                         "electrons, so the process adds no rates.")
        self._layout = layout

    def BytesPerCell(self, layout, mesh):
        # The cross section and the cumulative integral of each bin, and the
        # tensors with one value for each grid point
        return 8 * self.n_energy * (2 * N_EXCITATION_BINS + 6)

    def DepositionRate(self, block):
        """(n_cells,) deposition rate of the fast particles in a block [erg s^-1 cm^-3]."""
        deposition_rate = tch.zeros((block.n_cells,), device=block.device, dtype=tch.float64)
        for spec in self.reads:
            deposition_rate += getattr(getattr(block, spec.group), spec.name).to(tch.float64)
        return deposition_rate

    def BlockRates(self, cells):
        """
        The rates for all cells of the block (NonthermalBlockRates).  The
        process computes them one time for each solve, from the state at
        the start of the solve.
        """
        block_rates = cells.cache.get(self)
        if block_rates is not None:
            return block_rates
        root = cells.root
        layout = root.layout
        deposition_rate = self.DepositionRate(root.block)
        n_cells = root.n_cells
        n_channels = self.ionization.n_channels if self.ionization is not None else 0
        ionization_rate = tch.zeros((n_cells, n_channels), device=root.device,
                                    dtype=tch.float64)
        excitation_rate = tch.zeros((n_cells, int(self.output_line.numel())),
                                    device=root.device, dtype=tch.float64)
        fractions = None
        has_channels = self.ionization is not None or self.excitation is not None
        if has_channels and bool((deposition_rate > 0.0).any()):
            if root.populations_start is None:
                raise ValueError("The nonthermal rates need the populations at the start "
                                 "of the solve (Cells.populations_start).")
            populations, n_e = root.populations_start, root.n_e_start
            n_ion = layout.IonDensity(populations)[:, self.channel_element, self.channel_charge]
            fractions = SolveSpencerFano(
                n_e, n_ion, self.ionization, self.excitation, populations, self.output_line,
                n_energy=self.n_energy, energy_max=self.energy_max, energy_min=self.energy_min)
            ionization_rate = fractions.ionization_coefficient * deposition_rate[:, None]
            excitation_rate = fractions.excitation_coefficient * deposition_rate[:, None]
        block_rates = cells.cache[self] = NonthermalBlockRates(
            deposition_rate, ionization_rate, excitation_rate, fractions)
        self.last_block_rates.append(block_rates)
        return block_rates

    def AddRates(self, cells, populations, n_e, rate_blocks):
        block_rates = self.BlockRates(cells)
        if block_rates.fractions is None:
            return
        occupation = cells.occupation
        if self.ionization_state.numel() > 0:
            ionization_rate = cells.Select(block_rates.ionization_rate)[:, self.state_channel]
            rate_blocks.AddPairs(self.entry_ionization,
                                 ionization_rate * occupation[:, self.parent_state])
        if self.output_line.numel() > 0:
            rate_blocks.AddPairs(
                self.entry_excitation,
                cells.Select(block_rates.excitation_rate) * occupation[:, self.output_upper_state])
