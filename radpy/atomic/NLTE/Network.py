import torch as tch
from ...kokkos.Library import PointerKeeper
from . import Kernel

# An atom in an excited state leaves its stage only through the ground state
# of the stage or through the ground state of the next stage, so the
# probabilities of these two results sum to 1.  A state with a sum that
# differs from 1 by more than CLOSED_TOLERANCE is in a group of states that
# has no path to a ground state.  A network without collisions has such
# groups in the metastable levels of stages that hold no atoms.  The solve
# reduces the stage of such a state to its ground state.  It fails when the
# reduced stage, or a stage that gets its atoms through the reduced stage,
# holds more than LOST_FRACTION of the element
CLOSED_TOLERANCE = 1e-6
LOST_FRACTION = 1e-12

class RateBlocks:
    """
    The rate matrix of a set of cells in stage blocks (Layout), and the
    constant flows of the linear expansion of the escape probabilities.  The
    rate processes add their rates to these tensors.

    Attributes
    ----------
    rate : tch.Tensor
        (n_cells, n_entries) transitions in one second for each atom in the
        `from` state [s^-1].
    source : tch.Tensor
        (n_cells, n_states) constant flow into each state [cm^-3 s^-1].  The
        flows of each stage sum to zero.
    """

    def __init__(self, layout, n_cells):
        self.layout = layout
        self.rate = tch.zeros((n_cells, layout.n_entries), device=layout.device,
                              dtype=tch.float64)
        self.source = tch.zeros((n_cells, layout.n_states), device=layout.device,
                                dtype=tch.float64)

    def AddPairs(self, entry, rate):
        """
        Add the rates (n_cells, n_pairs) of pairs of states to the entries
        `entry` (n_pairs,) of the rate matrix (Layout.Entry).
        """
        self.rate.index_add_(1, entry, rate)

def SolveStages(layout, rate_blocks, n_element):
    """
    Steady state of the rate equations, rate * n + source = 0, for each
    element of each cell.  The Kokkos kernel makes one LU factorization in
    64-bit floats for each (cell, stage) (radpy_nlte.h).  The result does not
    depend on a start value.

    Parameters
    ----------
    layout : Layout
    rate_blocks : RateBlocks
    n_element : tch.Tensor
        (n_cells, n_blocks) number density of each element of the network.
        The populations of the element sum to this value.

    Returns
    -------
    populations : tch.Tensor
        (n_cells, n_states) [cm^-3]
    failed : tch.Tensor
        (n_cells, n_blocks) bool.  True for a solve that failed.
    """
    device = layout.device
    n_cells = rate_blocks.rate.shape[0]
    n_states, n_stages = layout.n_states, layout.n_stages
    float64 = dict(device=device, dtype=tch.float64)
    int32 = dict(device=device, dtype=tch.int32)
    populations = tch.zeros((n_cells, n_states), **float64)
    population_particular = tch.zeros((n_cells, n_states), **float64)
    failed = tch.zeros((n_cells, layout.n_blocks), device=device, dtype=tch.bool)
    inverse_loss = tch.empty((n_cells, n_states), **float64)
    factors = tch.empty((n_cells, max(layout.n_factor_entries, 1)), **float64)
    pivots = tch.empty((n_cells, n_states), **int32)
    stage_is_reduced = tch.empty((n_cells, n_stages), **int32)
    stage_work = tch.empty((5, n_cells, n_stages), **float64)
    keep = PointerKeeper()
    args = Kernel.NlteStageSolveArgs()
    args.rate = keep(rate_blocks.rate, tch.float64)
    args.source = keep(rate_blocks.source, tch.float64)
    args.n_element = keep(n_element, tch.float64)
    args.n_cells = n_cells
    args.n_entries = layout.n_entries
    args.n_stages = n_stages
    args.n_elements = layout.n_blocks
    args.n_states = n_states
    args.n_factor_entries = max(layout.n_factor_entries, 1)
    args.n_states_stage_max = layout.n_states_stage_max
    args.stage_block_start = keep(layout.stage_block_start, tch.int64)
    args.stage_factor_start = keep(layout.stage_factor_start, tch.int64)
    args.stage_n_states = keep(layout.stage_n_states, tch.int32)
    args.stage_first_state = keep(layout.stage_first_state, tch.int32)
    args.stage_element_first_stage = keep(layout.stage_element_first_stage, tch.int32)
    args.stage_element_n_stages = keep(layout.stage_element_n_stages, tch.int32)
    args.element_first_stage = keep(layout.element_first_stage, tch.int32)
    args.element_n_stages = keep(layout.element_n_stages, tch.int32)
    args.element_first_state = keep(layout.element_first_state, tch.int32)
    args.element_n_states = keep(layout.element_n_states, tch.int32)
    args.closed_tolerance = CLOSED_TOLERANCE
    args.lost_fraction = LOST_FRACTION
    args.inverse_loss = inverse_loss.data_ptr()
    args.factors = factors.data_ptr()
    args.pivots = pivots.data_ptr()
    args.ionization_rate = stage_work[0].data_ptr()
    args.recombination_rate = stage_work[1].data_ptr()
    args.stage_is_reduced = stage_is_reduced.data_ptr()
    args.stage_population = stage_work[2].data_ptr()
    args.source_to_next_stage = stage_work[3].data_ptr()
    args.stage_population_particular = stage_work[4].data_ptr()
    args.population = populations.data_ptr()
    args.population_particular = population_particular.data_ptr()
    args.failed = failed.data_ptr()
    Kernel.StageSolve(args, device)
    return populations, failed

def SolveNetwork(layout, rate_blocks, n_element, populations_start):
    """
    Populations of the rate equations for each cell.  An element whose solve
    failed keeps its populations from `populations_start`.

    Parameters
    ----------
    layout : Layout
    rate_blocks : RateBlocks
    n_element : tch.Tensor
        (n_cells, n_blocks) number density of each element of the network.
    populations_start : tch.Tensor
        (n_cells, n_states)

    Returns
    -------
    populations : tch.Tensor
        (n_cells, n_states) [cm^-3]
    failed : tch.Tensor
        (n_cells, n_blocks) bool.
    """
    populations, failed = SolveStages(layout, rate_blocks, n_element)
    return tch.where(failed[:, layout.state_block], populations_start, populations), failed
