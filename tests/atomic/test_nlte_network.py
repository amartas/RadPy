import gc
import logging
from types import SimpleNamespace
import weakref
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy.atomic.NLTE import RateBlocks, SolveStages
from radpy.atomic.NLTE.Cells import Cells
from tests.support import needs_library
from tests.atomic.nlte_support import SimpleAtomicData, UniformMesh, StatePopulations

pytestmark = [needs_library]

# These tests solve the rate equations for rates that the test gives
# (FixedRates), so each result has a closed form or a dense reference solve

N_CELLS = 5

def RandomRates(*shape):
    """Rates with a range of four orders of magnitude [s^-1]."""
    return 10.0 ** (4.0 * tch.rand(*shape, dtype=tch.float64))

def Solve(level_counts, pairs, fixed_n_e=True, **options):
    """
    Solve the rate equations of a synthetic atom for the given rates.

    Parameters
    ----------
    level_counts : list of list of int
        Number of levels of each ion stage of each element.
    pairs : list of tuple
        (from_state, to_state, rate) with the states as
        (element, ion_stage, position) and the rate as (N_CELLS,).
    options
        Other parameters of the NLTE operator.

    Returns
    -------
    mesh : Spherical1D
    nlte : NLTE
    populations : tch.Tensor
        (N_CELLS, n_states) number density of each state.
    """
    atomic_data = SimpleAtomicData(level_counts)
    mesh = UniformMesh(atomic_data, N_CELLS)
    rate = tch.stack([pair[2] for pair in pairs], dim=1)
    process = rp.atomic.FixedRates([pair[0] for pair in pairs], [pair[1] for pair in pairs],
                                   rate)
    nlte = rp.atomic.NLTE(atomic_data, processes=[process], fixed_n_e=fixed_n_e, **options)
    nlte(mesh)
    return mesh, nlte, StatePopulations(nlte, mesh)

def ElementDensity(mesh):
    return mesh.composition.ElementNumberDensity(mesh)

def test_two_level_ratio():
    R_lu, R_ul = RandomRates(N_CELLS), RandomRates(N_CELLS)
    mesh, nlte, populations = Solve([[2]], [((0, 0, 0), (0, 0, 1), R_lu),
                                            ((0, 0, 1), (0, 0, 0), R_ul)])
    R_lu, R_ul = R_lu.to(mesh.device), R_ul.to(mesh.device)
    assert nlte.last_n_failed_cells == 0
    assert tch.allclose(populations[:, 1] / populations[:, 0], R_lu / R_ul, rtol=1e-12)
    assert tch.allclose(populations.sum(dim=1), ElementDensity(mesh)[:, 0], rtol=1e-12)
    # The fields of the mesh have the form of the LTE operator
    level_population = mesh.gas.level_population
    assert tch.allclose(level_population[:, 1] / level_population[:, 0], R_lu / R_ul,
                        rtol=1e-12)
    assert tch.allclose(level_population.sum(dim=1), tch.ones_like(R_lu), rtol=1e-12)
    assert tch.allclose(mesh.gas.ion_fraction[:, 0, 0], tch.ones_like(R_lu), rtol=1e-12)
    assert float(mesh.gas.ion_fraction[:, 0, 1].abs().max()) == 0.0

def test_three_level_tree_theorem():
    rates = {(i, j): RandomRates(N_CELLS) for i in range(3) for j in range(3) if i != j}
    mesh, nlte, populations = Solve(
        [[3]], [((0, 0, i), (0, 0, j), rate) for (i, j), rate in rates.items()])

    def Rate(from_level, to_level):
        return rates[(from_level, to_level)].to(mesh.device)

    # Markov-chain tree theorem: the population of the level i is in
    # proportion to the sum, for all spanning trees with the root i, of the
    # product of the rates along the edges in the direction of i
    n_0 = Rate(1, 0) * Rate(2, 0) + Rate(1, 0) * Rate(2, 1) + Rate(2, 0) * Rate(1, 2)
    n_1 = Rate(0, 1) * Rate(2, 1) + Rate(0, 1) * Rate(2, 0) + Rate(2, 1) * Rate(0, 2)
    n_2 = Rate(0, 2) * Rate(1, 2) + Rate(0, 2) * Rate(1, 0) + Rate(1, 2) * Rate(0, 1)
    analytic = tch.stack([n_0, n_1, n_2], dim=1)
    analytic = analytic * (ElementDensity(mesh)[:, :1] / analytic.sum(dim=1, keepdim=True))
    assert nlte.last_n_failed_cells == 0
    assert tch.allclose(populations[:, :3], analytic, rtol=1e-11)

def test_ionization_into_a_bare_stage_and_charge_conservation():
    R_ionization, R_recombination = RandomRates(N_CELLS), RandomRates(N_CELLS)
    pairs = [((0, 0, 0), (0, 1, 0), R_ionization), ((0, 1, 0), (0, 0, 0), R_recombination)]
    mesh, nlte, populations = Solve([[1]], pairs)
    R_ionization = R_ionization.to(mesh.device)
    R_recombination = R_recombination.to(mesh.device)
    ion_fraction = R_ionization / (R_ionization + R_recombination)
    assert tch.allclose(populations[:, 1] / populations[:, 0],
                        R_ionization / R_recombination, rtol=1e-12)
    assert tch.allclose(mesh.gas.ion_fraction[:, 0, 1], ion_fraction, rtol=1e-12)
    assert tch.allclose(mesh.gas.level_population[:, 0], tch.ones_like(ion_fraction))
    # The rates do not depend on n_e, and the root solve must find
    # n_e = n_ion from a start value that is too small by many orders of
    # magnitude
    mesh, nlte, populations = Solve([[1]], pairs, fixed_n_e=False,
                                    population_tolerance=1e-9)
    assert tch.allclose(mesh.gas.n_e, ElementDensity(mesh)[:, 0] * ion_fraction, rtol=1e-7)

def test_elements_are_independent():
    R_lu, R_ul, R_ionization, R_recombination = (RandomRates(N_CELLS) for _ in range(4))
    # The first element has two levels.  The second element has two levels
    # in its first stage and one level in its second stage
    mesh, nlte, populations = Solve(
        [[2], [2, 1]],
        [((0, 0, 0), (0, 0, 1), R_lu), ((0, 0, 1), (0, 0, 0), R_ul),
         ((1, 0, 0), (1, 1, 0), R_ionization), ((1, 1, 0), (1, 0, 0), R_recombination)])
    layout = nlte.layout
    device = mesh.device
    lower, upper = layout.State(0, 0, 0), layout.State(0, 0, 1)
    neutral, ion = layout.State(1, 0, 0), layout.State(1, 1, 0)
    assert tch.allclose(populations[:, upper] / populations[:, lower],
                        (R_lu / R_ul).to(device), rtol=1e-12)
    assert tch.allclose(populations[:, ion] / populations[:, neutral],
                        (R_ionization / R_recombination).to(device), rtol=1e-12)
    assert tch.allclose(mesh.gas.ion_fraction.sum(dim=2),
                        tch.ones((N_CELLS, 2), device=device, dtype=tch.float64), rtol=1e-12)
    # No rate goes into the excited level of the second element
    assert float(populations[:, layout.State(1, 0, 1)].abs().max()) == 0.0

def RandomStageBlocks(level_counts):
    """
    The layout of a synthetic atom and random rates for all pairs of states
    that the stage solve permits:

    - all pairs in one stage
    - each level into the ground state of the next stage
    - that ground state into each level
    """
    atomic_data = SimpleAtomicData(level_counts)
    nlte = rp.atomic.NLTE(atomic_data, processes=[])
    layout = nlte.layout
    state = tch.arange(layout.n_states, device=layout.device)
    to_state = state[:, None].expand(-1, layout.n_states).reshape(-1)
    from_state = state[None, :].expand(layout.n_states, -1).reshape(-1)
    stage_step = layout.state_stage[to_state] - layout.state_stage[from_state]
    is_permitted = (((stage_step == 0) & (to_state != from_state))
                    | ((stage_step == 1) & layout.state_is_ground[to_state])
                    | ((stage_step == -1) & layout.state_is_ground[from_state]))
    to_state, from_state = to_state[is_permitted], from_state[is_permitted]
    layout.CheckPairs(from_state, to_state)
    rate_blocks = RateBlocks(layout, N_CELLS)
    rate_blocks.AddPairs(layout.Entry(to_state, from_state),
                         RandomRates(N_CELLS, int(to_state.numel())).to(layout.device))
    return layout, rate_blocks

def DenseReference(dense_rate, source, n_element):
    """
    Solution of rate * n + source = 0 with sum(n) = n_element from a dense
    solve with numpy, for one cell.
    """
    matrix = dense_rate.copy()
    matrix -= np.diag(matrix.sum(axis=0))
    right_side = -source.copy()
    matrix[0, :] = 1.0
    right_side[0] = n_element
    return np.linalg.solve(matrix, right_side)

def test_random_stages_agree_with_a_dense_solve():
    layout, rate_blocks = RandomStageBlocks([[4, 3, 2]])
    n_states = layout.n_states
    assert n_states == 10
    n_element = tch.full((N_CELLS, 1), 2.0, device=layout.device, dtype=tch.float64)
    populations, failed = SolveStages(layout, rate_blocks, n_element)
    assert not bool(failed.any())
    dense_rate = layout.Dense(rate_blocks.rate, 0).cpu().numpy()
    for c in range(N_CELLS):
        reference = DenseReference(dense_rate[c], np.zeros(n_states), 2.0)
        result = populations[c].cpu().numpy()
        assert np.allclose(result, reference, rtol=1e-10, atol=0.0)
        assert result.min() >= 0.0
        assert abs(result.sum() - 2.0) < 1e-12 * 2.0

# Constant flows between the states of each stage (the linear expansion of
# the escape probabilities in a Newton step)
def test_random_stages_with_sources_agree_with_a_dense_solve():
    layout, rate_blocks = RandomStageBlocks([[4, 3, 2]])
    n_states = layout.n_states
    generator = tch.Generator().manual_seed(7)
    source = tch.zeros((N_CELLS, n_states), dtype=tch.float64)
    stage_of_state = layout.state_stage.cpu().tolist()
    for state_a in range(n_states):
        for state_b in range(n_states):
            if state_a != state_b and stage_of_state[state_a] == stage_of_state[state_b]:
                flow = 1e-3 * 10.0 ** (2.0 * tch.rand(N_CELLS, generator=generator,
                                                      dtype=tch.float64) - 1.0)
                source[:, state_b] += flow
                source[:, state_a] -= flow
    n_element = tch.full((N_CELLS, 1), 2.0, device=layout.device, dtype=tch.float64)
    populations_without_sources, _ = SolveStages(layout, rate_blocks, n_element)
    rate_blocks.source.copy_(source.to(layout.device))
    populations, failed = SolveStages(layout, rate_blocks, n_element)
    assert not bool(failed.any())
    dense_rate = layout.Dense(rate_blocks.rate, 0).cpu().numpy()
    for c in range(N_CELLS):
        reference = DenseReference(dense_rate[c], source[c].numpy(), 2.0)
        assert reference.min() > 0.0
        assert np.allclose(populations[c].cpu().numpy(), reference, rtol=1e-10, atol=0.0)
    assert float((populations_without_sources - populations).abs().max()) > 1e-6 * 2.0

def test_stages_connect_only_through_the_upper_ground_state():
    # The rate equations refuse:
    # - an ionization into an excited level of the next stage
    # - a recombination from such a level
    # - a transition across two stages
    for from_state, to_state in (((0, 0, 0), (0, 1, 1)), ((0, 1, 1), (0, 0, 1)),
                                 ((0, 0, 0), (0, 2, 0))):
        with pytest.raises(ValueError, match="ground state of the upper"):
            Solve([[2, 2]], [(from_state, to_state, RandomRates(N_CELLS))])

def test_state_without_rates_has_no_population():
    R_lu, R_ul = RandomRates(N_CELLS), RandomRates(N_CELLS)
    mesh, nlte, populations = Solve([[3]], [((0, 0, 0), (0, 0, 1), R_lu),
                                            ((0, 0, 1), (0, 0, 0), R_ul)])
    assert nlte.last_n_failed_cells == 0
    assert float(populations[:, 2].abs().max()) == 0.0
    assert tch.allclose(populations[:, 1] / populations[:, 0],
                        (R_lu / R_ul).to(mesh.device), rtol=1e-12)
    assert tch.allclose(populations[:, :2].sum(dim=1), ElementDensity(mesh)[:, 0],
                        rtol=1e-12)

def test_states_without_a_path_to_the_ground_state_keep_the_start_populations(caplog):
    atomic_data = SimpleAtomicData([[4]])
    mesh = UniformMesh(atomic_data, N_CELLS)
    lte = rp.atomic.LTE(atomic_data)
    lte(mesh)
    start = (mesh.gas.ion_fraction.clone(), mesh.gas.level_population.clone())
    pairs = [((0, 0, 0), (0, 0, 1)), ((0, 0, 1), (0, 0, 0)),
             ((0, 0, 2), (0, 0, 3)), ((0, 0, 3), (0, 0, 2))]
    process = rp.atomic.FixedRates([pair[0] for pair in pairs], [pair[1] for pair in pairs],
                                   RandomRates(N_CELLS, 4))
    nlte = rp.atomic.NLTE(atomic_data, processes=[process], fixed_n_e=True)
    with caplog.at_level(logging.WARNING, logger="radpy"):
        nlte(mesh)
    assert nlte.last_n_failed_cells == N_CELLS
    assert "no solution" in caplog.text
    assert tch.allclose(mesh.gas.ion_fraction, start[0], rtol=1e-12, atol=0.0)
    assert tch.allclose(mesh.gas.level_population, start[1], rtol=1e-12, atol=0.0)
    assert bool(tch.isfinite(mesh.gas.level_population).all())

def test_cells_release_their_memory_without_the_garbage_collector():
    # A large mesh has many blocks in one call.  The tensors of a completed
    # block must not stay in device memory for the time of the next blocks
    block = SimpleNamespace(spectrum=None)
    atom_density = tch.ones(N_CELLS, dtype=tch.float64)
    cells = Cells(None, None, block, atom_density, atom_density[:, None], atom_density, 0.0)
    selection = cells.Subset(tch.tensor([0]))
    assert cells.root is cells
    assert selection.root is cells
    assert selection.Subset(tch.tensor([0])).root is cells
    cells.cache["rate"] = tch.zeros(N_CELLS)
    cached_tensor = weakref.ref(cells.cache["rate"])
    gc.disable()
    try:
        del cells, selection
        assert cached_tensor() is None
    finally:
        gc.enable()
