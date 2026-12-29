import torch as tch
from .RateProcess import RateProcess

class FixedRates(RateProcess):
    """
    Rates that the caller gives (for tests of the rate equations with an analytic solution).

    Each state is a tuple (element, ion_stage, position):

    - element: position of the element in the axis "elements".
    - ion_stage: ion stage (0 for the neutral atom).
    - position: position of the level in its ion stage in the sequence of
      the level energies (0 for the ground state).

    An ion stage without levels in the atomic data has only the position 0.

    Parameters
    ----------
    from_state, to_state : sequence of tuple
        (n_pairs,) states.  Each pair is a transition from the state
        from_state to the state to_state.
    rate : tch.Tensor
        (n_cells, n_pairs) transitions in one second for each atom in the
        state from_state [s^-1], with one row for each cell of the mesh.  The
        rates go into the rate matrix with no occupation probability.
    """
    name = "fixed"

    def __init__(self, from_state, to_state, rate):
        self.from_state = [tuple(state) for state in from_state]
        self.to_state = [tuple(state) for state in to_state]
        self.rate = rate
        self._layout = None

    def Prepare(self, layout, mesh):
        if self._layout is layout:
            return
        from_state = tch.tensor([layout.State(*state) for state in self.from_state],
                                device=layout.device, dtype=tch.long)
        to_state = tch.tensor([layout.State(*state) for state in self.to_state],
                              device=layout.device, dtype=tch.long)
        layout.CheckPairs(from_state, to_state)
        self.entry = layout.Entry(to_state, from_state)
        self.rate = tch.as_tensor(self.rate, device=layout.device, dtype=tch.float64)
        self._layout = layout

    def AddRates(self, cells, populations, n_e, rate_blocks):
        mesh_rows = cells.block.cell_start + cells.BlockRows()
        rate_blocks.AddPairs(self.entry, self.rate[mesh_rows])
