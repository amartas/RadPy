import copy
import torch as tch

class Cells:
    """
    The state of each cell that does not change in the solve and the tables of
    the network.  The rate processes read this object.

    A solve continues with the cells that did not converge.  Subset gives the
    object for a selection of the cells.  The selection keeps the block of the
    mesh and the cache of the first object, so a process can compute a quantity
    for all cells of the block one time.

    Attributes
    ----------
    layout : Layout
    atomic_data : AtomicData
    block : Mesh or Block
        The cells of the mesh for the fields that a process reads.
    spectrum : SpectrumGrid or None
    T_gas : tch.Tensor
        (n_cells,) [K]
    n_element : tch.Tensor
        (n_cells, n_blocks) number density of each element of the network
        [cm^-3].
    number_density : tch.Tensor
        (n_cells,) number density of atoms and ions [cm^-3].
    t_expansion : float
        Time since the explosion for the Sobolev escape probability [s], or
        0 for a mesh that is not homologous.
    linearize : bool
        A process whose rates depend on the populations adds the linear
        expansion of these rates to the rate matrix.
    occupation : tch.Tensor or None
        (n_cells, n_states) occupation probability of each state.  The solve
        sets it for each evaluation of the rates.
    rows : tch.Tensor or None
        (n_cells,) position of each cell in the block, or None for all
        cells of the block.
    root : Cells
        The object for all cells of the block.  A selection keeps it, so a
        process can read the state of all cells of the block.
    populations_start : tch.Tensor or None
        (n_cells, n_states) first trial populations of the solve [cm^-3].
        The solve sets it.
    n_e_start : tch.Tensor or None
        (n_cells,) first trial electron density of the solve [cm^-3].  The
        solve sets it.
    cache : dict
        Quantities that a process computed for all cells of the block.
    """

    def __init__(self, layout, atomic_data, block, T_gas, n_element, number_density,
                 t_expansion):
        self.layout = layout
        self.atomic_data = atomic_data
        self.block = block
        self.spectrum = block.spectrum
        self.T_gas = T_gas
        self.n_element = n_element
        self.number_density = number_density
        self.t_expansion = float(t_expansion)
        self.linearize = True
        self.occupation = None
        self.rows = None
        # The root of a selection, or None for the first object.  An object that
        # refers to itself keeps its tensors in device memory until the garbage
        # collector of Python runs
        self._root = None
        self.populations_start = None
        self.n_e_start = None
        self.cache = {}

    @property
    def n_cells(self):
        return int(self.T_gas.numel())

    @property
    def device(self):
        return self.T_gas.device

    @property
    def root(self):
        return self if self._root is None else self._root

    def Subset(self, rows):
        """The object for the cells `rows` of this object."""
        subset = copy.copy(self)
        subset._root = self.root
        subset.T_gas = self.T_gas[rows]
        subset.n_element = self.n_element[rows]
        subset.number_density = self.number_density[rows]
        subset.occupation = None
        if self.populations_start is not None:
            subset.populations_start = self.populations_start[rows]
            subset.n_e_start = self.n_e_start[rows]
        subset.rows = rows if self.rows is None else self.rows[rows]
        return subset

    def BlockRows(self):
        """(n_cells,) position of each cell in the block."""
        if self.rows is None:
            return tch.arange(self.n_cells, device=self.device)
        return self.rows

    def Select(self, block_tensor):
        """The rows of a tensor with one row for each cell of the block."""
        return block_tensor if self.rows is None else block_tensor[self.rows]
