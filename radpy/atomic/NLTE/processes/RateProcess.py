import torch as tch

def SetLineArgs(line_args, keep, cells, rate_blocks, with_source):
    """
    Set the part of the kernel arguments that is the same for all line
    kernels (NlteLineArgs):

    - the lines of the network
    - the occupation probabilities
    - the rate matrix

    Parameters
    ----------
    line_args : NlteLineArgs
    keep : PointerKeeper
    cells : Cells
    rate_blocks : RateBlocks
    with_source : bool
        The kernel adds the constant flows of its linear expansion to
        rate_blocks.source.
    """
    layout = cells.layout
    lines = layout.Lines()
    line_args.lower_state = keep(lines.lower_state, tch.int32)
    line_args.upper_state = keep(lines.upper_state, tch.int32)
    line_args.entry_excitation = keep(lines.entry_excitation, tch.int64)
    line_args.entry_deexcitation = keep(lines.entry_deexcitation, tch.int64)
    line_args.n_lines = lines.n_lines
    line_args.occupation = keep(cells.occupation, tch.float64)
    line_args.n_cells = cells.n_cells
    line_args.n_states = layout.n_states
    line_args.rate = rate_blocks.rate.data_ptr()
    line_args.n_entries = layout.n_entries
    line_args.source = rate_blocks.source.data_ptr() if with_source else None

class RateProcess:
    """
    Base class of one physical process of the NLTE rate equations.

    A process adds its transition rates to the rate matrix of a set of
    cells.  The NLTE operator calls the processes in each evaluation of the
    rates.

    Attributes
    ----------
    name : str
    reads : tuple of FieldSpec
        The fields of the mesh that the process reads.
    home : RateProcess or None
        For a copy of a process on an additional device, this is the process on
        the home device of the mesh.  Its tables are complete before the copy
        makes its own, so the copy can take a table that needs much time.
    """
    name = "process"
    reads = ()
    home = None

    def Prepare(self, layout, mesh):
        """
        Make the tables of the process for a network and a mesh.  The NLTE
        operator calls this function at the start of each call, so the
        function must make the tables only one time.

        Parameters
        ----------
        layout : Layout
            The states of the network.  layout.atomic_data is the atomic
            data.
        mesh : Mesh or Block
        """

    def BytesPerCell(self, layout, mesh):
        """Temporary memory of the process for one cell [bytes]."""
        return 0

    def AddRates(self, cells, populations, n_e, rate_blocks):
        """
        Add the rates of the process to the rate matrix.

        A rate into a level includes the occupation probability of that
        level (cells.occupation), so a level that the plasma dissolves gets
        no atoms.

        Parameters
        ----------
        cells : Cells
            The cells and their state.
        populations : tch.Tensor
            (n_cells, n_states) number density of each state [cm^-3] for the
            rates that depend on the populations.
        n_e : tch.Tensor
            (n_cells,) electron density [cm^-3].
        rate_blocks : RateBlocks
            The rate matrix.  The process adds to rate_blocks.rate and, for
            a linear expansion of a rate in the populations, to
            rate_blocks.source.
        """
        raise NotImplementedError
