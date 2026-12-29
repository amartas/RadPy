import math
import torch as tch
from ... import constants as cst
from ...kokkos.Library import PointerKeeper
from ...mesh import StandardFields as fld
from . import Kernel

# The line tables of the IMC kernel.
#
# The bound-bound opacity writes the fields that describe the lines of each
# cell:
# - the part of the opacity that comes from the lines
# - the number density of each level
# - the absorption fraction of the lines of each upper level
#
# The table of the lines is the coordinate of the mesh axis "lines".  This
# module makes the tables that the kernel uses to sample the lines from those
# fields.  The tables are specific to Monte Carlo transport, so they are
# internal tables of the IMC operator and not mesh fields.
#
# Line resonances (the discrete form of the Sobolev approximation).  The
# expansion opacity of Eastman and Pinto (1993) puts each line into the
# opacity of its frequency bin.  A packet that crosses the bin then interacts
# with a strong line with a probability of 1 - exp(-1) or less, and at a
# random position in the bin.  With line resonances, each line of a cell with
# a Sobolev optical depth of resonance_tau_min or more is a resonance: a
# packet interacts with it at the position where its comoving frequency is
# the rest frequency of the line, with the probability 1 - exp(-tau).  The
# weaker lines stay in the opacity of their bin, where the expansion opacity
# is accurate.
#
# Downbranching (Lucy 1999).  A packet that scatters on a line can leave in a
# different line of the same upper level.  The kernel selects the line that
# scatters a packet in a bin, and the line that emits the packet, with the
# weight sums of this module.

# Largest number of items in a block, and of blocks in a super-block.  The
# kernel examines the items of one block for a selection
BLOCK_SIZE = 32

LINE_FIELDS = (fld.ALPHA_ABS_LINE, fld.ALPHA_SCAT_LINE, fld.LEVEL_NUMBER_DENSITY,
               fld.LINE_EPSILON)

def _Runs(item_start):
    """
    Divide the items [item_start[s], item_start[s + 1]) of each segment s
    into runs of BLOCK_SIZE items or fewer.

    Returns
    -------
    segment_run_start : tch.Tensor
        (n_segments + 1,) first run of each segment.
    run_start : tch.Tensor
        (n_runs + 1,) first item of each run.
    """
    n_items = tch.diff(item_start)
    n_runs = (n_items + BLOCK_SIZE - 1) // BLOCK_SIZE
    segment_run_start = tch.zeros_like(item_start)
    segment_run_start[1:] = tch.cumsum(n_runs, 0)
    segment = tch.repeat_interleave(tch.arange(n_items.numel(), device=item_start.device),
                                    n_runs)
    run_in_segment = (tch.arange(int(segment_run_start[-1]), device=item_start.device)
                      - segment_run_start[segment])
    run_start = tch.cat([item_start[segment] + BLOCK_SIZE * run_in_segment, item_start[-1:]])
    return segment_run_start, run_start

class SelectionIndex:
    """
    The blocks and the super-blocks of a line selection.

    The items of each segment are in blocks of BLOCK_SIZE items or fewer,
    and the blocks of each segment are in super-blocks of BLOCK_SIZE blocks
    or fewer.  A block or a super-block has items of one segment only.

    Parameters
    ----------
    item_start : tch.Tensor
        (n_segments + 1,) first item of each segment.

    Attributes
    ----------
    segment_start : tch.Tensor
        (n_segments + 1,) first super-block of each segment.
    super_start : tch.Tensor
        (n_super + 1,) first block of each super-block.
    block_start : tch.Tensor
        (n_blocks + 1,) first item of each block.
    """

    def __init__(self, item_start):
        segment_block_start, block_start = _Runs(item_start)
        segment_super_start, super_start = _Runs(segment_block_start)
        self.segment_start = segment_super_start.contiguous()
        self.super_start = super_start.contiguous()
        self.block_start = block_start.contiguous()
        self.n_super = int(super_start.numel()) - 1
        self.n_blocks = int(block_start.numel()) - 1

    def Struct(self, block_weight, super_weight):
        """The ImcLineSelection structure with the weight sums of one step."""
        return Kernel.ImcLineSelection(
            self.segment_start.data_ptr(), self.super_start.data_ptr(),
            self.block_start.data_ptr(), super_weight.data_ptr(), block_weight.data_ptr(),
            self.n_super, self.n_blocks)

class LineConstants:
    """
    The constants of the lines for the kernel on one device.

    Parameters
    ----------
    line_table : LineTable
        The coordinate of the mesh axis "lines".
    device : torch device

    Attributes
    ----------
    line_nu, line_nu_f32 : tch.Tensor
        (n_lines,) rest frequency in 64 bits and in 32 bits [Hz].
    line_kappa : tch.Tensor
        (n_lines,) frequency integral of the cross section, divided by the
        rest frequency [cm^2].
    line_lower_level : tch.Tensor
        (n_lines,) lower level of each line (axis "levels").
    line_upper_level : tch.Tensor
        (n_lines,) upper level of each line (axis "levels").
    line_upper : tch.Tensor
        (n_lines,) upper level of each line in the axis "line_upper_levels".
    line_weight_ratio : tch.Tensor
        (n_lines,) statistical weight of the lower level divided by that of
        the upper level, for the stimulated emission.
    branch_line : tch.Tensor
        (n_lines,) the lines in groups of their upper level (the branches).
    branch_lower_level, branch_upper_level : tch.Tensor
        (n_lines,) lower level and upper level of each branch.
    branch_weight_ratio : tch.Tensor
        (n_lines,) weight ratio of each branch.
    branch_kappa : tch.Tensor
        (n_lines,) kappa of each branch.
    branch_A_nu : tch.Tensor
        (n_lines,) Einstein A times the rest frequency of each branch.  The
        kernel reads the data of the branches of one upper level from
        consecutive memory.
    scatter_index : SelectionIndex
        The lines of each frequency bin.
    emission_index : SelectionIndex
        The branches of each upper level.
    """

    def __init__(self, line_table, device):
        device = tch.device(device)

        def OnDevice(tensor, dtype):
            return tensor.to(device=device, dtype=dtype).contiguous()

        line_nu = line_table.line_nu
        line_kappa = line_table.line_cross_section / line_nu
        line_upper_level = line_table.upper_level[line_table.line_upper.long()]
        line_weight_ratio = (line_table.line_lower_weight
                             / line_table.upper_weight[line_table.line_upper.long()])
        branch = line_table.upper_lines.long()
        self.device = device
        self.n_lines = line_table.n_lines
        self.n_upper = line_table.n_upper
        self.line_nu = OnDevice(line_nu, tch.float64)
        self.line_nu_f32 = OnDevice(line_nu, tch.float32)
        self.line_kappa = OnDevice(line_kappa, tch.float32)
        self.line_lower_level = OnDevice(line_table.line_lower_level, tch.int32)
        self.line_upper_level = OnDevice(line_upper_level, tch.int32)
        self.line_weight_ratio = OnDevice(line_weight_ratio, tch.float32)
        self.line_upper = OnDevice(line_table.line_upper, tch.int32)
        self.bin_line_start = OnDevice(line_table.bin_line_start, tch.int64)
        self.branch_line = OnDevice(line_table.upper_lines, tch.int32)
        self.branch_lower_level = OnDevice(line_table.line_lower_level[branch], tch.int32)
        self.branch_upper_level = OnDevice(line_upper_level[branch], tch.int32)
        self.branch_weight_ratio = OnDevice(line_weight_ratio[branch], tch.float32)
        self.branch_kappa = OnDevice(line_kappa[branch], tch.float32)
        self.branch_A_nu = OnDevice((line_table.line_A * line_nu)[branch], tch.float32)
        self.scatter_index = SelectionIndex(self.bin_line_start)
        self.emission_index = SelectionIndex(OnDevice(line_table.upper_line_start, tch.int64))

class LineTables:
    """
    The line tables of one transport step on one device.

    Attributes
    ----------
    constants : LineConstants
    level_density : tch.Tensor
        (n_cells, n_levels) number density of each level, in 32 bits.
    scatter_fraction : tch.Tensor
        (n_cells, n_upper) 1 - line_epsilon, in 32 bits.
    resonance_tau_min : float or None
        Sobolev optical depth from which a line is a resonance.  None for
        tables without resonances.
    alpha_abs, alpha_scat : tch.Tensor or None
        (n_cells, n_bins) opacity for the transport, without the resonances.
        None for tables without resonances: the transport then uses the
        opacity fields of the mesh.
    resonance_row_start : tch.Tensor or None
        (n_cells + 1,) first resonance of each cell.
    resonance_nu : tch.Tensor or None
        (n_resonances,) rest frequency of each resonance [Hz].  The
        resonances of a cell are in the sequence of their rest frequency.
    resonance_chi : tch.Tensor or None
        (n_resonances,) Sobolev optical depth times nu / (c t).
    resonance_epsilon : tch.Tensor or None
        (n_resonances,) absorption fraction.
    resonance_line : tch.Tensor or None
        (n_resonances,) index of the line.
    scatter_weights, emission_weights : tuple of tch.Tensor or None
        (block_weight, super_weight) of the two line selections, for tables
        with the downbranching.
    """

    def __init__(self, constants):
        self.constants = constants
        self.level_density = None
        self.scatter_fraction = None
        self.resonance_tau_min = None
        self.alpha_abs = None
        self.alpha_scat = None
        self.resonance_row_start = None
        self.resonance_nu = None
        self.resonance_chi = None
        self.resonance_epsilon = None
        self.resonance_line = None
        self.scatter_weights = None
        self.emission_weights = None

    @property
    def has_resonances(self):
        return self.resonance_row_start is not None

    @property
    def has_downbranching(self):
        return self.scatter_weights is not None

    @property
    def n_resonances(self):
        """Number of the resonances of all cells."""
        return int(self.resonance_row_start[-1]) if self.has_resonances else 0

    def To(self, device, constants):
        """
        The tables on a different transport device.

        Parameters
        ----------
        device : torch device
        constants : LineConstants
            The constants of the lines on that device.
        """
        tables = LineTables(constants)
        tables.resonance_tau_min = self.resonance_tau_min
        for name in ("level_density", "scatter_fraction", "alpha_abs",
                     "alpha_scat", "resonance_row_start", "resonance_nu", "resonance_chi",
                     "resonance_epsilon", "resonance_line"):
            tensor = getattr(self, name)
            setattr(tables, name, None if tensor is None else tensor.to(device))
        for name in ("scatter_weights", "emission_weights"):
            weights = getattr(self, name)
            setattr(tables, name, None if weights is None
                    else tuple(tensor.to(device) for tensor in weights))
        return tables

    def SetPointers(self, kernel_tables, n_levels):
        """
        Put the pointers of the line tables into the ImcTables structure
        `kernel_tables`.  The LineTables object must stay alive for the time
        of the kernel call.
        """
        constants = self.constants
        kernel_tables.level_density = self.level_density.data_ptr()
        kernel_tables.line_scatter_fraction = self.scatter_fraction.data_ptr()
        kernel_tables.n_levels = int(n_levels)
        kernel_tables.n_upper = constants.n_upper
        if self.has_resonances:
            kernel_tables.line_resonance = 1
            kernel_tables.alpha_abs = self.alpha_abs.data_ptr()
            kernel_tables.alpha_scat = self.alpha_scat.data_ptr()
            kernel_tables.resonance_row_start = self.resonance_row_start.data_ptr()
            kernel_tables.resonance_nu = self.resonance_nu.data_ptr()
            kernel_tables.resonance_chi = self.resonance_chi.data_ptr()
            kernel_tables.resonance_epsilon = self.resonance_epsilon.data_ptr()
            kernel_tables.resonance_line = self.resonance_line.data_ptr()
        if self.has_downbranching:
            kernel_tables.line_downbranching = 1
            kernel_tables.line_nu = constants.line_nu.data_ptr()
            kernel_tables.line_nu_f32 = constants.line_nu_f32.data_ptr()
            kernel_tables.line_kappa = constants.line_kappa.data_ptr()
            kernel_tables.line_lower_level = constants.line_lower_level.data_ptr()
            kernel_tables.line_upper_level = constants.line_upper_level.data_ptr()
            kernel_tables.line_weight_ratio = constants.line_weight_ratio.data_ptr()
            kernel_tables.line_upper = constants.line_upper.data_ptr()
            kernel_tables.branch_line = constants.branch_line.data_ptr()
            kernel_tables.branch_lower_level = constants.branch_lower_level.data_ptr()
            kernel_tables.branch_upper_level = constants.branch_upper_level.data_ptr()
            kernel_tables.branch_weight_ratio = constants.branch_weight_ratio.data_ptr()
            kernel_tables.branch_kappa = constants.branch_kappa.data_ptr()
            kernel_tables.branch_A_nu = constants.branch_A_nu.data_ptr()
            kernel_tables.scatter_selection = constants.scatter_index.Struct(
                *self.scatter_weights)
            kernel_tables.emission_selection = constants.emission_index.Struct(
                *self.emission_weights)

@tch.no_grad()
def BuildLineTables(mesh, constants, resonance_tau_min=None, downbranching=False):
    """
    Make the line tables of a transport step from the fields of the mesh.

    The Sobolev optical depth of each line uses the number densities of
    its two levels in opacity.level_number_density, and mesh.t at the time
    of the call.  The opacity operator must thus be the last operator that
    changes the state of the mesh before the transport step.

    Parameters
    ----------
    mesh : Mesh
    constants : LineConstants
        The constants of the lines on the home device of the mesh.
    resonance_tau_min : float, optional
        Each line of a cell with a Sobolev optical depth of this value or
        more is a resonance.  None for no resonances.
    downbranching : bool
        Make the weight sums of the two line selections.

    Returns
    -------
    LineTables
    """
    device = mesh.device
    n_cells, n_bins = mesh.n_cells, mesh.spectrum.n_bins
    opacity = mesh.opacity
    tables = LineTables(constants)
    tables.resonance_tau_min = None if resonance_tau_min is None else float(resonance_tau_min)
    tables.level_density = opacity.level_number_density.contiguous()
    tables.scatter_fraction = (1.0 - opacity.line_epsilon).to(tch.float32).contiguous()

    keep = PointerKeeper()
    args = Kernel.ImcLineArgs()
    args.line_nu = keep(constants.line_nu, tch.float64)
    args.line_nu_f32 = keep(constants.line_nu_f32, tch.float32)
    args.line_kappa = keep(constants.line_kappa, tch.float32)
    args.line_lower_level = keep(constants.line_lower_level, tch.int32)
    args.line_upper_level = keep(constants.line_upper_level, tch.int32)
    args.line_weight_ratio = keep(constants.line_weight_ratio, tch.float32)
    args.line_upper = keep(constants.line_upper, tch.int32)
    args.bin_line_start = keep(constants.bin_line_start, tch.int64)
    args.branch_lower_level = keep(constants.branch_lower_level, tch.int32)
    args.branch_upper_level = keep(constants.branch_upper_level, tch.int32)
    args.branch_weight_ratio = keep(constants.branch_weight_ratio, tch.float32)
    args.branch_kappa = keep(constants.branch_kappa, tch.float32)
    args.branch_A_nu = keep(constants.branch_A_nu, tch.float32)
    args.level_density = keep(tables.level_density, tch.float32)
    args.line_scatter_fraction = keep(tables.scatter_fraction, tch.float32)
    args.line_epsilon = keep(opacity.line_epsilon, tch.float64)
    args.nu_edges = keep(mesh.spectrum.nu_edges, tch.float64)
    args.alpha_abs = keep(opacity.alpha_abs, tch.float64)
    args.alpha_scat = keep(opacity.alpha_scat, tch.float64)
    args.alpha_abs_line = keep(opacity.alpha_abs_line, tch.float64)
    args.alpha_scat_line = keep(opacity.alpha_scat_line, tch.float64)
    args.n_cells, args.n_bins = n_cells, n_bins
    args.n_lines = constants.n_lines
    args.n_levels = int(tables.level_density.shape[1])
    args.n_upper = constants.n_upper
    args.c_light = cst.c_light
    args.t_expansion = float(mesh.t)
    args.resonance_tau_min = (math.inf if resonance_tau_min is None
                              else float(resonance_tau_min))

    if resonance_tau_min is not None:
        tables.alpha_abs = tch.empty((n_cells, n_bins), device=device, dtype=tch.float64)
        tables.alpha_scat = tch.empty((n_cells, n_bins), device=device, dtype=tch.float64)
        resonance_count = tch.zeros(n_cells * n_bins, device=device, dtype=tch.int64)
        args.alpha_abs_transport = tables.alpha_abs.data_ptr()
        args.alpha_scat_transport = tables.alpha_scat.data_ptr()
        args.resonance_count = resonance_count.data_ptr()
        Kernel.LineTransportOpacity(args, device)
        bin_resonance_start = (tch.cumsum(resonance_count, 0) - resonance_count).contiguous()
        n_resonances = int(resonance_count.sum())
        tables.resonance_row_start = tch.zeros(n_cells + 1, device=device, dtype=tch.int64)
        tables.resonance_row_start[1:] = tch.cumsum(
            resonance_count.view(n_cells, n_bins).sum(dim=1), 0)
        # A table has one row or more, so each pointer is valid
        n_rows = max(n_resonances, 1)
        tables.resonance_nu = tch.zeros(n_rows, device=device, dtype=tch.float64)
        tables.resonance_chi = tch.zeros(n_rows, device=device, dtype=tch.float32)
        tables.resonance_epsilon = tch.zeros(n_rows, device=device, dtype=tch.float32)
        tables.resonance_line = tch.full((n_rows,), -1, device=device, dtype=tch.int32)
        if n_resonances > 0:
            resonances = Kernel.ImcLineResonances(
                bin_resonance_start.data_ptr(), tables.resonance_nu.data_ptr(),
                tables.resonance_chi.data_ptr(), tables.resonance_epsilon.data_ptr(),
                tables.resonance_line.data_ptr())
            Kernel.LineResonances(args, resonances, device)

    if downbranching:
        for name, index, kind in (
                ("scatter_weights", constants.scatter_index, Kernel.LINE_SCATTERING),
                ("emission_weights", constants.emission_index, Kernel.LINE_EMISSION)):
            block_weight = tch.zeros((n_cells, index.n_blocks), device=device,
                                     dtype=tch.float32)
            super_weight = tch.zeros((n_cells, index.n_super), device=device,
                                     dtype=tch.float32)
            if index.n_blocks > 0:
                Kernel.LineSelectionWeights(args, index.Struct(block_weight, super_weight),
                                            kind, device)
            setattr(tables, name, (block_weight, super_weight))
    return tables
