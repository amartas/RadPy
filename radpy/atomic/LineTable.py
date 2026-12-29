import torch as tch

class LineTable:
    """
    The lines of an atomic data set in the range of a frequency grid, in the
    sequence of their rest frequency.

    The table is the coordinate of the mesh axis "lines".  The opacity of
    the lines and the transport of radiation through the lines use the same
    table, so a line has the same index in the two modules.

    Parameters
    ----------
    atomic_data : AtomicData
    spectrum : SpectrumGrid
        The table has the lines with nu_min < nu < nu_max of this grid.

    Attributes
    ----------
    n_lines : int
    n_upper : int
        Number of the levels that are the upper level of one line or more.
    atomic_line : tch.Tensor
        (n_lines,) index of each line in the tensors of the atomic data.
    line_nu : tch.Tensor
        (n_lines,) rest frequency [Hz], in increasing sequence.
    line_cross_section : tch.Tensor
        (n_lines,) frequency integral of the absorption cross section
        [cm^2 Hz].
    line_A : tch.Tensor
        (n_lines,) Einstein A coefficient [s^-1].
    line_element : tch.Tensor
        (n_lines,) position of the element of the line in the axis
        "elements".
    line_stage : tch.Tensor
        (n_lines,) ion stage of the line.
    line_lower_level : tch.Tensor
        (n_lines,) lower level of the line in the axis "levels".
    line_lower_weight : tch.Tensor
        (n_lines,) statistical weight of the lower level.
    line_upper : tch.Tensor
        (n_lines,) upper level of the line in the axis "line_upper_levels".
        This axis counts only the levels that are the upper level of a line.
    upper_weight : tch.Tensor
        (n_upper,) statistical weight of each upper level.
    upper_level : tch.Tensor
        (n_upper,) position of each upper level in the axis "levels".
    bin_line_start : tch.Tensor
        (n_bins + 1,) first line of each frequency bin.  The lines of the
        bin b have nu_edges[b] < nu <= nu_edges[b + 1].
    upper_lines : tch.Tensor
        (n_lines,) line indices in groups of their upper level.
    upper_line_start : tch.Tensor
        (n_upper + 1,) first position in `upper_lines` of each upper level.
    line_collision_row : tch.Tensor
        (n_lines,) row of the collision strength table of the atomic data,
        or -1 for a line without collision data.
    """

    @tch.no_grad()
    def __init__(self, atomic_data, spectrum):
        data = atomic_data
        device = data.device
        in_range = (data.line_nu > spectrum.nu_min) & (data.line_nu < spectrum.nu_max)
        line = in_range.nonzero(as_tuple=False).squeeze(1)
        order = tch.argsort(data.line_nu[line], stable=True)
        line = line[order]
        line_ion = data.line_ion[line]
        self.device = device
        self.n_lines = int(line.numel())
        self.atomic_line = line.contiguous()
        self.line_nu = data.line_nu[line].contiguous()
        self.line_cross_section = data.line_cross_section[line].contiguous()
        self.line_A = data.line_A[line].contiguous()
        self.line_element = data.ion_element[line_ion].to(tch.int16).contiguous()
        self.line_stage = data.ion_stage[line_ion].to(tch.int16).contiguous()
        self.line_lower_level = data.line_lower_level[line].to(tch.int32).contiguous()
        self.line_lower_weight = data.level_weight[data.line_lower_level[line]].contiguous()
        # The upper levels that have lines get consecutive numbers
        upper_level, line_upper = tch.unique(data.line_upper_level[line], return_inverse=True)
        self.n_upper = int(upper_level.numel())
        self.upper_level = upper_level.contiguous()
        self.line_upper = line_upper.to(tch.int32).contiguous()
        self.upper_weight = data.level_weight[upper_level].contiguous()
        self.bin_line_start = tch.searchsorted(self.line_nu, spectrum.nu_edges,
                                               right=True).to(tch.int64).contiguous()
        upper_lines = tch.argsort(line_upper, stable=True)
        self.upper_lines = upper_lines.to(tch.int32).contiguous()
        self.upper_line_start = tch.searchsorted(
            line_upper[upper_lines].contiguous(),
            tch.arange(self.n_upper + 1, device=device,
                       dtype=line_upper.dtype)).to(tch.int64).contiguous()
        self.line_collision_row = data.line_collision_row[line].to(tch.int32).contiguous()
