import math
import torch as tch
from .. import constants as cst

def WriteEstimators(mesh, J_nu_tally, E_absorbed_tally, E_gamma_tally, dt):
    """
    Convert the tallies of a transport step to the fields of the radiation
    group.

    Parameters
    ----------
    J_nu_tally : tch.Tensor
        (n_cells, n_bins) sum of E * path * Doppler^2 of the packet paths in
        each cell and comoving bin [erg cm].
    E_absorbed_tally : tch.Tensor
        (n_cells,) energy that the gas absorbed [erg].
    E_gamma_tally : tch.Tensor
        (n_cells,) energy that gamma-ray packets deposited [erg].
    dt : float
        Length of the time step [s].

    Notes
    -----
    The mean intensity is the path length estimator: the energy density of
    the radiation in a bin is the tally divided by (c dt volume), and
    J_nu = c u_nu / (4 pi).  The radiation temperature is the temperature of
    a Planck field with the same energy density, a T_rad^4 = 4 pi J / c.

    radiation.gamma_deposition_rate is the energy that the gamma-ray packets
    deposited for each second and each unit of volume, E_gamma_tally /
    (dt volume).
    """
    volume = mesh.geometry.volume
    dnu = mesh.spectrum.dnu
    mesh.radiation.J_nu = J_nu_tally / (4.0 * math.pi * float(dt) * volume[:, None]
                                        * dnu[None, :])
    mesh.radiation.E_absorbed = E_absorbed_tally
    mesh.radiation.E_gamma_deposited = E_gamma_tally
    mesh.radiation.gamma_deposition_rate = E_gamma_tally / (float(dt) * volume)
    J_integrated = (mesh.radiation.J_nu * dnu[None, :]).sum(dim=1)
    mesh.radiation.T_rad = (4.0 * math.pi * J_integrated / (cst.a_rad * cst.c_light)) ** 0.25

def WriteLineEstimators(mesh, line_tables, J_blue_tally, dt, region=None):
    """
    Convert the line tally of a transport step to the field
    radiation.J_blue.  Call this function after WriteEstimators, because it
    reads radiation.J_nu.

    Parameters
    ----------
    line_tables : LineTables
        The line tables of the step on the home device of the mesh.
    J_blue_tally : tch.Tensor
        One row for each resonance of the line tables: the sum of
        E * Doppler^2 / |d nu_cmf / ds| of the packets that arrived at the
        resonance [erg cm Hz^-1].
    dt : float
        Length of the time step [s].
    region : tch.Tensor, optional
        (n_cells, n_bins) bool, True for a (cell, bin) pair that a diffusion
        method moved.

    Notes
    -----
    J_blue is the mean intensity at the blue edge of a line: the radiation
    that arrives at the line, before the line changes it.  With the escape
    probability beta of the line, the Sobolev approximation gives the mean
    intensity in the line profile as (1 - beta) S + beta J_blue, where S is
    the source function of the line (Castor 1970).

    For a resonance, the tally is the path length estimator of J_nu for a
    frequency interval at the rest frequency of the line, thus
    J_blue = tally / (4 pi dt volume).  A resonance at which no packet
    arrived has J_blue = 0.

    A line that is not a resonance of a cell is in the opacity of its
    frequency bin, and the transport has no estimate of the radiation at its
    rest frequency.  Such a line gets J_nu of that bin.

    A packet in a pair of `region` has no position and does not arrive at
    the resonances of that pair.  A resonance whose bin is in the region of
    its cell thus also gets J_nu of that bin.
    """
    line_table = mesh.axes["lines"].coordinate
    device = mesh.device
    n_resonances = line_tables.n_resonances
    line_bin = tch.repeat_interleave(
        tch.arange(mesh.spectrum.n_bins, device=device), line_table.bin_line_start.diff())
    # The field can be large, so the function writes into its tensor
    J_blue = mesh.radiation.J_blue
    tch.index_select(mesh.radiation.J_nu, 1, line_bin, out=J_blue)
    cell = tch.repeat_interleave(tch.arange(mesh.n_cells, device=device),
                                 line_tables.resonance_row_start.diff())
    line = line_tables.resonance_line[:n_resonances].long()
    J_blue_resonance = J_blue_tally[:n_resonances] / (
        4.0 * math.pi * float(dt) * mesh.geometry.volume[cell])
    if region is not None:
        from_transport = ~region[cell, line_bin[line]]
        cell, line, J_blue_resonance = (cell[from_transport], line[from_transport],
                                        J_blue_resonance[from_transport])
    J_blue[cell, line] = J_blue_resonance
