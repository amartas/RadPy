import torch as tch
from .. import constants as cst
from ..utils import Planck as plk

# Formulas that the transport operators share for a region of the mesh that
# a diffusion method moves.  The region is a set of (cell, bin) pairs, where
# the bin is the bin of the comoving frequency

def DensmoreCoefficient(width, alpha_abs, alpha_scat, fleck_factor=0.0,
                        extrapolation_distance=cst.extrapolation_distance):
    """
    Coefficient of the diffusion boundary condition for (cell, bin) pairs of
    a diffusion region (Densmore et al. 2007).

    Parameters
    ----------
    width : tch.Tensor
        Length of the cell along the normal of the face [cm].
    alpha_abs, alpha_scat : tch.Tensor
        Absorption and scattering opacity of the pair [cm^-1].
    fleck_factor : tch.Tensor or float
        Fleck factor of the cell.
    extrapolation_distance : float
        Extrapolation distance in mean free paths.

    Returns
    -------
    tch.Tensor
        The coefficient, with the broadcast shape of the arguments.

    Notes
    -----
    The coefficient connects the two directions across the face between the
    region and a cell that a transport method moves:

    - A packet that arrives at the region with the direction cosine mu about
      the face normal enters with the probability
      coefficient * (1 + 1.5 mu).
    - A packet in the pair leaks across the face with the opacity
      (1 / 2) (face area / volume) * coefficient.

    The two directions must use the same function.  If they do not, the
    face has a net flow of energy in equilibrium.

    With the optical depth tau = (alpha_abs + alpha_scat) * width and the
    extrapolation distance lambda, the coefficient for an albedo of zero is
    2 / (1.5 tau + 3 lambda).  The albedo is the fraction of an interaction
    that heats the gas, fleck_factor * alpha_abs / (alpha_abs + alpha_scat).
    For a larger albedo, the function uses a form that includes the
    absorption in the cell:

        root = sqrt(3 albedo)
        eps  = (4 / 3) root / (1 + lambda root)
        beta = 1.5 albedo tau^2 + sqrt(3 albedo tau^2 + 2.25 albedo^2 tau^4)
        coefficient = 0.5 eps beta / (beta - 0.75 eps tau)

    This form goes to the first form when the albedo goes to zero.  The
    kernels have the same formula in diffusion_boundary.hpp.
    """
    alpha_total = alpha_abs + alpha_scat
    tau = alpha_total * width
    albedo = fleck_factor * alpha_abs / alpha_total.clamp_min(1e-300)
    coefficient_no_albedo = 2.0 / (1.5 * tau + 3.0 * extrapolation_distance).clamp_min(1e-30)
    root = tch.sqrt((3.0 * albedo).clamp_min(0.0))
    eps = (4.0 / 3.0) * root / (1.0 + extrapolation_distance * root).clamp_min(1e-30)
    beta = 1.5 * albedo * tau ** 2 + tch.sqrt(
        (3.0 * albedo * tau ** 2 + 2.25 * albedo ** 2 * tau ** 4).clamp_min(0.0))
    coefficient_general = 0.5 * eps * beta / (beta - 0.75 * eps * tau).clamp_min(1e-30)
    return tch.where(albedo > 1e-12, coefficient_general, coefficient_no_albedo)

def SourceFraction(mesh):
    """
    Fraction of the frequency integral of the source function of each cell
    in each bin.

    Returns
    -------
    tch.Tensor
        (n_cells, n_bins).  A row from the source function has the sum one.

    Notes
    -----
    The radiation in an opaque cell has the spectrum of the source function,
    emissivity / alpha_abs.  This form is correct for all level populations:
    in local thermodynamic equilibrium, the source function is the Planck
    function.  A bin with alpha_abs = 0 has the source zero.  A cell whose
    source is zero in all bins uses the Planck fractions at gas.T_gas.
    """
    spectrum = mesh.spectrum
    alpha_abs = mesh.opacity.alpha_abs
    emission = mesh.opacity.emissivity * spectrum.dnu[None, :]
    source = tch.where(alpha_abs > 0.0, emission / alpha_abs.clamp_min(1e-300),
                       tch.zeros_like(emission))
    source_total = source.sum(dim=1, keepdim=True)
    planck_fraction = plk.PlanckFractionPerBin(spectrum.nu_edges, mesh.gas.T_gas)
    return tch.where(source_total > 0.0, source / source_total.clamp_min(1e-300),
                     planck_fraction)

class DiffusionInterface:
    """
    The interface between a transport method and the region of the mesh
    that a diffusion method moves.

    Parameters
    ----------
    region : tch.Tensor
        (n_cells, n_bins) bool on the home device of the mesh, True for a
        pair of the diffusion region.
    tau_gate : float
        A pair of the region takes a packet from the transport method when
        its optical depth, (alpha_abs + alpha_scat) * cell width, is this
        value or more.  A packet that enters a pair of the region with a
        smaller optical depth continues with the transport method.
    extrapolation_distance : float
        Extrapolation distance of the diffusion boundary condition, in mean
        free paths.
    """

    def __init__(self, region, tau_gate, extrapolation_distance=cst.extrapolation_distance):
        self.region = region
        self.tau_gate = float(tau_gate)
        self.extrapolation_distance = float(extrapolation_distance)
