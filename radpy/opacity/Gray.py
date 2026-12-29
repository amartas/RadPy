import torch as tch
from ..mesh import StandardFields as fld
from .Opacity import OpacityComponent

class Gray(OpacityComponent):
    """
    Opacity that does not depend on the frequency.

    Parameters
    ----------
    kappa_abs : float
        Absorption opacity [cm^2 g^-1].
    kappa_scat : float
        Scattering opacity [cm^2 g^-1].
    """
    reads = (fld.DENSITY,)

    def __init__(self, kappa_abs=0.0, kappa_scat=0.0):
        self.kappa_abs = float(kappa_abs)
        self.kappa_scat = float(kappa_scat)

    def Compute(self, block):
        ones = tch.ones(block.spectrum.n_bins, device=block.device, dtype=block.dtype)
        density = block.gas.density[:, None]
        alpha_abs = self.kappa_abs * density * ones[None, :] if self.kappa_abs else None
        alpha_scat = self.kappa_scat * density * ones[None, :] if self.kappa_scat else None
        return alpha_abs, alpha_scat, None
