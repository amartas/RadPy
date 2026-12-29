import torch as tch
from ... import constants as cst
from ...mesh import StandardFields as fld
from ..Opacity import OpacityComponent

class ElectronScattering(OpacityComponent):
    """Thomson scattering by the free electrons: alpha_scat = n_e sigma_T."""
    reads = (fld.N_E,)

    def Compute(self, block):
        ones = tch.ones(block.spectrum.n_bins, device=block.device, dtype=block.dtype)
        return None, block.gas.n_e[:, None] * cst.sigma_T * ones[None, :], None
