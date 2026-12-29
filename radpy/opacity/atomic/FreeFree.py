import math
import torch as tch
from ... import constants as cst
from ...mesh import StandardFields as fld
from ..Opacity import OpacityComponent

# Gaunt factor in the Rayleigh-Jeans limit for one charge (eq. 6.76 of the
# radiative transfer book of Wenbin Lu).  low_argument is kT^1.5 / (h nu
# sqrt(Ry)) for the charge 1, and high_argument is kT / (h nu)
def _GauntFactor(low_argument, high_argument, charge):
    argument = tch.minimum(low_argument / charge, high_argument)
    gaunt = (math.sqrt(3.0) / math.pi) * tch.log(argument.clamp_min(1e-30))
    return gaunt.clamp_min(1.0)

class FreeFree(OpacityComponent):
    """
    Free-free absorption (bremsstrahlung) of the electrons in the field of
    the ions (eq. 6.96 of Wenbin Lu's radiative processes book).
    """
    reads = (fld.N_E, fld.ION_FRACTION, fld.T_GAS, fld.DENSITY, fld.MASS_FRACTION)

    def Compute(self, block):
        nu = block.spectrum.nu
        T_gas = block.gas.T_gas
        n_element = block.composition.ElementNumberDensity(block)
        # Number density of the ions of each stage, across all elements
        n_stage = (n_element[:, :, None] * block.gas.ion_fraction).sum(dim=1)
        n_stages = n_stage.shape[1]
        kT = cst.kB * T_gas
        h_nu = cst.h_planck * nu
        low_argument = kT[:, None] ** 1.5 / (h_nu[None, :] * math.sqrt(cst.Ry))
        high_argument = kT[:, None] / h_nu[None, :]
        # The sum over the charges goes stage by stage, so the operator makes
        # no tensor of the shape (cells, bins, stages).  The stage 0 has the
        # charge 0 and gives no opacity
        gaunt_charge_sum = tch.zeros((T_gas.shape[0], nu.shape[0]), device=block.device,
                                     dtype=block.dtype)
        for stage in range(1, n_stages):
            gaunt = _GauntFactor(low_argument, high_argument, float(stage))
            gaunt_charge_sum += gaunt * float(stage) ** 2 * n_stage[:, stage, None]
        coefficient = ((4.0 * cst.e_charge ** 6) / (3.0 * cst.m_e * cst.h_planck * cst.c_light)
                       * tch.sqrt(2.0 * math.pi / (3.0 * cst.m_e * cst.kB * T_gas)))
        stimulated = 1.0 - tch.exp(-h_nu[None, :] / kT[:, None])
        alpha_abs = (coefficient[:, None] * block.gas.n_e[:, None] * gaunt_charge_sum
                     * (1.0 / nu ** 3)[None, :] * stimulated)
        return alpha_abs, None, None
