from .. import constants as cst
from .. import settings as stg
from ..Operator import Operator
from ..mesh import StandardFields as fld

# Photoelectric coefficient in cm^-1 per (g cm^-3) at the photon energy
# 1 MeV for Z^5 / A = 1 (Heitler 1954):
# sigma_T * alpha_fs^4 * 4 sqrt(2) * (m_e c^2 / 1 MeV)^3.5
PHOTOELECTRIC_COEFFICIENT = (cst.sigma_T * cst.alpha_fs ** 4 * 4.0 * 2.0 ** 0.5
                             * cst.m_e_MeV ** 3.5)

class GammaRay(Operator):
    """
    Coefficients of the gamma-ray opacity for each cell.

    The transport computes the opacity of each gamma-ray packet from these
    coefficients:

        alpha_compton = gamma_compton_coefficient * K(x)
        alpha_photoelectric = gamma_photoelectric_coefficient * E_MeV^-3.5

    K(x) is the Klein-Nishina cross section divided by the Thomson cross
    section at x = E / (m_e c^2).  The Compton coefficient counts all
    electrons, because a gamma ray sees the bound electrons as free.

    Notes
    -----
    Reads: gas.density and gas.mass_fraction.
    Writes: opacity.gamma_compton_coefficient and
    opacity.gamma_photoelectric_coefficient.
    """
    reads = (fld.DENSITY, fld.MASS_FRACTION)
    writes = (fld.GAMMA_COMPTON_COEFFICIENT, fld.GAMMA_PHOTOELECTRIC_COEFFICIENT)

    def __call__(self, mesh):
        self.Prepare(mesh)
        if mesh.composition is None:
            raise ValueError("The gamma-ray opacity needs a composition "
                             "(mesh.AttachComposition).")
        tensors = mesh.composition.Tensors(mesh.device)
        Z = tensors["Z"].to(stg.DTYPE)
        isotope_mass = tensors["isotope_mass"]
        mass_fraction = mesh.gas.mass_fraction
        electrons_per_gram = (mass_fraction * (Z / isotope_mass)[None, :]).sum(dim=1)
        Z5_per_gram = (mass_fraction * (Z ** 5 / isotope_mass)[None, :]).sum(dim=1)
        density = mesh.gas.density
        mesh.opacity.gamma_compton_coefficient = density * electrons_per_gram * cst.sigma_T
        mesh.opacity.gamma_photoelectric_coefficient = (density * Z5_per_gram
                                                        * PHOTOELECTRIC_COEFFICIENT)
