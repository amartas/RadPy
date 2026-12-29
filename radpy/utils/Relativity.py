import torch as tch
from .. import constants as cst

def DopplerFactor(D, velocity):
    """
    Ratio of the comoving frequency to the lab frequency, gamma (1 - v.D / c).

    Parameters
    ----------
    D : tch.Tensor
        (N, 3) unit directions in the lab frame.
    velocity : tch.Tensor
        (N, 3) velocity of the comoving frame in the lab frame [cm/s].
    """
    velocity_dot_D = (velocity * D).sum(dim=1) / cst.c_light
    beta_squared = (velocity * velocity).sum(dim=1) / cst.c_light ** 2
    lorentz_factor = 1.0 / tch.sqrt((1.0 - beta_squared).clamp_min(1e-30))
    return lorentz_factor * (1.0 - velocity_dot_D)

def BoostToCMF(nu_lab, D_lab, velocity):
    """
    Transform a frequency and a direction from the lab frame to the comoving
    frame.

    Parameters
    ----------
    nu_lab : tch.Tensor
        (N,) frequencies in the lab frame [Hz].
    D_lab : tch.Tensor
        (N, 3) unit directions in the lab frame.
    velocity : tch.Tensor
        (N, 3) velocity of the comoving frame in the lab frame [cm/s].

    Returns
    -------
    nu_cmf : tch.Tensor
        (N,) frequencies in the comoving frame.
    D_cmf : tch.Tensor
        (N, 3) unit directions in the comoving frame, with the aberration.
    """
    beta = velocity / cst.c_light
    beta_squared = (beta * beta).sum(dim=1).clamp_min(1e-30)
    lorentz_factor = 1.0 / tch.sqrt((1.0 - beta_squared).clamp_max(1.0 - 1e-30))
    velocity_dot_D = (D_lab * velocity).sum(dim=1) / cst.c_light
    nu_cmf = nu_lab * lorentz_factor * (1.0 - velocity_dot_D)
    # Aberration of the direction:
    # D_cmf = (D_lab + ((gamma - 1) (beta.D) / beta^2 - gamma) beta)
    #         / (gamma (1 - beta.D))
    beta_magnitude = tch.sqrt(beta_squared)
    D_dot_beta_unit = velocity_dot_D / beta_magnitude
    factor = (lorentz_factor - 1.0) * D_dot_beta_unit / beta_magnitude - lorentz_factor
    D_cmf = ((D_lab + factor[:, None] * beta)
             / (lorentz_factor * (1.0 - velocity_dot_D))[:, None])
    D_cmf = D_cmf / tch.linalg.vector_norm(D_cmf, dim=1, keepdim=True).clamp_min(1e-300)
    return nu_cmf, D_cmf

def BoostToLab(nu_cmf, D_cmf, velocity):
    """Transform from the comoving frame to the lab frame (see BoostToCMF)."""
    return BoostToCMF(nu_cmf, D_cmf, -velocity)
