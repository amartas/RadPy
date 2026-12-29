import math
import numpy as np
import torch as tch
from .. import constants as cst
from .. import settings as stg

# Occupation probability of Hummer and Mihalas (1988).
#
# The plasma dissolves the high levels of an atom.  The occupation
# probability w of a level is the fraction of the atoms in which the level
# stays bound.  It is the product of a term for the neutral perturbers (their
# eq. 3.11, with the radius of the orbit of the level) and a term for the
# charged perturbers.
#
# Charged perturbers: a level stays bound when the microfield of the ions is
# less than the critical field that ionizes it.  The fraction of the atoms
# for which this is true is the cumulative Holtsmark probability Q(beta)
# (their eq. 4.26), where beta is the critical field divided by the mean
# field.  The module makes a table of Q(beta) one time from the Holtsmark
# distribution (eq. 4.27).  The Kokkos kernel of the partition functions and
# the function of this module interpolate the same table, so the two give
# the same occupation probability
_HOLTSMARK_BETA_MAX = 30.0
# Coefficient of the mean field (eq. 4.34)
HOLTSMARK_FIELD_COEFFICIENT = (4.0 * math.pi / 3.0) ** (2.0 / 3.0)
_holtsmark_tables = {}

def HoltsmarkTable(device):
    """
    (beta, Q) tensors of the cumulative Holtsmark distribution on `device`.
    """
    device = tch.device(device)
    table = _holtsmark_tables.get(device)
    if table is not None:
        return table
    # P_H(beta) = (2 beta / pi) int_0^inf exp(-y^1.5) y sin(beta y) dy (eq. 4.27)
    integration_points = np.linspace(0.0, 12.0, 24000)
    integration_step = integration_points[1] - integration_points[0]
    kernel = np.exp(-(integration_points ** 1.5)) * integration_points
    beta = np.linspace(0.0, _HOLTSMARK_BETA_MAX, 2400)

    def Trapezoid(values):
        return (values.sum() - 0.5 * (values[0] + values[-1])) * integration_step

    probability = np.array([
        (2.0 * beta_value / np.pi) * Trapezoid(kernel * np.sin(beta_value * integration_points))
        for beta_value in beta])
    cumulative = np.concatenate(
        [[0.0], np.cumsum(0.5 * (probability[1:] + probability[:-1]) * np.diff(beta))])
    cumulative = np.clip(cumulative, 0.0, 1.0)
    table = (tch.as_tensor(beta, device=device, dtype=stg.DTYPE),
             tch.as_tensor(cumulative, device=device, dtype=stg.DTYPE))
    _holtsmark_tables[device] = table
    return table

class OccupationProbability:
    """
    The occupation probability of each level of an atomic data set, with
    torch.  This is the equivalent of the function in the Kokkos kernel of
    the partition functions.

    Parameters
    ----------
    atomic_data : AtomicData

    Attributes
    ----------
    level_ion_potential : tch.Tensor
        (n_levels,) ionization potential of the ion of each level [erg].
    level_core_charge : tch.Tensor
        (n_levels,) charge that a bound electron of the level sees: the ion
        stage plus 1.
    holtsmark_beta, holtsmark_Q : tch.Tensor
        The table of the cumulative Holtsmark distribution.
    """

    def __init__(self, atomic_data):
        data = atomic_data
        level_ion = data.level_ion
        self.atomic_data = data
        self.level_ion_potential = (data.ion_potential[level_ion] * cst.ev2erg).contiguous()
        self.level_core_charge = (data.ion_stage[level_ion] + 1).to(stg.DTYPE)
        self.holtsmark_beta, self.holtsmark_Q = HoltsmarkTable(data.device)

    def Log(self, number_density, n_e):
        """
        ln of the occupation probability of each level.  A ground level has
        the probability 1.

        Parameters
        ----------
        number_density : tch.Tensor
            (n_cells,) number density of atoms and ions [cm^-3].
        n_e : tch.Tensor
            (n_cells,) [cm^-3]

        Returns
        -------
        tch.Tensor
            (n_cells, n_levels)
        """
        data = self.atomic_data
        is_excited = data.level_energy > 0.0
        binding_energy = (self.level_ion_potential
                          - data.level_energy * cst.ev2erg).clamp_min(1e-30)
        orbit_radius = cst.e_charge ** 2 / binding_energy
        log_neutral = (-(4.0 * math.pi / 3.0) * number_density[:, None]
                       * (orbit_radius ** 3)[None, :])
        core_charge = self.level_core_charge
        n_effective = core_charge * tch.sqrt(cst.Ry / binding_energy)
        n_effective_ratio = n_effective / (n_effective + 1.0)
        K_n = tch.where(n_effective <= 3.0, tch.ones_like(n_effective),
                        (16.0 / 3.0) * n_effective_ratio ** 2 * (n_effective + 7.0 / 6.0)
                        / (n_effective ** 2 + n_effective + 0.5))
        binding_hartree = binding_energy / (2.0 * cst.Ry)
        critical_field = K_n * binding_hartree ** 2 / (4.0 * core_charge)
        mean_field = (HOLTSMARK_FIELD_COEFFICIENT * cst.a_bohr ** 2
                      * n_e.clamp_min(1e-30) ** (2.0 / 3.0))
        beta = critical_field[None, :] / mean_field.clamp_min(1e-300)[:, None]
        # Q(beta) is linear between the table points and 1 above the table
        table_beta, table_Q = self.holtsmark_beta, self.holtsmark_Q
        beta_max = table_beta[-1]
        beta_clamped = beta.clamp(0.0, float(beta_max))
        node = tch.searchsorted(table_beta, beta_clamped.contiguous()).clamp(
            1, table_beta.numel() - 1)
        beta_0, beta_1 = table_beta[node - 1], table_beta[node]
        Q_0, Q_1 = table_Q[node - 1], table_Q[node]
        Q = Q_0 + (Q_1 - Q_0) * (beta_clamped - beta_0) / (beta_1 - beta_0).clamp_min(1e-30)
        Q = tch.where(beta >= beta_max, tch.ones_like(Q), Q).clamp(0.0, 1.0)
        log_charged = tch.log(Q.clamp_min(1e-300))
        return tch.where(is_excited[None, :], log_neutral + log_charged,
                         tch.zeros_like(log_neutral))

    def __call__(self, number_density, n_e):
        """(n_cells, n_levels) occupation probability of each level."""
        return tch.exp(self.Log(number_density, n_e))
