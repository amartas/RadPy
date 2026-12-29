import math
import torch as tch
from .. import constants as cst

# Constants of the collisions between thermal electrons and atoms.  The
# bound-bound opacity and the NLTE rates use the same values

# Formula of van Regemorter (1962) for the lines without collision
# strengths in the data.  Omega = (8 pi / sqrt(3)) P(y) f_lu g_l (Ry / dE) is
# his eq. 16.  P(y = dE / kT) is the effective Gaunt factor of his Table 2,
# with one curve for neutral atoms and one curve for positive ions
BETHE_COEFFICIENT = 8.0 * math.pi / math.sqrt(3.0)
COLLISION_STRENGTH_FLOOR = 0.1
SQRT3_OVER_2PI = math.sqrt(3.0) / (2.0 * math.pi)
EULER_GAMMA = 0.57722
GAUNT_Y = [0.005, 0.01, 0.02, 0.04, 0.1, 0.2, 0.4, 1.0, 2.0, 4.0, 10.0]
GAUNT_P_NEUTRAL = [1.3015, 1.160, 0.956, 0.758, 0.493, 0.331, 0.209, 0.100, 0.063,
                   0.040, 0.023]
GAUNT_P_ION = [1.3015, 1.160, 0.977, 0.788, 0.554, 0.403, 0.290, 0.214, 0.201, 0.200,
               0.200]
# P(y) above the table: 0.066 / sqrt(y) for neutral atoms, constant for ions
GAUNT_P_HIGH_NEUTRAL = 0.066
GAUNT_P_HIGH_ION = 0.2
# Coefficient of the collision rate, sqrt(2 pi hbar^4 / (kB m_e^3)), which is
# approximately 8.63e-6 cm^3 s^-1 K^(1/2)
COLLISION_RATE_COEFFICIENT = cst.hbar ** 2 * math.sqrt(2.0 * math.pi
                                                       / (cst.kB * cst.m_e ** 3))
# Oscillator strength f_lu for each unit of the frequency integral of the
# absorption cross section, m_e c / (pi e^2)
OSCILLATOR_PER_CROSS_SECTION = cst.m_e * cst.c_light / (math.pi * cst.e_charge ** 2)

_gaunt_tables = {}

def GauntTables(device):
    """
    The van Regemorter table as a tuple of tensors on `device`:

    1. log y
    2. log P for neutral atoms
    3. log P for ions
    """
    device = tch.device(device)
    tables = _gaunt_tables.get(device)
    if tables is None:
        tables = _gaunt_tables[device] = tuple(
            tch.log(tch.tensor(values, device=device, dtype=tch.float64))
            for values in (GAUNT_Y, GAUNT_P_NEUTRAL, GAUNT_P_ION))
    return tables
