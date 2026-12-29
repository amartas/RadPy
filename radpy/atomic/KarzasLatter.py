from decimal import Decimal, localcontext
import math
import os
import numpy as np

# Bound-free Gaunt factors of hydrogenic levels from Karzas and Latter (1961,
# ApJS 6, 167; equation numbers below are theirs).  The module holds a table
# of the Gaunt factor of each principal quantum number n, which is the mean
# across the l states, as a function of the photon energy in units of the
# threshold energy

TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kl_gaunt_bf.npz")
N_MAX = 30
LOG_X_MINUS_1_GRID = np.linspace(-4.0, 5.0, 55)

_table = None

# Polynomial G_l(-m; eta; rho) = sum_{s=0}^{2m} b_s rho^s (eq. C.5) with the
# recurrence of eq. C.8 for the coefficients b_s
def _GPolynomial(degree_m, l_subscript, eta, rho):
    if degree_m == 0:
        return Decimal(1)
    b_two_back = Decimal(1)
    b_one_back = 2 * degree_m * eta / l_subscript
    total = b_two_back + b_one_back * rho
    rho_power = rho
    for s in range(2, 2 * degree_m + 1):
        b_s = -(4 * eta * (s - 1 - degree_m) * b_one_back
                + (2 * degree_m + 2 - s) * (2 * degree_m + 2 * l_subscript + 1 - s)
                * b_two_back) / (s * (s + 2 * l_subscript - 1))
        rho_power *= rho
        total += b_s * rho_power
        b_two_back, b_one_back = b_one_back, b_s
    return total

def _Log10OfSquare(value):
    if value == 0:
        return -math.inf
    return 2.0 * float(value.copy_abs().log10())

def ExactGauntNL(n_principal, l_orbital, energy_over_threshold):
    """
    Bound-free Gaunt factor of the hydrogenic state with the principal
    quantum number n_principal and the orbital quantum number l_orbital, at
    the photon energy energy_over_threshold in units of the threshold energy.
    """
    rho_squared = 1.0 / (energy_over_threshold - 1.0)
    log_rho = 0.5 * math.log(rho_squared)
    eta = n_principal * math.sqrt(rho_squared)
    # The polynomial terms cancel to a depth that increases with the degree
    # and with rho, so the precision increases with them
    precision = 60 + int(
        2.0 * (n_principal - l_orbital + 2) * max(0.0, math.log10(1.0 + rho_squared))
        + 2.0 * (n_principal - l_orbital + 2) * math.log10(max(n_principal, 2)))
    with localcontext() as context:
        context.prec = precision
        rho_decimal = (1 / Decimal(energy_over_threshold - 1.0)).sqrt()
        eta_decimal = n_principal * rho_decimal
        one_plus_rho_squared = 1 + rho_decimal * rho_decimal
        return _GauntChannels(n_principal, l_orbital, energy_over_threshold, rho_squared,
                              log_rho, eta, rho_decimal, eta_decimal, one_plus_rho_squared)

def _GauntChannels(n_principal, l_orbital, energy_over_threshold, rho_squared, log_rho, eta,
                   rho_decimal, eta_decimal, one_plus_rho_squared):
    eta_squared = eta * eta
    # Factors that the two channels share, as natural logs.
    # acot(rho) = atan(sqrt(x - 1))
    log_exponential = (-4.0 * eta * math.atan(math.sqrt(energy_over_threshold - 1.0))
                       - math.log1p(-math.exp(-2.0 * math.pi * eta)))
    log_one_plus_rho_squared = math.log1p(rho_squared)
    # The Kramers cross section divided by its factor e^2 / (m c nu)
    log_kramers = (math.log(16.0 / (3.0 * math.sqrt(3.0))) - math.log(n_principal)
                   + 2.0 * (math.log(rho_squared) - log_one_plus_rho_squared))
    log_pi = math.log(math.pi)
    gaunt = 0.0
    # The channel l -> l - 1, which does not exist for l = 0
    if l_orbital >= 1:
        bracket = (_GPolynomial(n_principal - l_orbital - 1, l_orbital, eta_decimal, rho_decimal)
                   - _GPolynomial(n_principal - l_orbital + 1, l_orbital, eta_decimal, rho_decimal)
                   / one_plus_rho_squared ** 2)
        log_amplitude = (2.0 * math.log(l_orbital) + math.lgamma(n_principal + l_orbital + 1)
                         - math.lgamma(2 * l_orbital + 2) - math.lgamma(2 * l_orbital)
                         - math.lgamma(n_principal - l_orbital)
                         + sum(math.log(k * k + eta_squared) for k in range(1, l_orbital)))
        log_energy_term = (log_exponential + (2 * l_orbital + 2) * log_rho
                           - (2 * n_principal - 2) * log_one_plus_rho_squared)
        log_sigma = (log_pi + 4 * l_orbital * math.log(2.0) - math.log(3.0) + log_amplitude
                     + log_energy_term + math.log(10.0) * _Log10OfSquare(bracket))
        gaunt += math.exp(log_sigma - log_kramers)
    # The channel l -> l + 1
    bracket = ((l_orbital + 1 - n_principal)
               * _GPolynomial(n_principal - l_orbital - 1, l_orbital + 1, eta_decimal, rho_decimal)
               + (l_orbital + 1 + n_principal)
               * _GPolynomial(n_principal - l_orbital, l_orbital + 1, eta_decimal, rho_decimal)
               / one_plus_rho_squared)
    log_amplitude = (2.0 * math.log(l_orbital + 1) + math.lgamma(n_principal + l_orbital + 1)
                     - math.log(2 * l_orbital + 1) - math.lgamma(2 * l_orbital + 2)
                     - math.lgamma(2 * l_orbital + 3) - math.lgamma(n_principal - l_orbital)
                     + sum(math.log(k * k + eta_squared) for k in range(1, l_orbital + 2))
                     - 2.0 * math.log((l_orbital + 1) ** 2 + eta_squared))
    log_energy_term = (log_exponential + (2 * l_orbital + 4) * log_rho + 2.0 * math.log(eta)
                       - 2 * n_principal * log_one_plus_rho_squared)
    log_sigma = (log_pi + (4 * l_orbital + 6) * math.log(2.0) - math.log(3.0) + log_amplitude
                 + log_energy_term + math.log(10.0) * _Log10OfSquare(bracket))
    gaunt += math.exp(log_sigma - log_kramers)
    return gaunt

def ExactGauntN(n_principal, energy_over_threshold):
    """Gaunt factor of the level n_principal: the mean across its l states."""
    return sum((2 * l_orbital + 1) * ExactGauntNL(n_principal, l_orbital, energy_over_threshold)
               for l_orbital in range(n_principal)) / n_principal ** 2

def BuildGauntTable(n_max=N_MAX, log_x_minus_1=None):
    """Compute the table of ExactGauntN for n = 1 .. n_max."""
    if log_x_minus_1 is None:
        log_x_minus_1 = LOG_X_MINUS_1_GRID
    x_grid = 1.0 + 10.0 ** np.asarray(log_x_minus_1, dtype=float)
    gaunt = np.empty((n_max, x_grid.size), dtype=float)
    for row, n_principal in enumerate(range(1, n_max + 1)):
        for column, energy_over_threshold in enumerate(x_grid):
            gaunt[row, column] = ExactGauntN(n_principal, float(energy_over_threshold))
    return np.asarray(log_x_minus_1, dtype=float), gaunt

def WriteGauntTable(path=TABLE_PATH):
    """
    Compute the table and write it to `path`.  The function first compares
    three values at the threshold with Table 1 of Karzas and Latter.
    """
    x_threshold = 1.0 + 1e-8
    for n_principal, reference in ((1, 0.7973), (2, 0.8761), (3, 0.9075)):
        value = ExactGauntN(n_principal, x_threshold)
        if abs(value - reference) > 5e-4:
            raise RuntimeError(
                f"The Gaunt factor of n = {n_principal} at the threshold is {value:.5f}, but "
                f"Table 1 of Karzas and Latter gives {reference}.")
    log_x_minus_1, gaunt = BuildGauntTable()
    np.savez(path, log_xm1=log_x_minus_1, gbar=gaunt, n_principal=np.arange(1, N_MAX + 1))
    return path

def _LoadTable():
    global _table
    if _table is None:
        if not os.path.exists(TABLE_PATH):
            raise FileNotFoundError(
                f"The file {TABLE_PATH} does not exist.  Make it with the command "
                "`python -m radpy.atomic.KarzasLatter`.")
        data = np.load(TABLE_PATH)
        _table = (data["log_xm1"], data["gbar"])
    return _table

def GauntFactorBF(n_effective, energy_over_threshold):
    """
    Bound-free Gaunt factor from the table.

    Parameters
    ----------
    n_effective : np.ndarray
        (n_levels,) effective principal quantum number of each level.  The
        function interpolates between the integer values.
    energy_over_threshold : np.ndarray
        (n_x,) photon energy in units of the threshold energy.

    Returns
    -------
    np.ndarray
        (n_levels, n_x) Gaunt factors.
    """
    log_x_minus_1, gaunt = _LoadTable()
    n_effective = np.asarray(n_effective, dtype=float)
    energy_over_threshold = np.asarray(energy_over_threshold, dtype=float)
    log_x = np.log10(np.clip(energy_over_threshold - 1.0, 10.0 ** log_x_minus_1[0],
                             10.0 ** log_x_minus_1[-1]))
    gaunt_rows = np.stack([np.interp(log_x, log_x_minus_1, gaunt[row])
                           for row in range(gaunt.shape[0])])
    n_clamped = np.clip(n_effective, 1.0, float(N_MAX))
    n_low = np.floor(n_clamped).astype(np.int64)
    n_high = np.minimum(n_low + 1, N_MAX)
    weight = (n_clamped - n_low)[:, None]
    return (1.0 - weight) * gaunt_rows[n_low - 1] + weight * gaunt_rows[n_high - 1]

if __name__ == "__main__":
    print(f"wrote {WriteGauntTable()}")
