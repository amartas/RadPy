import torch as tch
from .RateProcess import RateProcess

def LoadDielectronicFits(path):
    """
    Read fits of dielectronic recombination coefficients from a text file.

    A fit has the form

        alpha(T) = T^(-3/2) * sum_i c_i * exp(-E_i / T)

    Each line of the file is "Z stage c_1 E_1 [c_2 E_2 ...]":

    - Z: atomic number.
    - stage: ion stage of the ion after the recombination (0 for the
      neutral atom).
    - c_i [cm^3 s^-1 K^(3/2)]
    - E_i [K]

    The character "#" starts a comment.

    Returns
    -------
    dict
        {(Z, stage): (c, E)}, where c and E are lists of float.
    """
    fits = {}
    with open(path) as file:
        for line in file:
            values = line.split("#", 1)[0].split()
            if not values:
                continue
            if len(values) < 4 or len(values) % 2 != 0:
                raise ValueError(f"{path}: a line must be 'Z stage c_1 E_1 [c_2 E_2 ...]', "
                                 f"but it is {line.strip()!r}.")
            numbers = [float(value) for value in values[2:]]
            fits[(int(values[0]), int(values[1]))] = (numbers[0::2], numbers[1::2])
    return fits

class DielectronicRecombination(RateProcess):
    """
    Dielectronic recombination.

    The process adds a recombination from the ground state of each ion into
    the ground state of the ion stage below it.  This rate is an addition to
    the radiative recombination of the process RadiativeRates.  The rate
    coefficient of an ion is:

    - the fit alpha(T) = T^(-3/2) * sum_i c_i * exp(-E_i / T), for an ion in
      `fits`
    - the constant `constant`, for each other ion.  The default is the total
      recombination coefficient that Pognan et al. (2022) use for the ions
      of the r-process elements, which have no published coefficients

    A bare nucleus has no bound electron that the capture can excite, so the
    recombination of a bare nucleus has no dielectronic part.

    The process has no inverse rate, so it moves the populations away from
    the Saha-Boltzmann populations.

    Parameters
    ----------
    fits : dict, optional
        {(Z, stage): (c, E)} from LoadDielectronicFits, where stage is the
        ion stage after the recombination.  The default is no fits.
    constant : float
        Rate coefficient of each ion without a fit [cm^3 s^-1].
    """
    name = "dielectronic"

    def __init__(self, fits=None, constant=1.0e-11):
        self.fits = dict(fits or {})
        self.constant = float(constant)
        self._layout = None

    def Prepare(self, layout, mesh):
        if self._layout is layout:
            return
        data = layout.atomic_data
        device, dtype = layout.device, layout.state_weight.dtype
        # The ground states that have a next stage with one or more electrons
        atomic_number = data.elements[layout.state_element]
        lower_state = (layout.state_is_ground & (layout.state_parent >= 0)
                       & (layout.state_charge + 1 < atomic_number)).nonzero(
                           as_tuple=False).squeeze(1)
        self.lower_state = lower_state
        self.parent_state = layout.state_parent[lower_state]
        self.entry_recombination = layout.Entry(lower_state, self.parent_state)
        ion_fits = [self.fits.get((int(Z), int(stage))) for Z, stage in
                    zip(atomic_number[lower_state].tolist(),
                        layout.state_charge[lower_state].tolist())]
        n_pairs = int(lower_state.numel())
        n_terms = max([len(fit[0]) for fit in ion_fits if fit is not None] or [0])
        self.constant_coefficient = tch.tensor(
            [self.constant if fit is None else 0.0 for fit in ion_fits], device=device,
            dtype=dtype)
        self.fit_coefficient = tch.zeros((n_pairs, n_terms), device=device, dtype=dtype)
        self.fit_temperature = tch.zeros((n_pairs, n_terms), device=device, dtype=dtype)
        for pair, fit in enumerate(ion_fits):
            if fit is not None:
                self.fit_coefficient[pair, :len(fit[0])] = tch.tensor(fit[0], device=device,
                                                                      dtype=dtype)
                self.fit_temperature[pair, :len(fit[1])] = tch.tensor(fit[1], device=device,
                                                                      dtype=dtype)
        self._layout = layout

    def Coefficients(self, T_gas):
        """
        (n_cells, n_pairs) rate coefficient of the dielectronic
        recombination into each ground state of `lower_state` [cm^3 s^-1].
        """
        coefficient = self.constant_coefficient[None, :].expand(T_gas.numel(), -1)
        if self.fit_coefficient.shape[1] > 0:
            terms = self.fit_coefficient[None, :, :] * tch.exp(
                -self.fit_temperature[None, :, :] / T_gas[:, None, None])
            coefficient = coefficient + terms.sum(dim=2) * T_gas[:, None] ** -1.5
        return coefficient

    def AddRates(self, cells, populations, n_e, rate_blocks):
        if self.lower_state.numel() == 0:
            return
        rate_blocks.AddPairs(
            self.entry_recombination,
            n_e[:, None] * self.Coefficients(cells.T_gas)
            * cells.occupation[:, self.lower_state])
