import torch as tch

def StateOccupation(occupation_probability, layout, number_density, n_e):
    """
    (n_cells, n_states) occupation probability of each state of the network
    at the electron density n_e.  A state of a stage without levels has the
    probability 1.

    Parameters
    ----------
    occupation_probability : OccupationProbability
        The occupation probability of each level of the atomic data.
    layout : Layout
    number_density : tch.Tensor
        (n_cells,) number density of atoms and ions [cm^-3].
    n_e : tch.Tensor
        (n_cells,) [cm^-3]
    """
    occupation = occupation_probability(number_density, n_e)
    is_level = layout.state_level >= 0
    return tch.where(is_level[None, :], occupation[:, layout.state_level.clamp_min(0)],
                     tch.ones((1, 1), device=occupation.device, dtype=occupation.dtype))
