import math
import torch as tch
from .. import constants as cst
from .. import settings as stg
from .Occupation import OccupationProbability

# Limit of the exponent of exp(I / kT).  A level above this limit gets a
# Saha-Boltzmann density of zero
_EXPONENT_MAX = 700.0

class SahaBoltzmannLevels:
    """
    The Saha-Boltzmann number density of each level for the number density
    of the ground state of the next ion stage that the mesh has.

    The inverse of a photoionization from a level is a recombination from
    the ground state of the next ion stage with a free electron.  The
    Saha-Boltzmann equation gives the number density of the level that is
    in equilibrium with that ground state and the free electrons,

        n_star = n_parent n_e w g / (2 g_parent)
                 (h^2 / (2 pi m_e k T))^(3/2) exp(I / kT),

    where:

    - I is the ionization energy of the level.
    - g is the statistical weight of the level.
    - w is the occupation probability of the level.

    For populations in LTE, n_star is the number density of the level.  The
    stimulated emission of a bound-free continuum is in proportion to n_star
    (Mihalas 1978, chapter 7), so an operator can compute it for all
    populations from the fields of the mesh.

    The parent of a level is the level with the lowest energy of the next
    ion stage of its element.  A next stage without levels in the data, or
    with levels of the statistical weight zero only, is a bare stage: its
    parent density is the density of the ion, with the statistical weight
    1.  The NLTE operator has the same rule for its rates.

    Parameters
    ----------
    atomic_data : AtomicData

    Attributes
    ----------
    level_element, level_stage : tch.Tensor
        (n_levels,) position of the element of each level in the axis
        "elements", and its ion stage.
    level_has_parent : tch.Tensor
        (n_levels,) bool.  True when the axis "ion_stages" has the next
        stage.
    level_parent_level : tch.Tensor
        (n_levels,) the parent level, or -1 for a level with no parent and
        for a parent that is a bare stage.
    level_parent_weight : tch.Tensor
        (n_levels,) statistical weight of the parent.
    level_ionization_energy : tch.Tensor
        (n_levels,) ionization energy of each level [erg].
    """

    def __init__(self, atomic_data):
        data = atomic_data
        device = data.device
        self.atomic_data = data
        self.occupation = OccupationProbability(data)
        level_ion = data.level_ion
        self.level_element = data.ion_element[level_ion].contiguous()
        self.level_stage = data.ion_stage[level_ion].contiguous()
        self.level_ionization_energy = (
            (data.ion_potential[level_ion] - data.level_energy) * cst.ev2erg).clamp_min(0.0)
        # The ground level and its weight for each ion, or -1 for an ion
        # that is a bare stage
        ion_ground_level = tch.full((data.n_ions,), -1, device=device, dtype=tch.long)
        ion_ground_weight = tch.ones((data.n_ions,), device=device, dtype=stg.DTYPE)
        level_start = data.ion_level_start.tolist()
        for ion in range(data.n_ions):
            levels = slice(level_start[ion], level_start[ion + 1])
            if levels.stop > levels.start and bool((data.level_weight[levels] > 0.0).any()):
                ground = levels.start + int(tch.argmin(data.level_energy[levels]))
                ion_ground_level[ion] = ground
                ion_ground_weight[ion] = float(data.level_weight[ground].clamp_min(1.0))
        next_stage = self.level_stage + 1
        self.level_has_parent = next_stage < data.n_stages
        self._parent_stage = next_stage.clamp_max(data.n_stages - 1)
        parent_ion = tch.where(
            self.level_has_parent,
            data.ion_index[data.ion_Z[level_ion], self._parent_stage],
            tch.full_like(level_ion, -1))
        has_parent_ion = parent_ion >= 0
        self.level_parent_level = tch.where(has_parent_ion,
                                            ion_ground_level[parent_ion.clamp_min(0)],
                                            tch.full_like(parent_ion, -1))
        self.level_parent_weight = tch.where(has_parent_ion,
                                             ion_ground_weight[parent_ion.clamp_min(0)],
                                             tch.ones_like(ion_ground_weight[:1]))
        self._weight_ratio = data.level_weight / (2.0 * self.level_parent_weight)

    def ParentDensity(self, n_element, ion_fraction, level_population):
        """
        (n_cells, n_levels) number density of the parent of each level
        [cm^-3], or zero for a level with no parent.

        Parameters
        ----------
        n_element : tch.Tensor
            (n_cells, n_elements) number density of each element.
        ion_fraction : tch.Tensor
            (n_cells, n_elements, n_stages)
        level_population : tch.Tensor
            (n_cells, n_levels) fraction of each ion in each level.
        """
        n_parent_ion = (n_element[:, self.level_element]
                        * ion_fraction[:, self.level_element, self._parent_stage])
        ground_fraction = tch.where((self.level_parent_level >= 0)[None, :],
                                    level_population[:, self.level_parent_level.clamp_min(0)],
                                    tch.ones_like(n_parent_ion))
        return tch.where(self.level_has_parent[None, :], n_parent_ion * ground_fraction,
                         tch.zeros_like(n_parent_ion))

    def LevelDensity(self, T_gas, n_e, number_density, parent_density):
        """
        (n_cells, n_levels) Saha-Boltzmann number density of each level
        [cm^-3].

        Parameters
        ----------
        T_gas : tch.Tensor
            (n_cells,) [K]
        n_e : tch.Tensor
            (n_cells,) [cm^-3]
        number_density : tch.Tensor
            (n_cells,) number density of atoms and ions, for the occupation
            probability [cm^-3].
        parent_density : tch.Tensor
            (n_cells, n_levels) from ParentDensity.
        """
        kT = cst.kB * T_gas
        thermal_volume = (cst.h_planck ** 2 / (2.0 * math.pi * cst.m_e * kT)) ** 1.5
        energy_over_kT = self.level_ionization_energy[None, :] / kT[:, None]
        density = (parent_density * self.occupation(number_density, n_e)
                   * self._weight_ratio[None, :] * (thermal_volume * n_e)[:, None]
                   * tch.exp(energy_over_kT.clamp_max(_EXPONENT_MAX)))
        return tch.where(energy_over_kT < _EXPONENT_MAX, density, tch.zeros_like(density))

    def FromFields(self, block):
        """
        The Saha-Boltzmann number density of each level and the number
        density of each level from the fields of a mesh or a block.

        Returns
        -------
        saha_boltzmann_density : tch.Tensor
            (n_cells, n_levels) [cm^-3]
        level_density : tch.Tensor
            (n_cells, n_levels) [cm^-3]
        """
        n_element = block.composition.ElementNumberDensity(block)
        ion_fraction = block.gas.ion_fraction
        level_population = block.gas.level_population
        level_density = (n_element[:, self.level_element]
                         * ion_fraction[:, self.level_element, self.level_stage]
                         * level_population)
        parent_density = self.ParentDensity(n_element, ion_fraction, level_population)
        number_density = block.composition.NumberDensity(block)
        return self.LevelDensity(block.gas.T_gas, block.gas.n_e, number_density,
                                 parent_density), level_density
