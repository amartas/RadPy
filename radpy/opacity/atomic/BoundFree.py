import torch as tch
from ... import constants as cst
from ...atomic.BoundFreeCrossSection import BoundFreeSigma
from ...atomic.SahaBoltzmann import SahaBoltzmannLevels
from ...mesh import StandardFields as fld
from ..Opacity import OpacityComponent

# Largest number of elements of the (levels x bins) temporary tensors
_ELEMENT_BUDGET = 16 * 1024 * 1024
# The cross section table is in 32-bit floats in units of megabarn
_SIGMA_UNIT = 1.0e-18

class BoundFree(OpacityComponent):
    """
    Bound-free absorption (photoionization) from the level populations.

    The absorption coefficient of a level with the number density n is
    sigma (n - n_star exp(-h nu / kT)) (Mihalas 1978, chapter 7).  n_star is
    the Saha-Boltzmann number density of the level for the number density of
    the ground state of the next ion stage and the electron density of the
    mesh (SahaBoltzmannLevels).  The second term is the stimulated
    recombination.  The component reads the two populations from the mesh,
    so it is correct for LTE populations and for NLTE populations.  For LTE
    populations, n_star = n and the correction is 1 - exp(-h nu / kT).  A
    level with no next ion stage has no stimulated emission.  The
    coefficient of a bin is not less than zero.

    The component makes a table of the cross section of each level at the
    bin centers of the frequency grid one time for each grid.

    Parameters
    ----------
    atomic_data : AtomicData
    """
    reads = (fld.LEVEL_POPULATION, fld.ION_FRACTION, fld.T_GAS, fld.N_E, fld.DENSITY,
             fld.MASS_FRACTION)

    def __init__(self, atomic_data):
        self.atomic_data = atomic_data
        self.saha_boltzmann = SahaBoltzmannLevels(atomic_data)
        self._tables = {}

    def Prepare(self, mesh):
        self.atomic_data.CheckDevice(mesh)
        super().Prepare(mesh)

    def BytesPerCell(self, mesh):
        return 8 * (6 * mesh.spectrum.n_bins + 24 * self.atomic_data.n_levels)

    @tch.no_grad()
    def SigmaTable(self, spectrum):
        """
        Cross section table for a frequency grid.

        Returns
        -------
        dict or None
            None when no level has a table.  The dict has these keys:

            - sigma: (n_levels_with_table, n_bins) float32 cross sections in
              megabarn.
            - level: level index of each row.
            - element: position of the element of each row in the composition.
            - stage: ion stage of each row.
        """
        if spectrum in self._tables:
            return self._tables[spectrum]
        data = self.atomic_data
        level = (data.level_bound_free_table >= 0).nonzero(as_tuple=False).squeeze(1)
        table = None
        if level.numel() > 0:
            # right=True because the first level of an ion is at the start
            # index of the ion and must not go to the ion before it
            ion = tch.bucketize(level, data.ion_level_start, right=True) - 1
            binding_energy = (data.ion_potential[ion] - data.level_energy[level]) * cst.ev2erg
            nu_threshold = (binding_energy / cst.h_planck).clamp_min(0.0)
            n_levels, n_bins = int(level.numel()), spectrum.n_bins
            sigma = tch.zeros((n_levels, n_bins), device=data.device, dtype=tch.float32)
            levels_per_chunk = max(1, _ELEMENT_BUDGET // max(1, n_bins))
            for first in range(0, n_levels, levels_per_chunk):
                rows = slice(first, min(n_levels, first + levels_per_chunk))
                nu = spectrum.nu[None, :].expand(rows.stop - rows.start, n_bins)
                sigma[rows] = (BoundFreeSigma(data, data.level_bound_free_table[level[rows]],
                                              nu, nu_threshold[rows])
                               / _SIGMA_UNIT).to(tch.float32)
            table = dict(sigma=sigma, level=level, element=data.ion_element[ion],
                         stage=data.ion_stage[ion])
        self._tables[spectrum] = table
        return table

    @staticmethod
    def BinSum(level_density, sigma):
        """
        (n_cells, n_bins) sum of level_density * sigma across the levels
        [cm^-1], for a density with the two signs.

        A 64-bit product is slow on consumer GPUs.  The division of each
        row by its largest value keeps the 32-bit product accurate to
        approximately 1e-5 of the largest term.
        """
        row_scale = level_density.abs().amax(dim=1, keepdim=True).clamp_min(1e-300)
        product = ((level_density / row_scale).to(tch.float32) @ sigma).to(level_density.dtype)
        return product * (row_scale * _SIGMA_UNIT)

    @tch.no_grad()
    def Compute(self, block):
        table = self.SigmaTable(block.spectrum)
        if table is None:
            return None, None, None
        saha_boltzmann_density, level_density = self.saha_boltzmann.FromFields(block)
        alpha_abs = self.Absorption(block, table, level_density[:, table["level"]],
                                    saha_boltzmann_density[:, table["level"]])
        return alpha_abs, None, None

    def Absorption(self, block, table, level_density, saha_boltzmann_density):
        """
        (n_cells, n_bins) absorption coefficient [cm^-1] from the number
        density and the Saha-Boltzmann number density of each level of the
        table (n_cells, n_table_levels).
        """
        # With the Boltzmann factor b = exp(-h nu / kT), the sum of
        # sigma (n - n_star b) is
        #     (1 - b) sum of sigma n + b sum of sigma (n - n_star).
        # The difference n - n_star is in 64 bits.  It is zero for LTE
        # populations, so the 32-bit products do not subtract two almost
        # equal sums
        absorption = self.BinSum(level_density, table["sigma"])
        departure = self.BinSum(level_density - saha_boltzmann_density, table["sigma"])
        boltzmann_factor = tch.exp((-cst.h_planck * block.spectrum.nu[None, :])
                                   / (cst.kB * block.gas.T_gas[:, None]))
        alpha_abs = (1.0 - boltzmann_factor) * absorption + boltzmann_factor * departure
        return alpha_abs.clamp_min(0.0)
