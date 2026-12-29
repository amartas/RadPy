import numpy as np
import torch as tch
from . import constants as cst
from . import settings as stg
from .mesh import StandardFields as fld

class Composition:
    """
    Table of the isotopes of a mesh.

    gas.mass_fraction has one column for each isotope, in the sequence of
    this table.  The atomic operators use the abundances of the elements,
    which are the sums of the isotope columns of each element.

    Parameters
    ----------
    Z : array of int
        (n_isotopes,) atomic number of each isotope.
    A : array of int
        (n_isotopes,) mass number of each isotope.
    atomic_weight : array of float, optional
        (n_isotopes,) mass of each isotope in atomic mass units.  The
        default is `A`.

    Attributes
    ----------
    isotope_mass : np.ndarray
        (n_isotopes,) mass of one atom of each isotope [g].
    elements : np.ndarray
        (n_elements,) the different atomic numbers, in increasing order.
    element_of_isotope : np.ndarray
        (n_isotopes,) index into `elements` of each isotope.
    """

    def __init__(self, Z, A, atomic_weight=None):
        self.Z = np.asarray(Z, dtype=np.int64).reshape(-1)
        self.A = np.asarray(A, dtype=np.int64).reshape(-1)
        if self.Z.shape != self.A.shape:
            raise ValueError(f"Z has {self.Z.size} entries, but A has {self.A.size}.")
        if self.Z.size == 0:
            raise ValueError("A composition needs one or more isotopes.")
        pairs = set(zip(self.Z.tolist(), self.A.tolist()))
        if len(pairs) != self.Z.size:
            raise ValueError("Each isotope (Z, A) must occur only one time.")
        if atomic_weight is None:
            atomic_weight = self.A.astype(np.float64)
        self.atomic_weight = np.asarray(atomic_weight, dtype=np.float64).reshape(-1)
        if self.atomic_weight.shape != self.Z.shape:
            raise ValueError(f"atomic_weight has {self.atomic_weight.size} entries, "
                             f"but Z has {self.Z.size}.")
        self.isotope_mass = self.atomic_weight * cst.amu2g
        self.n_isotopes = int(self.Z.size)
        self.elements, self.element_of_isotope = np.unique(self.Z, return_inverse=True)
        self.n_elements = int(self.elements.size)
        self._tensors = {}

    def IsotopeIndex(self, Z, A):
        """Column of the isotope (Z, A) in gas.mass_fraction."""
        match = np.nonzero((self.Z == Z) & (self.A == A))[0]
        if match.size == 0:
            raise KeyError(f"The composition has no isotope with Z = {Z} and A = {A}.")
        return int(match[0])

    def HasIsotope(self, Z, A):
        return bool(((self.Z == Z) & (self.A == A)).any())

    def ElementIndex(self, Z):
        """Position of the element `Z` in composition.elements."""
        match = np.nonzero(self.elements == Z)[0]
        if match.size == 0:
            raise KeyError(f"The composition has no element with Z = {Z}.")
        return int(match[0])

    def Tensors(self, device):
        """
        The table as a dict of tensors on `device`, with these keys:

        - Z
        - A
        - isotope_mass
        - elements
        - element_of_isotope
        """
        device = tch.device(device)
        tensors = self._tensors.get(device)
        if tensors is None:
            tensors = dict(
                Z=tch.as_tensor(self.Z, device=device),
                A=tch.as_tensor(self.A, device=device),
                isotope_mass=tch.as_tensor(self.isotope_mass, device=device,
                                           dtype=stg.DTYPE),
                elements=tch.as_tensor(self.elements, device=device),
                element_of_isotope=tch.as_tensor(self.element_of_isotope, device=device))
            self._tensors[device] = tensors
        return tensors

    def _SumIsotopes(self, target, per_isotope):
        tensors = self.Tensors(target.device)
        out = tch.zeros((per_isotope.shape[0], self.n_elements),
                        device=target.device, dtype=per_isotope.dtype)
        return out.index_add_(1, tensors["element_of_isotope"], per_isotope)

    def ElementMassFraction(self, target):
        """
        (n_cells, n_elements) mass fraction of each element of a mesh or a
        block.  This is the sum of the isotope columns of the element.
        """
        return self._SumIsotopes(target, target.gas.mass_fraction)

    def ElementNumberDensity(self, target):
        """(n_cells, n_elements) number density of each element [cm^-3]."""
        isotope_mass = self.Tensors(target.device)["isotope_mass"]
        per_isotope = (target.gas.density[:, None] * target.gas.mass_fraction
                       / isotope_mass[None, :])
        return self._SumIsotopes(target, per_isotope)

    def NumberDensity(self, target):
        """(n_cells,) number density of all atoms and ions [cm^-3]."""
        isotope_mass = self.Tensors(target.device)["isotope_mass"]
        return target.gas.density * (target.gas.mass_fraction
                                     / isotope_mass[None, :]).sum(dim=1)

    def WriteNumberDensity(self, target):
        """
        Compute gas.number_density from gas.density and gas.mass_fraction
        and write it to the mesh or the block.
        """
        target.Require((fld.DENSITY, fld.MASS_FRACTION), owner="Composition",
                       access="read")
        target.Require(fld.NUMBER_DENSITY, owner="Composition")
        target.gas.number_density = self.NumberDensity(target)
        return target.gas.number_density
