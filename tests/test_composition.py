import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields

DEVICE = "cpu"

def _Mesh(composition, n_cells=3):
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 1.0, n_cells + 1), device=DEVICE)
    mesh.AttachComposition(composition)
    mesh.Require(fields.DENSITY)
    return mesh

def test_isotope_table():
    composition = rp.Composition(Z=[28, 1, 28, 27], A=[56, 1, 58, 56])
    assert composition.n_isotopes == 4 and composition.n_elements == 3
    assert composition.elements.tolist() == [1, 27, 28]
    assert composition.element_of_isotope.tolist() == [2, 0, 2, 1]
    assert composition.IsotopeIndex(28, 58) == 2 and composition.ElementIndex(27) == 1
    assert composition.HasIsotope(27, 56) and not composition.HasIsotope(26, 56)
    assert np.allclose(composition.isotope_mass, np.array([56, 1, 58, 56]) * cst.amu2g)
    with pytest.raises(KeyError, match="Z = 26"):
        composition.IsotopeIndex(26, 56)

def test_atomic_weight_replaces_the_mass_number():
    composition = rp.Composition(Z=[28], A=[56], atomic_weight=[55.94212776])
    assert abs(composition.isotope_mass[0] / cst.amu2g - 55.94212776) < 1e-12

def test_input_checks():
    with pytest.raises(ValueError, match="one time"):
        rp.Composition(Z=[1, 1], A=[1, 1])
    with pytest.raises(ValueError, match="entries"):
        rp.Composition(Z=[1, 2], A=[1])

# The isotopes 56Ni and 58Ni are different columns, and the element
# abundance is their sum
def test_element_abundances():
    composition = rp.Composition(Z=[28, 1, 28], A=[56, 1, 58])
    mesh = _Mesh(composition)
    mesh.gas.mass_fraction = np.array([[0.2, 0.5, 0.3], [0.0, 1.0, 0.0], [0.5, 0.0, 0.5]])
    mesh.gas.density = np.array([1.0, 2.0, 3.0])
    element_fraction = composition.ElementMassFraction(mesh)
    assert np.allclose(element_fraction.numpy(), [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])
    n_element = composition.ElementNumberDensity(mesh).numpy()
    amu = cst.amu2g
    assert np.allclose(n_element[0], [0.5 / amu, 0.2 / (56 * amu) + 0.3 / (58 * amu)])
    assert np.allclose(composition.NumberDensity(mesh).numpy(), n_element.sum(axis=1))
    composition.WriteNumberDensity(mesh)
    assert np.allclose(mesh.gas.number_density.numpy(), n_element.sum(axis=1))

def test_element_abundances_of_a_block():
    composition = rp.Composition(Z=[1, 2], A=[1, 4])
    mesh = _Mesh(composition, n_cells=4)
    mesh.gas.mass_fraction = np.array([[1.0, 0.0], [0.5, 0.5], [0.25, 0.75], [0.0, 1.0]])
    mesh.gas.density = 1.0
    block = list(mesh.Blocks(2))[1]
    assert tch.equal(composition.ElementNumberDensity(block),
                     composition.ElementNumberDensity(mesh)[2:])
