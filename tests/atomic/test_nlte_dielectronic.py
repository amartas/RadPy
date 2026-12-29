import math
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy.utils import Planck as plk
from tests.support import needs_library, needs_atomic_data
from tests.atomic.nlte_support import (SimpleAtomicData, UniformMesh, LTEStateMesh,
                                       ProcessRates)

pytestmark = [needs_library]

# These tests check the process DielectronicRecombination: the file of the
# fits, the rate coefficients, the ions that get a rate, the position of the
# rate in the rate matrix, and the effect on a gas in LTE

FITS_TEXT = """# Z stage c_1 E_1 [c_2 E_2 ...]
2 0 1.0e-3 1.0e4 2.0e-4 3.0e5   # He II -> He I
26 1 5.0e-2 2.0e5
"""

def test_fits_file_and_rate_coefficients(tmp_path):
    path = tmp_path / "dielectronic_fits.txt"
    path.write_text(FITS_TEXT)
    fits = rp.atomic.LoadDielectronicFits(str(path))
    assert fits == {(2, 0): ([1.0e-3, 2.0e-4], [1.0e4, 3.0e5]), (26, 1): ([5.0e-2], [2.0e5])}
    # An element with two ion stages has the atomic number 2
    atomic_data = SimpleAtomicData([[2, 1]])
    mesh = UniformMesh(atomic_data, 2)
    T_gas = tch.tensor([1.0e4, 3.0e4], device=mesh.device, dtype=tch.float64)
    process = rp.atomic.DielectronicRecombination(fits, constant=7.0e-12)
    nlte = rp.atomic.NLTE(atomic_data, processes=[process])
    nlte.Prepare(mesh)
    # The recombination into the neutral atom has the fit, and the bare
    # nucleus has no dielectronic recombination
    layout = nlte.layout
    assert process.parent_state.tolist() == [layout.State(0, 1)]
    assert process.lower_state.tolist() == [layout.State(0, 0)]
    assert process.constant_coefficient.tolist() == [0.0]
    coefficient = process.Coefficients(T_gas)
    for cell, T in enumerate(T_gas.tolist()):
        analytic = T ** -1.5 * (1.0e-3 * math.exp(-1.0e4 / T) + 2.0e-4 * math.exp(-3.0e5 / T))
        assert float(coefficient[cell, 0]) == pytest.approx(analytic, rel=1e-12)
    # An ion without a fit has the constant
    process = rp.atomic.DielectronicRecombination(constant=7.0e-12)
    process.Prepare(layout, mesh)
    assert tch.allclose(process.Coefficients(T_gas), tch.full((2, 1), 7.0e-12,
                                                             device=mesh.device,
                                                             dtype=tch.float64))
    with pytest.raises(ValueError, match="a line must be"):
        path.write_text("2 0 1.0e-3\n")
        rp.atomic.LoadDielectronicFits(str(path))

def test_bare_nucleus_has_no_rate():
    # The first element has three ion stages and the second element has one,
    # so their atomic numbers are 3 and 1.  The stage above the last ion of
    # each element is the bare nucleus
    atomic_data = SimpleAtomicData([[3, 2, 1], [2]])
    mesh = UniformMesh(atomic_data, 2)
    process = rp.atomic.DielectronicRecombination()
    nlte = rp.atomic.NLTE(atomic_data, processes=[process])
    nlte.Prepare(mesh)
    layout = nlte.layout
    heavy = atomic_data.elements.tolist().index(3)
    # Stage 1 -> stage 0 and stage 2 -> stage 1 of the heavy element.  The
    # element with one electron has no ion with a bound electron
    assert process.parent_state.tolist() == [layout.State(heavy, 1), layout.State(heavy, 2)]
    assert process.lower_state.tolist() == [layout.State(heavy, 0), layout.State(heavy, 1)]

def test_rate_in_the_rate_matrix():
    atomic_data = SimpleAtomicData([[2, 1]])
    n_cells, n_e = 3, 5.0e9
    mesh = UniformMesh(atomic_data, n_cells, T_gas=1.2e4, n_e=n_e)
    process = rp.atomic.DielectronicRecombination(constant=1e-11)
    nlte = rp.atomic.NLTE(atomic_data, processes=[process], fixed_n_e=True)
    (rate,), occupation = ProcessRates(nlte, mesh, process)
    layout = nlte.layout
    ground, ion_ground = layout.State(0, 0), layout.State(0, 1)
    # One rate, from the ground state of the ion into the ground state of
    # the atom, for each ion and with the occupation probability of the
    # ground state of the atom
    expected = tch.zeros_like(rate)
    expected[:, ground, ion_ground] = n_e * 1e-11 * occupation[:, ground]
    assert tch.allclose(rate, expected, rtol=1e-13, atol=0.0)
    assert float(rate[:, ground, ion_ground].min()) > 0.0

def test_recombination_and_ionization_balance():
    # With an ionization rate from the test as the only other process, the
    # two stages have the ratio n_ion / n_atom = ionization rate /
    # (n_e * coefficient * occupation)
    atomic_data = SimpleAtomicData([[1, 1]])
    mesh = UniformMesh(atomic_data, 4, T_gas=8.0e3, n_e=[1e8, 1e9, 1e10, 1e11])
    ionization_rate = tch.tensor([[1e-3], [2e-2], [5e-1], [3e-4]], dtype=tch.float64)
    dielectronic = rp.atomic.DielectronicRecombination(constant=2e-11)
    nlte = rp.atomic.NLTE(atomic_data, processes=[
        rp.atomic.FixedRates([(0, 0, 0)], [(0, 1, 0)], ionization_rate), dielectronic],
        fixed_n_e=True)
    nlte(mesh)
    assert nlte.last_n_failed_cells == 0
    (_,), occupation = ProcessRates(nlte, mesh, dielectronic)
    ratio = mesh.gas.ion_fraction[:, 0, 1] / mesh.gas.ion_fraction[:, 0, 0]
    analytic = ionization_rate[:, 0].to(mesh.device) / (
        mesh.gas.n_e * 2e-11 * occupation[:, nlte.layout.State(0, 0)])
    assert tch.allclose(ratio, analytic, rtol=1e-10)
    # The bare nucleus gets no atoms, because no rate goes into it
    assert float(mesh.gas.ion_fraction[:, 0, 2].abs().max()) == 0.0
