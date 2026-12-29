import math
import h5py
import numpy as np
import radpy as rp
from radpy import constants as cst
from radpy.atomic import KarzasLatter as kl
from radpy.atomic.AtomicData import _HYDROGENIC_X
from tests.support import AtomicDataPath, needs_atomic_data

X_THRESHOLD = 1.0 + 1e-8
# Table 1 of Karzas and Latter (1961)
TABLE_1_LEVEL = {1: 0.7973, 2: 0.8761, 3: 0.9075}
TABLE_1_STATE = {(2, 0): 0.9346, (2, 1): 0.8567, (3, 0): 1.062, (3, 1): 1.098,
                 (3, 2): 0.7626}

def test_threshold_values_of_table_1():
    for n_principal, reference in TABLE_1_LEVEL.items():
        assert abs(kl.ExactGauntN(n_principal, X_THRESHOLD) - reference) < 5e-4
    for (n_principal, l_orbital), reference in TABLE_1_STATE.items():
        assert abs(kl.ExactGauntNL(n_principal, l_orbital, X_THRESHOLD) - reference) < 2e-3

# For n = 1, eqs. 36 and 37 of Karzas and Latter become
# g = 8 sqrt(3) pi (eta^2 / (1 + eta^2)) exp(-4 eta acot(eta))
#     / (1 - exp(-2 pi eta))
def test_closed_form_of_the_1s_state():
    for energy_over_threshold in (1.0001, 1.01, 1.5, 3.0, 30.0, 1e3, 1e5):
        eta = 1.0 / math.sqrt(energy_over_threshold - 1.0)
        reference = (8.0 * math.sqrt(3.0) * math.pi * eta * eta / (1 + eta * eta)
                     * math.exp(-4.0 * eta * math.atan(1.0 / eta))
                     / (1.0 - math.exp(-2.0 * math.pi * eta)))
        assert abs(kl.ExactGauntNL(1, 0, energy_over_threshold) / reference - 1.0) < 1e-12

def test_table_file_agrees_with_the_exact_values():
    table = np.load(kl.TABLE_PATH)
    log_x_minus_1, gaunt = table["log_xm1"], table["gbar"]
    assert gaunt.shape == (kl.N_MAX, log_x_minus_1.size)
    for n_principal in (1, 4, 15, 30):
        for column in range(0, log_x_minus_1.size, 9):
            energy_over_threshold = 1.0 + 10.0 ** log_x_minus_1[column]
            exact = kl.ExactGauntN(n_principal, float(energy_over_threshold))
            assert abs(gaunt[n_principal - 1, column] / exact - 1.0) < 1e-10

# At large n, the threshold Gaunt factor goes to 1 - 0.1728 n^(-2/3)
# (Menzel and Pekeris 1935)
def test_threshold_values_at_large_n():
    for n_principal in (10, 20, 30):
        expected = 1.0 - 0.1728 * n_principal ** (-2.0 / 3.0)
        assert abs(kl.ExactGauntN(n_principal, X_THRESHOLD) / expected - 1.0) < 0.025

def _WriteSmallDatabase(path):
    """
    A database of one element with two ions.  The neutral atom has:

    - a photoionization table for its ground level only
    - one level above the ionization potential
    - collision strengths for one line
    """
    with h5py.File(path, "w") as file:
        neutral = file.create_group("1/0")
        neutral["ion_chi"] = 13.598
        neutral["level_E"] = np.array([0.0, 10.2, 12.09, 14.0])
        neutral["level_g"] = np.array([2.0, 8.0, 18.0, 2.0])
        neutral["level_cs"] = np.array([0, -1, -1, -1])
        neutral["line_l"] = np.array([0, 0, 1, 0])
        neutral["line_u"] = np.array([1, 2, 2, 3])
        neutral["line_A"] = np.array([6.26e8, 1.67e8, 4.4e7, 1.0e8])
        table = neutral.create_group("photoion_data/cs_0")
        table["E"] = np.array([13.598, 20.0, 40.0])
        table["sigma"] = np.array([6.3e-18, 2.0e-18, 2.5e-19])
        neutral["col_lo"] = np.array([0])
        neutral["col_up"] = np.array([1])
        neutral["col_T"] = np.array([1.0e3, 1.0e4, 1.0e5])
        neutral["col_Omega"] = np.array([[0.5, 1.0, 2.0]])
        ion = file.create_group("1/1")
        ion["ion_chi"] = 54.4
        ion["level_E"] = np.array([0.0])
        ion["level_g"] = np.array([1.0])
        ion["level_cs"] = np.array([-1])
        ion["line_l"] = np.array([], dtype=np.int64)
        ion["line_u"] = np.array([], dtype=np.int64)
        ion["line_A"] = np.array([], dtype=np.float64)

def test_loader_layout(tmp_path):
    path = str(tmp_path / "small_database.h5")
    _WriteSmallDatabase(path)
    data = rp.atomic.LoadAtomicData(path, rp.Composition(Z=[1], A=[1]), device="cpu")
    # The loader removes the level above the ionization potential and its line
    assert data.n_ions == 2 and data.n_levels == 4 and data.n_lines == 3
    assert data.ion_level_start.tolist() == [0, 3, 4]
    assert data.ion_line_start.tolist() == [0, 3, 3]
    assert data.ion_index.tolist() == [[-1, -1, -1], [0, 1, -1]]
    assert data.level_ion.tolist() == [0, 0, 0, 1]
    assert data.line_lower_level.tolist() == [0, 0, 1]
    assert data.line_upper_level.tolist() == [1, 2, 2]
    energy = np.array([0.0, 10.2, 12.09])
    weight = np.array([2.0, 8.0, 18.0])
    lower, upper = np.array([0, 0, 1]), np.array([1, 2, 2])
    nu = (energy[upper] - energy[lower]) * cst.ev2erg / cst.h_planck
    assert np.allclose(data.line_nu.numpy(), nu, rtol=1e-14)
    cross_section = ((cst.c_light / nu) ** 2 * weight[upper] / weight[lower]
                     / (8.0 * np.pi) * np.array([6.26e8, 1.67e8, 4.4e7]))
    assert np.allclose(data.line_cross_section.numpy(), cross_section, rtol=1e-14)
    # Only the first line has collision strengths, on the grid of the loader
    assert data.line_collision_row.tolist() == [0, -1, -1]
    expected = np.interp(data.collision_log10_T.numpy(), [3.0, 4.0, 5.0], [0.5, 1.0, 2.0])
    assert np.allclose(data.collision_strength[0].numpy(), expected, rtol=1e-14)
    assert np.allclose(data.CumulativeIonizationEnergy().numpy(),
                       [[0.0, 13.598 * cst.ev2erg, (13.598 + 54.4) * cst.ev2erg]])

def test_loader_gives_hydrogenic_tables_to_levels_without_data(tmp_path):
    path = str(tmp_path / "small_database.h5")
    _WriteSmallDatabase(path)
    data = rp.atomic.LoadAtomicData(path, rp.Composition(Z=[1], A=[1]), device="cpu")
    assert bool((data.level_bound_free_table >= 0).all())
    start = data.bound_free_start.numpy()
    table_nu = data.bound_free_nu.numpy()
    table_sigma = data.bound_free_sigma.numpy()
    level_table = data.level_bound_free_table.numpy()
    # The ground level keeps the table of the database
    rows = slice(start[level_table[0]], start[level_table[0] + 1])
    assert np.allclose(table_nu[rows],
                       np.array([13.598, 20.0, 40.0]) * cst.ev2erg / cst.h_planck, rtol=1e-14)
    assert np.allclose(table_sigma[rows], [6.3e-18, 2.0e-18, 2.5e-19], rtol=1e-14)
    # Each item has:
    # 1. the level
    # 2. the binding energy in eV
    # 3. the charge that the bound electron sees
    for level, binding_eV, core_charge in ((1, 13.598 - 10.2, 1), (2, 13.598 - 12.09, 1),
                                           (3, 54.4, 2)):
        rows = slice(start[level_table[level]], start[level_table[level] + 1])
        assert table_nu[rows].size == _HYDROGENIC_X.size
        assert np.all(np.diff(table_nu[rows]) > 0)
        binding_energy = binding_eV * cst.ev2erg
        n_effective = core_charge * math.sqrt(cst.Ry / binding_energy)
        assert abs(table_nu[rows][0] / (binding_energy / cst.h_planck) - 1.0) < 1e-12
        gaunt = float(kl.GauntFactorBF(np.array([n_effective]), np.array([1.0]))[0, 0])
        # Kramers cross section at the threshold times the Gaunt factor
        reference = 7.907e-18 * n_effective / core_charge ** 2 * gaunt
        assert abs(table_sigma[rows][0] / reference - 1.0) < 1e-3

@needs_atomic_data
def test_all_levels_of_the_database_have_a_table():
    composition = rp.Composition(Z=[1, 27], A=[1, 56])
    data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition, device="cpu")
    assert bool((data.level_bound_free_table >= 0).all())
    with h5py.File(AtomicDataPath(), "r") as file:
        hydrogen_energy = file["1/0/photoion_data/cs_0/E"][:]
        hydrogen_sigma = file["1/0/photoion_data/cs_0/sigma"][:]
    start = data.bound_free_start.numpy()
    # The ground level of H I keeps the cross section table of the database
    hydrogen_table = int(data.level_bound_free_table[
        data.ion_level_start[int(data.ion_index[1, 0])]])
    rows = slice(start[hydrogen_table], start[hydrogen_table + 1])
    assert np.allclose(data.bound_free_nu.numpy()[rows],
                       hydrogen_energy * cst.ev2erg / cst.h_planck, rtol=1e-12)
    assert np.allclose(data.bound_free_sigma.numpy()[rows], hydrogen_sigma, rtol=1e-12)
