import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.opacity import OpacityComponent
from radpy.utils import Planck as plk

DEVICE = "cpu"
N_CELLS = 5
N_BINS = 30

def _Mesh():
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 10.0, N_CELLS + 1), device=DEVICE)
    mesh.AttachSpectrum(rp.SpectrumGrid(1e13, 1e16, N_BINS, device=DEVICE))
    mesh.Require([fields.DENSITY, fields.T_GAS])
    mesh.gas.density = np.linspace(1.0, 3.0, N_CELLS)
    mesh.gas.T_gas = np.linspace(5e3, 2e4, N_CELLS)
    return mesh

def test_gray_opacity():
    mesh = _Mesh()
    rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=0.2, kappa_scat=0.5)])(mesh)
    density = mesh.gas.density[:, None].expand(N_CELLS, N_BINS)
    assert tch.allclose(mesh.opacity.alpha_abs, 0.2 * density)
    assert tch.allclose(mesh.opacity.alpha_scat, 0.5 * density)

# Without an emissivity from the component, the emissivity is alpha_abs times
# the mean of the Planck function in the bin (Kirchhoff law)
def test_kirchhoff_emissivity():
    mesh = _Mesh()
    rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=0.2)])(mesh)
    spectrum = mesh.spectrum
    planck_mean = plk.PlanckBinIntegral(spectrum.nu_edges, mesh.gas.T_gas) / spectrum.dnu
    assert tch.allclose(mesh.opacity.emissivity, mesh.opacity.alpha_abs * planck_mean,
                        rtol=1e-13)
    # The frequency integral is alpha_abs * sigma T^4 / pi for a grid that
    # holds the full spectrum.  The tolerance covers the rounded value of
    # a_rad in the constants
    wide = rp.mesh.Spherical1D([0.0, 1.0], device=DEVICE)
    wide.AttachSpectrum(rp.SpectrumGrid(1e9, 1e19, 400, device=DEVICE))
    wide.Require([fields.DENSITY, fields.T_GAS])
    wide.gas.density = 2.0
    wide.gas.T_gas = 1e4
    rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=0.2)])(wide)
    integral = float((wide.opacity.emissivity * wide.spectrum.dnu).sum())
    expected = 0.4 * cst.a_rad * cst.c_light / (4.0 * np.pi) * 1e16
    assert abs(integral / expected - 1.0) < 1e-5

def test_pure_scattering_has_no_emissivity():
    mesh = _Mesh()
    rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_scat=1.0)])(mesh)
    assert float(mesh.opacity.alpha_abs.abs().max()) == 0.0
    assert float(mesh.opacity.emissivity.abs().max()) == 0.0

class _Lamp(OpacityComponent):
    """A component with its own emissivity."""
    reads = (fields.DENSITY,)

    def Compute(self, block):
        shape = (block.n_cells, block.spectrum.n_bins)
        return (tch.full(shape, 2.0, dtype=tch.float64), None,
                tch.full(shape, 7.0, dtype=tch.float64))

def test_components_add_and_keep_their_own_emissivity():
    mesh = _Mesh()
    rp.opacity.TotalOpacity([_Lamp(), rp.opacity.Gray(kappa_abs=0.2, kappa_scat=0.5)])(mesh)
    density = mesh.gas.density[:, None].expand(N_CELLS, N_BINS)
    assert tch.allclose(mesh.opacity.alpha_abs, 2.0 + 0.2 * density)
    planck_mean = (plk.PlanckBinIntegral(mesh.spectrum.nu_edges, mesh.gas.T_gas)
                   / mesh.spectrum.dnu)
    assert tch.allclose(mesh.opacity.emissivity, 7.0 + 0.2 * density * planck_mean,
                        rtol=1e-13)

def test_total_opacity_records_the_fields_of_its_components():
    mesh = _Mesh()
    opacity = rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=0.2)])
    assert fields.DENSITY in opacity.reads and fields.T_GAS in opacity.reads
    opacity(mesh)
    text = mesh.Describe(show=False)
    density_row = [line for line in text.splitlines() if line.startswith("gas.density")][0]
    assert "Gray" in density_row and "TotalOpacity" in density_row

def test_opacity_needs_a_frequency_grid():
    mesh = rp.mesh.Spherical1D([0.0, 1.0], device=DEVICE)
    with pytest.raises(ValueError, match="AttachSpectrum"):
        rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=1.0)])(mesh)

# For pure hydrogen, the Compton coefficient is density / m_H * sigma_T and
# the photoelectric coefficient uses Z^5 / A = 1
def test_gamma_ray_coefficients():
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 1.0, 4), device=DEVICE)
    composition = rp.Composition(Z=[1, 26], A=[1, 56])
    mesh.AttachComposition(composition)
    mesh.Require(fields.DENSITY)
    mesh.gas.density = np.array([1.0, 2.0, 4.0])
    mesh.gas.mass_fraction = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    rp.opacity.GammaRay()(mesh)
    compton = mesh.opacity.gamma_compton_coefficient
    photoelectric = mesh.opacity.gamma_photoelectric_coefficient
    assert abs(float(compton[0]) / (cst.sigma_T / cst.amu2g) - 1.0) < 1e-13
    assert abs(float(compton[1] / compton[0]) - 2.0) < 1e-13
    assert abs(float(compton[2]) / (4.0 * 26 / (56 * cst.amu2g) * cst.sigma_T) - 1.0) < 1e-13
    assert abs(float(photoelectric[2] / photoelectric[0]) - 4.0 * 26 ** 5 / 56) < 1e-6
    fine_structure = cst.e_charge ** 2 / (cst.hbar * cst.c_light)
    expected = (cst.sigma_T * fine_structure ** 4 * 4.0 * 2.0 ** 0.5
                * (cst.m_e * cst.c_light ** 2 / (1e6 * cst.ev2erg)) ** 3.5 / cst.amu2g)
    assert abs(float(photoelectric[0]) / expected - 1.0) < 1e-12
