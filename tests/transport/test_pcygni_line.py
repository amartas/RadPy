import math
import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.transport.IMC import Packets
from radpy.utils import Sampling
from tests.support import (needs_library, needs_atomic_data, AtomicDataPath, OutputPath,
                           SimWithPackets)

# P-Cygni profile of one line.
#
# A photosphere at the velocity V_PHOT emits a continuum that is flat in
# F_nu into an envelope in homologous expansion, which goes to the velocity
# V_MAX.  The envelope is neutral hydrogen, and the frequency grid holds one
# line, Lyman alpha.  The line scatters (line_epsilon = 0), and its Sobolev
# optical depth is approximately 7e4 in each cell.  The photosphere absorbs
# the radiation that comes back to it.
#
# The escaped spectrum has an analytic form (_AnalyticProfile).  The test
# moves the same envelope with three line treatments:
# 1. line resonances
# 2. line resonances with downbranching
# 3. the expansion opacity of the frequency bins
#
# The first two must agree with the analytic profile.  The expansion opacity
# cannot: a packet that crosses the bin of the line interacts with a
# probability of 1 - exp(-1) or less, so the absorption trough is too
# shallow.  The plot shows the profile with line resonances and
# downbranching and the analytic profile.
#
# The analytic profile is of the first order in v / c, and the transport has
# the exact Doppler shift.  The blue edge of the trough is at
# lambda_0 (1 - V_MAX / c) = 1134.6 Angstrom in the analytic profile and at
# lambda_0 gamma (1 - V_MAX / c) = 1137.1 Angstrom in the transport.  The
# two profiles thus differ in the steep part of the trough near the edge.

pytestmark = [needs_library, needs_atomic_data]

T_EXPANSION = 10.0 * cst.day2s
V_PHOT = 1.0e9
V_MAX = 2.0e9
DENSITY = 1.0e-18
T_GAS = 6.0e3
LAMBDA_MIN_A = 1050.0
LAMBDA_MAX_A = 1400.0
N_CELLS = 100
N_BINS = 300
N_PACKETS = 5000000
DT = 1.0e8
RESONANCE_TAU_MIN = 0.01
# Wavelength at which the continuum of each profile is one
LAMBDA_NORMALIZATION_A = 1350.0
LAMBDA_COMPARE_MIN_A = 1100.0
LAMBDA_COMPARE_MAX_A = 1400.0
# Largest mean difference between a profile with line resonances and the
# analytic profile, relative to the mean of the analytic profile.  The
# normalization at one wavelength moves this number by approximately 0.02
# between two seeds
TOLERANCE = 0.08
# Largest minimum of the absorption trough of a profile with line
# resonances.  The analytic minimum is 0.11
TROUGH_MIN_MAX = 0.25

def _AnalyticProfile(wavelength_A, line_wavelength_A):
    """
    F_lambda of the P-Cygni profile of a line with a large Sobolev optical
    depth in a homologous envelope, with a continuum of one at
    LAMBDA_NORMALIZATION_A (Sapar et al. 2003,
    https://link.springer.com/article/10.1023/A:1026374800760).

    In units of the outer radius, the photosphere has the radius
    q = V_PHOT / V_MAX.  To the first order in v / c, the radiation with the
    shift x = c (lambda - lambda_0) / (lambda_0 V_MAX) interacts with the
    line on the plane z = x, where z is the coordinate along the line of
    sight, away from the observer.  The line scatters isotropically, and its
    source function is W(r) times the intensity of the photosphere, where
    W(r) = (1 - sqrt(1 - q^2 / r^2)) / 2 is the dilution factor.  The
    photosphere is a disk with a uniform brightness.

    The function G is the integral of W(r) r dr.  E is the emission of the
    part of the plane that is not in front of or behind the photosphere.  A
    is the emission minus the absorption of the part of the plane in front
    of the photosphere (x < 0), where the line removes the radiation of the
    photosphere.  The photosphere hides the part of the plane behind it.
    """
    q = V_PHOT / V_MAX
    x = cst.c_light * (wavelength_A - line_wavelength_A) / (line_wavelength_A * V_MAX)

    def G(radius):
        root = np.sqrt(np.maximum(radius * radius - q * q, 0.0))
        return 0.25 * (radius * radius - radius * root + q * q * np.log(radius + root))

    def H(radius):
        return G(radius) - 0.5 * radius * radius

    radius_low = np.maximum(q, np.abs(x))
    radius_high = np.minimum(1.0, np.sqrt(q * q + x * x))
    A = np.where((x < 0.0) & (radius_low < radius_high), H(radius_high) - H(radius_low), 0.0)
    E = np.where(x * x < 1.0 - q * q, G(1.0) - G(np.sqrt(q * q + x * x)), 0.0)
    ratio = np.where(np.abs(x) <= 1.0, 1.0 + (2.0 / (q * q)) * (A + E), 1.0)
    return (LAMBDA_NORMALIZATION_A / wavelength_A) ** 2 * ratio

def _Envelope():
    """
    The envelope of neutral hydrogen with its opacity fields.

    Returns
    -------
    mesh : Spherical1D
    line_wavelength_A : float
        Rest wavelength of the one line of the frequency grid.
    """
    composition = rp.Composition(
        Z=[1], A=[1], atomic_weight=[cst.standard_atomic_mass[1] / cst.amu2g])
    mesh = rp.mesh.Spherical1D(np.linspace(V_PHOT * T_EXPANSION, V_MAX * T_EXPANSION,
                                           N_CELLS + 1), flow="homologous", t=T_EXPANSION)
    mesh.SetBorder("r_inner", "absorb")
    mesh.AttachSpectrum(rp.SpectrumGrid(cst.c_light / (LAMBDA_MAX_A * cst.AA2cm),
                                        cst.c_light / (LAMBDA_MIN_A * cst.AA2cm), N_BINS))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS, fields.N_E])
    mesh.gas.mass_fraction = 1.0
    mesh.gas.density = DENSITY
    mesh.gas.T_gas = T_GAS
    mesh.gas.n_e = 1.0e2
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    # The LTE operator gives the level populations.  At this density, LTE
    # ionizes hydrogen, so the test then makes the gas neutral
    rp.atomic.LTE(atomic_data)(mesh)
    ion_fraction = tch.zeros_like(mesh.gas.ion_fraction)
    ion_fraction[:, 0, 0] = 1.0
    mesh.gas.ion_fraction = ion_fraction
    mesh.gas.n_e = 0.0
    opacity = rp.opacity.TotalOpacity([rp.opacity.BoundBound_Sobolev(atomic_data,
                                                                     line_epsilon=0.0)])
    opacity(mesh)
    assert float(mesh.opacity.alpha_abs.abs().max()) == 0.0
    line_table = mesh.axes["lines"].coordinate
    assert line_table.n_lines == 1
    return mesh, float(cst.c_light / line_table.line_nu[0] / cst.AA2cm)

def _PhotospherePackets(mesh, n_packets, E_total, dt):
    """
    Packets that leave the inner border of the mesh at the start of the
    step.  The directions have the distribution of a surface with a uniform
    brightness (the cosine to the normal is the square root of a uniform
    random number), and the frequencies are uniform in the range of the
    grid, which is a spectrum that is flat in F_nu.
    """
    device, dtype = mesh.device, mesh.dtype
    r_inner = float(mesh.geometry.r_borders[0])
    normal = Sampling.IsotropicDirections(n_packets, device=device, dtype=dtype)
    cos_normal = tch.sqrt(tch.rand(n_packets, device=device, dtype=dtype))
    sin_normal = tch.sqrt((1.0 - cos_normal * cos_normal).clamp_min(0.0))
    azimuth = 2.0 * math.pi * tch.rand(n_packets, device=device, dtype=dtype)
    # Two unit vectors in the plane of the surface
    axis = tch.zeros_like(normal)
    axis[:, 0] = 1.0
    along_x = normal[:, 0].abs() > 0.9
    axis[along_x, 0] = 0.0
    axis[along_x, 1] = 1.0
    tangent_1 = tch.nn.functional.normalize(tch.linalg.cross(normal, axis), dim=1)
    tangent_2 = tch.linalg.cross(normal, tangent_1)
    D = (cos_normal[:, None] * normal
         + sin_normal[:, None] * (tch.cos(azimuth)[:, None] * tangent_1
                                  + tch.sin(azimuth)[:, None] * tangent_2))
    spectrum = mesh.spectrum
    packets = Packets(n_packets, device=device)
    # A small step along D puts the packets into the first cell
    packets.X = normal * r_inner + D * (1e-9 * r_inner)
    packets.D = D
    packets.nu = spectrum.nu_min + (spectrum.nu_max - spectrum.nu_min) * tch.rand(
        n_packets, device=device, dtype=dtype)
    packets.E = E_total / n_packets
    packets.idx = 0
    packets.tau_remaining = Sampling.SampleOpticalDepth(n_packets, device=device, dtype=dtype)
    packets.t_remaining = dt
    return packets

def _EscapedProfile(mesh, **line_options):
    """
    Wavelengths [Angstrom] and F_lambda of the spectrum that escapes from
    the envelope, with a continuum of one at LAMBDA_NORMALIZATION_A.
    """
    sim = SimWithPackets(mesh, _PhotospherePackets(mesh, N_PACKETS, 1.0, DT))
    imc = rp.transport.IMC(n_packets={}, max_substeps=1000000, **line_options)
    imc(sim, DT)
    # The step is much longer than the light crossing time of the envelope
    assert sim.packets.n == 0
    absorbed = sim.border_energy.total["r_inner"]
    assert sim.observer.E_escaped + absorbed > 0.9
    nu = mesh.spectrum.nu.cpu().numpy()
    wavelength = cst.c_light / nu
    F_lambda = (sim.observer.Energy()[0, 0, 0] / mesh.spectrum.dnu.cpu().numpy()
                * cst.c_light / wavelength ** 2)
    order = np.argsort(wavelength)
    wavelength_A = wavelength[order] / cst.AA2cm
    F_lambda = F_lambda[order]
    return wavelength_A, F_lambda / np.interp(LAMBDA_NORMALIZATION_A, wavelength_A, F_lambda)

def _ProfilePlot(wavelength_A, F_lambda, line_wavelength_A):
    """
    Write the plot that compares an escaped profile with the analytic
    profile.

    Parameters
    ----------
    wavelength_A, F_lambda : np.ndarray
        The escaped profile (_EscapedProfile).
    line_wavelength_A : float
        Rest wavelength of the line [Angstrom].

    Returns
    -------
    str
        Path of the plot.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    wavelength_fine_A = np.linspace(LAMBDA_COMPARE_MIN_A, LAMBDA_COMPARE_MAX_A, 1200)
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    axis.plot(wavelength_fine_A, _AnalyticProfile(wavelength_fine_A, line_wavelength_A),
              color="black", lw=1.5, label="analytic")
    axis.step(wavelength_A, F_lambda, where="mid", color="darkorange", lw=1.0,
              label="RadPy")
    axis.axvline(line_wavelength_A, ls="--", color="gray", lw=1.0)
    axis.set_xlim(LAMBDA_COMPARE_MIN_A, LAMBDA_COMPARE_MAX_A)
    axis.set_ylim(0.0001, 1.99999)
    axis.set_xlabel(r"Wavelength [$\mathrm{\AA}$]", fontsize=16)
    axis.set_ylabel(r"$F_\lambda/F_\lambda$" + f" ({LAMBDA_NORMALIZATION_A:.0f}" + r"$\,\mathrm{\AA}$)", fontsize=16)
    #axis.set_title("P-Cygni profile of Lyman alpha: "
    #               f"photosphere at {V_PHOT / 1.0e8:.0f}, envelope to "
    #               rf"{V_MAX / 1.0e8:.0f} $\times 10^3$ km s$^{{-1}}$", fontsize=10)
    axis.legend(loc="lower right", fontsize=16)
    axis.tick_params(which="both", labelsize=14)
    path = OutputPath("pcygni_line.png")
    figure.savefig(path, dpi=300)
    plt.close(figure)
    return path

def test_pcygni_profile():
    mesh, line_wavelength_A = _Envelope()
    runs = {
        "line resonances": dict(line_resonance=True,
                                line_resonance_tau_min=RESONANCE_TAU_MIN),
        "line resonances and downbranching": dict(
            line_resonance=True, line_resonance_tau_min=RESONANCE_TAU_MIN,
            line_downbranching=True),
        "expansion opacity": dict()}
    profiles = {label: _EscapedProfile(mesh, **options) for label, options in runs.items()}
    trough_min_A = line_wavelength_A * (1.0 - V_MAX / cst.c_light)
    mean_error, trough_min = {}, {}
    for label, (wavelength_A, F_lambda) in profiles.items():
        compare = ((wavelength_A >= LAMBDA_COMPARE_MIN_A)
                   & (wavelength_A <= LAMBDA_COMPARE_MAX_A))
        analytic = _AnalyticProfile(wavelength_A[compare], line_wavelength_A)
        mean_error[label] = float(np.abs(F_lambda[compare] - analytic).mean()
                                  / analytic.mean())
        in_trough = (wavelength_A >= trough_min_A) & (wavelength_A <= line_wavelength_A)
        trough_min[label] = float(F_lambda[in_trough].min())

    plot_path = _ProfilePlot(*profiles["line resonances and downbranching"],
                             line_wavelength_A)
    print(f"mean errors: {mean_error}, trough minima: {trough_min}, plot: {plot_path}")

    for label in ("line resonances", "line resonances and downbranching"):
        assert mean_error[label] <= TOLERANCE
        assert trough_min[label] <= TROUGH_MIN_MAX
    # The expansion opacity of a bin gives a trough that is too shallow
    assert mean_error["expansion opacity"] > mean_error["line resonances"]
    assert trough_min["expansion opacity"] > TROUGH_MIN_MAX
