import numpy as np
import pytest
from tests.support import needs_library, needs_atomic_data
from tests.reference import compare, support

# The spectra and the light curve of examples/SN_Ia on the toy01 model must
# agree with the reference spectra (make_reference.py), which are RadPy runs
# with many more packets.  The model has spherical symmetry, so the runs on
# the 2D mesh, the 3D mesh, and the Voronoi mesh have the reference of the 1D
# mesh.  The run with the HMC operator has the reference of the IMC run.

pytestmark = [needs_library, needs_atomic_data, pytest.mark.reference, pytest.mark.slow]

N_PHI_2D = 8
# The 3D mesh has cones that are not planes and half-planes at four azimuths
N_PHI_3D, N_THETA_3D = 3, 4
# The shells of the Voronoi mesh have flat faces.  With this number of faces
# in each shell, the radius of a shell is constant to 1.4 percent (the
# standard deviation across all directions)
N_PER_SHELL_VORONOI = 48

# The 1D runs have this number of packets as a multiple of the default number
# of the example.  With the default number, some outer cells have no packets
# at early times.  Such a cell gets T_min, and the light curve of the `lines`
# run is then approximately 9 percent too low at 5.4 days
PACKET_FACTOR_1D = 4
PACKETS_1D = dict(packets_per_day=PACKET_FACTOR_1D * support.PACKETS_PER_DAY,
                  thermal_packets_per_step=PACKET_FACTOR_1D * support.THERMAL_PACKETS_PER_STEP)
# Each test run
RUNS = {
    "radeq": ("radeq", 2, PACKETS_1D),
    "ideal_gas": ("ideal_gas", 3, PACKETS_1D),
    "lines": ("lines", 4, PACKETS_1D),
    "radeq_2d": ("radeq", 5, dict(
        mesh_class="2D", n_phi=N_PHI_2D,
        packets_per_day=N_PHI_2D * support.PACKETS_PER_DAY)),
    "radeq_3d": ("radeq", 6, dict(
        mesh_class="3D", n_phi=N_PHI_3D, n_theta=N_THETA_3D,
        packets_per_day=N_PHI_3D * N_THETA_3D * support.PACKETS_PER_DAY)),
    "radeq_voronoi": ("radeq", 8, dict(
        mesh_class="Voronoi", n_per_shell=N_PER_SHELL_VORONOI,
        packets_per_day=0.5 * N_PER_SHELL_VORONOI * support.PACKETS_PER_DAY)),
    "radeq_hmc": ("radeq", 7, dict(hmc=True, tau_ddmc=20.0, tau_spatial=40.0, **PACKETS_1D)),
}
# The comparison of a run starts at this time [d].  Before it, the HMC run
# is expected to differ from the IMC run: the diffusion region holds a large
# part of the ejecta, and a packet has no exact position in a cell of the
# region (docs/hybrid_transport.md, section 8)
FIRST_DAY = {"radeq_hmc": 20.0}
# The comparison of the light curve stops at this time [d].  The run ends at
# the mesh time of 100 days, and packets that are between the model and a
# corner of the box at that time do not escape.  Such a packet has an
# observer time of 74 days or more
LAST_DAY = {"radeq_voronoi": 70.0}
# The statistics use the values above this fraction of the largest value.
# Below it, few packets carry the luminosity
SIGNAL_FRACTION = 0.05
# Limits of the root mean square and of the mean of run / reference - 1.  In
# twelve 1D runs with different seeds, the largest root mean square of the
# light curve is 0.005, and the largest mean is 0.0011
LIGHT_CURVE_RMS_MAX, LIGHT_CURVE_OFFSET_MAX = 0.01, 0.005
# The comparison of the spectra uses each frequency bin, because groups of
# bins can hide a difference on a small scale.  The root mean square is thus
# the Monte Carlo noise of one bin, which is almost the same for all seeds.
# Its largest values in the twelve runs are 0.118, 0.088, 0.064, 0.071, and
# 0.057 for these times, and the largest mean is 0.008.  The keys are the
# times of the spectra [d]
SPECTRUM_RMS_MAX = {10.0: 0.15, 20.0: 0.11, 30.0: 0.08, 50.0: 0.09, 70.0: 0.07}
SPECTRUM_OFFSET_MAX = 0.015
PLOT_LABELS = ("reference", "test run")

@pytest.fixture(scope="module", params=RUNS)
def runs(request, pytestconfig):
    """The name of a test run, the test run, and its reference."""
    reference_name, seed, keywords = RUNS[request.param]
    run = support.RunExample(f"snia_{request.param}", pytestconfig.getoption("--skip-run"),
                             seed=seed, **support.REFERENCE_OPTIONS[reference_name], **keywords)
    reference = support.ReadRun(support.ReferencePath(reference_name))
    for key in ("time_edges", "nu_edges"):
        assert np.allclose(run[key], reference[key], rtol=1e-12)
    return request.param, run, reference

def test_light_curve(runs):
    name, run, reference = runs
    path = compare.LightCurvePlot(support.OutputPath(f"snia_{name}_light_curve.pdf"),
                                  run["time"] / support.DAY, reference["L_bol"],
                                  run["L_bol"], PLOT_LABELS)
    # The signal limit comes from the full curve of the reference
    time_days = run["time"] / support.DAY
    in_range = ((time_days >= FIRST_DAY.get(name, 0.0))
                & (time_days <= LAST_DAY.get(name, np.inf))
                & (reference["L_bol"] > SIGNAL_FRACTION * reference["L_bol"].max()))
    rms, offset = compare.RelativeDifference(run["L_bol"][in_range],
                                             reference["L_bol"][in_range], 0.0)
    print(f"{name} light curve: rms {rms:.4f}, offset {offset:+.4f}, plot: {path}")
    assert rms < LIGHT_CURVE_RMS_MAX
    assert abs(offset) < LIGHT_CURVE_OFFSET_MAX

def test_spectra(runs):
    name, run, reference = runs
    spectra, differences = [], []
    for day in SPECTRUM_RMS_MAX:
        row = compare.NearestIndex(reference["time"], day * support.DAY)
        (wavelength_A, L_reference), (_, L_run) = [
            compare.SpectrumPerWavelength(data["Lnu"][row], data["nu_edges"])
            for data in (reference, run)]
        spectra.append((reference["time"][row] / support.DAY, wavelength_A, L_reference, L_run))
        differences.append(compare.RelativeDifference(L_run, L_reference, SIGNAL_FRACTION))
    path = compare.SpectraPlot(support.OutputPath(f"snia_{name}_spectra.pdf"), spectra,
                               PLOT_LABELS)
    print(f"plot: {path}")
    for day, (rms, offset) in zip(SPECTRUM_RMS_MAX, differences):
        print(f"{name} spectrum at {day:.0f} d: rms {rms:.4f}, offset {offset:+.4f}")
    # The plot and the numbers have each time.  The limits apply from the
    # first day of the comparison of the run
    for (day, rms_max), (rms, offset) in zip(SPECTRUM_RMS_MAX.items(), differences):
        if day >= FIRST_DAY.get(name, 0.0):
            assert rms < rms_max
            assert abs(offset) < SPECTRUM_OFFSET_MAX
