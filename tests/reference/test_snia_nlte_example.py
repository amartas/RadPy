import time
import numpy as np
import pytest
import torch as tch
import radpy as rp
from tests.support import needs_library, needs_atomic_data, AtomicDataPath
from tests.reference.support import DAY, MODEL_PATH, LoadExample, OutputPath, RunExample
from tests.reference import compare

# The NLTE example (examples/SN_Ia_NLTE) on the SN Ia toy01 model, against
# two runs of the LTE example with the same line options and different seeds.
# The two LTE runs give the Monte Carlo noise.  The test checks the results
# that docs/examples.md gives for the example:
# - The energy of the radioactive decay is the same in the two examples, so
#   the radiated energy and the light curve agree.
# - Early, the ejecta are dense and the populations are near to LTE.
# - Later, the radiation keeps the outer ejecta ionized, where the LTE
#   populations at the gas temperature are neutral.

pytestmark = [needs_library, needs_atomic_data, pytest.mark.reference, pytest.mark.slow]
LINE_OPTIONS = dict(line_epsilon="collisional", line_resonance=True, line_downbranching=True,
                    T_change_damp=0.5)
# The comparison of the light curves uses this range of the observer time.
# Before it, few packets carry the luminosity.  After it, the time bins get
# packets from a part of the ejecta only, because of the light travel time
LIGHT_CURVE_DAYS = (6.0, 80.0)
# The outer ejecta are the cells from this index
FIRST_OUTER_CELL = 40
# The state at one time is the mean of this number of consecutive time steps
N_STATE_STEPS = 8
SPECTRUM_DAYS = (10.0, 20.0, 30.0, 50.0)
# The LTE curve of the plots is the mean of the two LTE runs
PLOT_LABELS = ("LTE", "NLTE")

def _WithState(run):
    """Add the state of the gas in each time step to a run."""
    snapshot = rp.output.ReadSnapshot(run["snapshot_path"])
    run.update(t_state=snapshot["t"], r_borders=snapshot["geometry/r_borders"],
               T_gas=snapshot["gas/T_gas"], n_e=snapshot["gas/n_e"],
               number_density=snapshot["gas/number_density"],
               ion_fraction=snapshot["gas/ion_fraction"])
    return run

@pytest.fixture(scope="module")
def runs(pytestconfig):
    use_existing = pytestconfig.getoption("--skip-run")
    start = time.time()
    nlte = _WithState(RunExample("snia_nlte", use_existing, example="SN_Ia_NLTE", seed=1))
    print(f"NLTE example: {time.time() - start:.0f} s (with --skip-run: the time to read "
          f"the files)")
    lte = [_WithState(RunExample(f"snia_lines_damped_seed{seed}", use_existing, seed=seed,
                                 **LINE_OPTIONS)) for seed in (1, 2)]
    return nlte, lte

def _StateAt(run, day):
    row = compare.NearestIndex(run["t_state"] / DAY, day)
    T_gas = compare.StepMean(run["T_gas"], row, N_STATE_STEPS)
    electrons_per_atom = compare.StepMean(run["n_e"] / run["number_density"], row,
                                          N_STATE_STEPS)
    volume = 4.0 / 3.0 * np.pi * np.diff(run["r_borders"][row] ** 3)
    return T_gas, electrons_per_atom, run["number_density"][row] * volume

def _MeanCharge(electrons_per_atom, n_atoms, cells=slice(None)):
    """Number of free electrons for each atom in a set of cells."""
    return float((electrons_per_atom * n_atoms)[cells].sum() / n_atoms[cells].sum())

def test_the_state_is_valid(runs):
    nlte, _ = runs
    assert np.isfinite(nlte["T_gas"]).all() and float(nlte["T_gas"].min()) > 0.0
    assert np.isfinite(nlte["n_e"]).all() and float(nlte["n_e"].min()) > 0.0
    # The ion fractions of an element sum to 1.  The NLTE operator gives an
    # element that a cell does not have the ion fractions zero
    stage_sum = nlte["ion_fraction"].sum(axis=-1)
    assert np.all((np.abs(stage_sum - 1.0) < 1e-6) | (stage_sum == 0.0))
    assert np.all((stage_sum > 0.0).any(axis=-1))

def test_radiated_energy_and_light_curve(runs):
    nlte, (lte_1, lte_2) = runs
    dt = np.diff(nlte["time_edges"])
    mean = 0.5 * (lte_1["L_bol"] + lte_2["L_bol"])
    energy_ratio = float((nlte["L_bol"] * dt).sum() / (mean * dt).sum())
    days = nlte["time"] / DAY
    in_range = (days >= LIGHT_CURVE_DAYS[0]) & (days <= LIGHT_CURVE_DAYS[1])
    ratio = nlte["L_bol"][in_range] / mean[in_range]
    noise = (lte_1["L_bol"][in_range] - lte_2["L_bol"][in_range]) / mean[in_range]
    print(f"radiated energy NLTE / LTE: {energy_ratio:.4f}.  Light curve from "
          f"{LIGHT_CURVE_DAYS[0]:.0f} to {LIGHT_CURVE_DAYS[1]:.0f} days: NLTE / LTE = "
          f"{ratio.min():.3f} to {ratio.max():.3f}, mean {ratio.mean():.3f} (the two LTE "
          f"runs differ by {np.abs(noise).max():.3f} or less)")
    assert abs(energy_ratio - 1.0) < 0.03
    assert abs(float(ratio.mean()) - 1.0) < 0.05
    assert float(np.abs(ratio - 1.0).max()) < 0.15
    compare.LightCurvePlot(OutputPath("snia_nlte_light_curve.pdf"), days, mean, nlte["L_bol"],
                           PLOT_LABELS)

def test_early_state_is_near_lte(runs):
    nlte, lte = runs
    _, electrons_nlte, n_atoms = _StateAt(nlte, 10.0)
    charge_lte = [_MeanCharge(*_StateAt(run, 10.0)[1:]) for run in lte]
    charge_nlte = _MeanCharge(electrons_nlte, n_atoms)
    print(f"free electrons for each atom at 10 days: NLTE {charge_nlte:.3f}, LTE "
          f"{charge_lte[0]:.3f} and {charge_lte[1]:.3f}")
    assert abs(charge_nlte / np.mean(charge_lte) - 1.0) < 0.05

@pytest.mark.parametrize("day", [40.0, 50.0])
def test_radiation_keeps_the_outer_ejecta_ionized(runs, day):
    nlte, lte = runs
    outer = slice(FIRST_OUTER_CELL, None)
    T_nlte, electrons_nlte, n_atoms = _StateAt(nlte, day)
    charge_nlte = _MeanCharge(electrons_nlte, n_atoms, outer)
    charge_lte, T_lte = [], []
    for run in lte:
        T_gas, electrons_per_atom, n_atoms_lte = _StateAt(run, day)
        charge_lte.append(_MeanCharge(electrons_per_atom, n_atoms_lte, outer))
        T_lte.append(T_gas)
    T_ratio = np.median((T_nlte / (0.5 * (T_lte[0] + T_lte[1])))[outer])
    print(f"{day:.0f} days, cells from {FIRST_OUTER_CELL}: free electrons for each atom "
          f"NLTE {charge_nlte:.3f}, LTE {charge_lte[0]:.3f} and {charge_lte[1]:.3f}.  "
          f"Median of T_gas NLTE / LTE: {T_ratio:.3f}")
    assert charge_nlte > 3.0 * max(charge_lte)
    assert charge_nlte < 2.0

def test_plot_of_the_spectra(runs):
    nlte, (lte_1, lte_2) = runs
    spectra = []
    for day in SPECTRUM_DAYS:
        row = compare.NearestIndex(nlte["time"] / DAY, day)
        Lnu_lte = 0.5 * (lte_1["Lnu"][row] + lte_2["Lnu"][row])
        (wavelength_A, L_lte), (_, L_nlte) = [
            compare.SpectrumPerWavelength(Lnu, nlte["nu_edges"])
            for Lnu in (Lnu_lte, nlte["Lnu"][row])]
        spectra.append((nlte["time"][row] / DAY, wavelength_A, L_lte, L_nlte))
        assert float(L_nlte.sum()) > 0.0
    compare.SpectraPlot(OutputPath("snia_nlte_spectra.pdf"), spectra, PLOT_LABELS)

# The example with the HMC operator.  This short run checks that the NLTE
# operator gets valid fields from the hybrid transport
HMC_END_DAY = 2.5

def test_example_runs_with_hmc():
    result = LoadExample("SN_Ia_NLTE").Run(MODEL_PATH, AtomicDataPath(),
                                           OutputPath("snia_nlte_hmc"),
                                           t_end=HMC_END_DAY * DAY, hmc=True, seed=5,
                                           verbose=False)
    sim, mesh = result["sim"], result["mesh"]
    assert abs(mesh.t / DAY - HMC_END_DAY) < 1e-9
    region = mesh.transport.diffusion_region
    print(f"pairs in the diffusion region: {float(region.double().mean()):.3f} of all pairs, "
          f"packets in the DDMC passes: {sim.stats['n_ddmc_packets']}, rounds: "
          f"{sim.stats['n_hmc_rounds']}")
    assert bool(region.any()) and not bool(region.all())
    assert sim.stats["n_ddmc_packets"] > 0 and sim.stats["n_ddmc_census"] > 0
    assert sim.packets.PendingCount() == 0
    radiation, gas = mesh.radiation, mesh.gas
    for values in (radiation.J_nu, radiation.J_blue, gas.T_gas, gas.n_e, gas.ion_fraction):
        assert bool(tch.isfinite(values).all()) and bool((values >= 0.0).all())
    # A line whose frequency bin is in the region of a cell has J_nu of that
    # bin as its J_blue
    line_table = mesh.axes["lines"].coordinate
    line_bin = tch.repeat_interleave(tch.arange(mesh.spectrum.n_bins, device=mesh.device),
                                     line_table.bin_line_start.diff())
    in_region = region[:, line_bin]
    assert tch.equal(radiation.J_blue[in_region], radiation.J_nu[:, line_bin][in_region])
    assert bool((radiation.J_blue[~in_region] > 0.0).any())
