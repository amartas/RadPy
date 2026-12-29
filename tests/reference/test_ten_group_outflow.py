import math
import os
import time
import h5py
import numpy as np
import pytest
import torch as tch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import radpy as rp
from radpy import constants as cst
from tests.support import needs_library
from tests.reference import support

# The outflow test with ten frequency groups of Wollaeger and van Rossum
# (2014) for the HMC operator.  A homologous sphere has a source of radiation
# in its inner cells.  The absorption opacity is large in each second
# frequency bin and small in the other bins, so a cell has pairs in the
# diffusion region and pairs that IMC moves.
#
# The reference is a run with the IMC operator and the same number of
# packets (make_reference.py writes it).  The test runs the HMC operator and
# compares the radiation energy density, the gas temperature, and the
# luminosity in each frequency bin at two times.

pytestmark = [needs_library, pytest.mark.reference, pytest.mark.slow]

DAY = support.DAY
V_OUTER = 1.0e9
T_START = 2.0 * DAY
DT = 4050.0
N_CELLS = 100
N_BINS = 10
WAVELENGTH_MAX = 1.2398e-3
WAVELENGTH_MIN = 1.2398e-9
# Absorption opacity of the bins 1, 3, 5, 7, and 9, and of the other bins
# [cm^2 g^-1].  Bin 0 has the lowest frequency
KAPPA_ABS_OPAQUE = 0.13
KAPPA_ABS_TRANSPARENT = 0.13e-4
MASS = 1.0e33
T_GAS_START = 1.16e7
# The source emits SOURCE_COEFFICIENT / t^3 [erg cm^-3 s^-1] in the cells
# whose center has a speed below V_SOURCE_MAX
SOURCE_COEFFICIENT = 4.0e24
V_SOURCE_MAX = 0.8e9
N_SOURCE_PACKETS = 500000
TAU_DDMC, TAU_LUMP, TAU_SPATIAL = 20.0, 15.0, 25.0
T_MIN, T_MAX = 1.0e3, 1.0e8
IMC_MAX_SUBSTEPS = 10000000

EPOCH_DAYS = (3.5, 5.0)
# The profiles are the mean of the steps whose middle is in this time range
# around an epoch [d]
PROFILE_HALF_WINDOW_DAYS = 0.2
# The luminosity is from the packets with an observer time in this time
# range around an epoch [d]
LUMINOSITY_HALF_WINDOW_DAYS = 0.25
# The observer time of a packet is before the time at which the packet
# leaves the mesh, by r_outer / c at most.  The run thus continues after the
# end of the last luminosity window
T_END = (EPOCH_DAYS[-1] + LUMINOSITY_HALF_WINDOW_DAYS) * DAY / (1.0 - V_OUTER / cst.c_light)
N_STEPS = math.ceil((T_END - T_START) / DT)

# Limit of the mean of |HMC / IMC - 1| for each quantity and epoch.  The mean
# uses the values above SIGNAL_FRACTION of the largest value of the IMC run
DIFFERENCE_MAX = 0.05
SIGNAL_FRACTION = 0.05
REFERENCE_PATH = os.path.join(support.DATA_DIR, "ten_group_imc.h5")
QUANTITIES = ("energy_density", "T_gas", "luminosity")

class GroupOpacity(rp.opacity.OpacityComponent):
    """
    Absorption opacity with one value for each frequency bin.

    Parameters
    ----------
    kappa_abs : array
        (n_bins,) absorption opacity [cm^2 g^-1].
    """
    reads = (rp.fields.DENSITY,)

    def __init__(self, kappa_abs):
        self.kappa_abs = np.asarray(kappa_abs, dtype=np.float64)

    def Compute(self, block):
        kappa_abs = tch.as_tensor(self.kappa_abs, device=block.device, dtype=block.dtype)
        return block.gas.density[:, None] * kappa_abs[None, :], None, None

class OutflowSource(rp.Operator):
    """
    Source of radiation in the inner cells of a homologous sphere.  The
    power density is coefficient / t^3, and the spectrum is flat in
    frequency from nu_min to nu_max.

    Parameters
    ----------
    nu_min, nu_max : float
        Frequency range of the source [Hz].
    coefficient : float
        [erg cm^-3 s^2].
    v_max : float
        The source is in the cells whose center has a speed below this
        value [cm s^-1].
    """

    def __init__(self, nu_min, nu_max, coefficient, v_max):
        # A frequency in a bin of a source grid has a uniform distribution,
        # so one bin gives the flat spectrum
        self.source = rp.emission.SourceSpec(
            "outflow", spectrum=rp.SpectrumGrid(nu_min, nu_max, 1, spacing="linear"),
            emission_time="uniform")
        self.coefficient = float(coefficient)
        self.v_max = float(v_max)

    def Prepare(self, mesh):
        mesh.DefineSource(self.source)
        super().Prepare(mesh)

    def __call__(self, mesh, dt):
        """Write the energy of the source for the time step dt from mesh.t."""
        self.Prepare(mesh)
        geometry = mesh.geometry
        v_center = 0.5 * (geometry.r_inner + geometry.r_outer) / mesh.t
        E_cell = (self.coefficient / mesh.t ** 3) * geometry.volume * float(dt)
        mesh.source.outflow_energy = tch.where(v_center < self.v_max, E_cell,
                                               tch.zeros_like(E_cell))
        mesh.source.outflow_spectrum = 1.0

def Run(method, n_steps=N_STEPS, n_source_packets=N_SOURCE_PACKETS, seed=None, devices=None,
        batch_size=0, verbose=False):
    """
    Run the problem.

    Parameters
    ----------
    method : str
        "imc" or "hmc".
    n_steps : int
        Number of time steps of the length DT.
    n_source_packets : int
        Number of source packets for each step.
    seed : int, optional
        Seed of the random numbers.
    devices, batch_size
        Arguments of the IMC operator.

    Returns
    -------
    dict
        The results, with these keys:

        - velocity_center: (n_cells,) speed of the cell centers [cm s^-1]
        - nu_edges: (n_bins + 1,) edges of the frequency bins [Hz]
        - t_middle: (n_steps,) middle time of each step [s]
        - energy_density: (n_steps, n_cells) radiation energy density
          [erg cm^-3]
        - T_gas: (n_steps, n_cells) gas temperature after each step [K]
        - t_edges: edges of the time bins of the observer [s]
        - luminosity: (n_t, n_bins) luminosity in each frequency bin
          [erg s^-1]
        - wall_time [s]
        - stats: the counters of the Sim container
    """
    if seed is not None:
        tch.manual_seed(seed)
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, V_OUTER * T_START, N_CELLS + 1),
                               flow="homologous", t=T_START)
    spectrum = rp.SpectrumGrid(nu_min=cst.c_light / WAVELENGTH_MAX,
                               nu_max=cst.c_light / WAVELENGTH_MIN, n_bins=N_BINS)
    mesh.AttachSpectrum(spectrum)
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
    # Each cell has the same mass
    mesh.gas.density = (MASS / N_CELLS) / mesh.geometry.volume
    mesh.gas.T_gas = T_GAS_START
    velocity_center = (0.5 * (mesh.geometry.r_inner + mesh.geometry.r_outer)
                       / mesh.t).cpu().numpy()

    kappa_abs = np.where(np.arange(N_BINS) % 2 == 1, KAPPA_ABS_OPAQUE, KAPPA_ABS_TRANSPARENT)
    opacity = rp.opacity.TotalOpacity([GroupOpacity(kappa_abs)])
    source = OutflowSource(spectrum.nu_min, spectrum.nu_max, SOURCE_COEFFICIENT, V_SOURCE_MAX)
    find_T = rp.state.RadiativeEquilibrium(T_min=T_MIN, T_max=T_MAX)
    transport = rp.transport.IMC(n_packets={"outflow": int(n_source_packets)},
                                 max_substeps=IMC_MAX_SUBSTEPS, devices=devices,
                                 batch_size=batch_size)
    if method == "hmc":
        transport = rp.transport.HMC(transport, rp.transport.DDMC(tau_lump=TAU_LUMP),
                                     tau_ddmc=TAU_DDMC, tau_spatial=TAU_SPATIAL)
    elif method != "imc":
        raise ValueError(f"The method must be 'imc' or 'hmc', but it is {method!r}.")

    sim = rp.Sim(mesh)
    # Each luminosity window is two time bins of the observer
    dt_bin = LUMINOSITY_HALF_WINDOW_DAYS * DAY
    sim.Attach("observer", rp.transport.Observer(
        spectrum, time_binning="linear", t_min=T_START, dt_bin=dt_bin,
        t_max=T_START + math.ceil(n_steps * DT / dt_bin) * dt_bin))
    opacity(mesh)
    t_middle, energy_density, T_gas = [], [], []
    start = time.time()
    for step in range(n_steps):
        source(mesh, DT)
        transport(sim, DT)
        t_middle.append(mesh.t + 0.5 * DT)
        energy_density.append(((4.0 * math.pi / cst.c_light) * (
            mesh.radiation.J_nu * spectrum.dnu[None, :]).sum(dim=1)).cpu().numpy())
        mesh.Advance(DT)
        find_T(mesh)
        opacity(mesh)
        T_gas.append(mesh.gas.T_gas.cpu().numpy())
        if verbose and (step % 10 == 9 or step == n_steps - 1):
            print(f"{method} step {step + 1:3d} of {n_steps}  t = {mesh.t / DAY:5.2f} d  "
                  f"packets = {sim.packets.n:9d}  {time.time() - start:6.0f} s", flush=True)
    observer = sim.observer
    return dict(velocity_center=velocity_center,
                nu_edges=spectrum.nu_edges.cpu().numpy(), t_middle=np.array(t_middle),
                energy_density=np.stack(energy_density), T_gas=np.stack(T_gas),
                t_edges=observer.t_edges,
                luminosity=observer.Energy().sum(axis=(1, 2)) / observer.dt_bins[:, None],
                wall_time=time.time() - start, stats=dict(sim.stats))

DATASETS = ("velocity_center", "nu_edges", "t_middle", "energy_density", "T_gas", "t_edges",
            "luminosity")

def WriteRun(run, path, attributes):
    """Write the results of Run to an HDF5 file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as file:
        for name in DATASETS:
            file.create_dataset(name, data=run[name], compression="gzip", compression_opts=9,
                                shuffle=True)
        file.attrs.update(attributes)

def ReadRun(path):
    with h5py.File(path, "r") as file:
        return {name: file[name][:] for name in DATASETS} | dict(file.attrs)

def AtEpoch(run, quantity, day):
    if quantity == "luminosity":
        t_centers = 0.5 * (run["t_edges"][:-1] + run["t_edges"][1:])
        rows = np.abs(t_centers / DAY - day) < LUMINOSITY_HALF_WINDOW_DAYS
        assert int(rows.sum()) == 2
    else:
        rows = np.abs(run["t_middle"] / DAY - day) <= PROFILE_HALF_WINDOW_DAYS
        assert int(rows.sum()) > 0
    return run[quantity][rows].mean(axis=0)

def MeanDifference(values, reference):
    """Mean and largest value of |values / reference - 1| where the reference has signal."""
    signal = reference > SIGNAL_FRACTION * reference.max()
    difference = np.abs(values[signal] / reference[signal] - 1.0)
    return float(difference.mean()), float(difference.max())

PLOT_LABELS = ("IMC reference", "HMC")
Y_LABELS = dict(energy_density=r"$u_\mathrm{rad}$ [erg cm$^{-3}$]", T_gas=r"$T_\mathrm{gas}$ [K]",
                luminosity=r"$L_\lambda$ [erg s$^{-1}$ $\mathrm{\AA}^{-1}$]")

def EpochPlot(path, quantity, run, reference):
    """A plot of a quantity of the two runs, with one panel for each epoch."""
    figure, axes = plt.subplots(len(EPOCH_DAYS), 1, figsize=(6.0, 1.0 + 2.1 * len(EPOCH_DAYS)),
                                sharex=True, layout="constrained")
    for axis, day in zip(axes, EPOCH_DAYS):
        values, values_reference = [AtEpoch(data, quantity, day) for data in (run, reference)]
        if quantity == "luminosity":
            wavelength_edges_A = 1e8 * cst.c_light / reference["nu_edges"]
            d_wavelength_A = wavelength_edges_A[:-1] - wavelength_edges_A[1:]
            x = np.sqrt(wavelength_edges_A[:-1] * wavelength_edges_A[1:])
            values, values_reference = values / d_wavelength_A, values_reference / d_wavelength_A
            axis.set_xscale("log")
            marker = dict(marker="o", ms=4)
        else:
            x = reference["velocity_center"] / 1e8
            marker = dict()
        # The reference is wide, because the two curves are at the same
        # position
        reference_line, = axis.semilogy(x, values_reference, color="black", lw=3.0, **marker)
        run_line, = axis.semilogy(x, values, color="crimson", lw=1.2, **marker)
        axis.text(0.98, 0.93, f"{day:.1f} d", transform=axis.transAxes, fontsize=14,
                  ha="right", va="top")
        axis.tick_params(which="both", labelsize=14)
    axes[-1].set_xlabel(r"Wavelength [$\mathrm{\AA}$]" if quantity == "luminosity"
                        else r"Velocity [$10^8$ cm s$^{-1}$]", fontsize=16)
    figure.supylabel(Y_LABELS[quantity], fontsize=16)
    figure.legend([reference_line, run_line], PLOT_LABELS, loc="outside upper center", ncols=2,
                  fontsize=14, columnspacing=1.5)
    figure.savefig(path)
    plt.close(figure)
    return path

RUN_PATH = support.OutputPath("ten_group_hmc.h5")

@pytest.fixture(scope="module")
def runs(pytestconfig):
    """The HMC run and the IMC reference."""
    if pytestconfig.getoption("--skip-run") and os.path.exists(RUN_PATH):
        run = ReadRun(RUN_PATH)
    else:
        run = Run("hmc", seed=7)
        stats = run["stats"]
        print(f"HMC run: {run['wall_time']:.0f} s, {stats['n_hmc_rounds'] / N_STEPS:.1f} rounds "
              f"for each step, {stats['n_ddmc_packets']} packets in the DDMC passes")
        WriteRun(run, RUN_PATH, dict(wall_time=run["wall_time"]))
    reference = ReadRun(REFERENCE_PATH)
    for key in ("velocity_center", "nu_edges", "t_middle", "t_edges"):
        assert np.allclose(run[key], reference[key], rtol=1e-12)
    return run, reference

@pytest.mark.parametrize("quantity", QUANTITIES)
def test_hmc_agrees_with_imc(runs, quantity):
    run, reference = runs
    path = EpochPlot(support.OutputPath(f"ten_group_{quantity}.pdf"), quantity, run, reference)
    print(f"plot: {path}")
    differences = []
    for day in EPOCH_DAYS:
        differences.append(MeanDifference(AtEpoch(run, quantity, day),
                                          AtEpoch(reference, quantity, day)))
        print(f"{quantity} at {day:.1f} d: mean difference {differences[-1][0]:.4f}, "
              f"largest {differences[-1][1]:.4f}")
    for mean_difference, _ in differences:
        assert mean_difference < DIFFERENCE_MAX
