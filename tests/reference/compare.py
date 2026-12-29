import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from radpy import constants as cst

# Tools for the comparison of the runs of the SN Ia examples

# Outside of this range, the spectra of the model have almost no energy
PLOT_WAVELENGTH_LIMITS_A = (1800.0, 25000.0)
PLOT_WAVELENGTH_TICKS_A = (2000, 3000, 5000, 10000, 20000)

def NearestIndex(values, target):
    return int(np.argmin(np.abs(np.asarray(values) - target)))

def SpectrumPerWavelength(Lnu, nu_edges):
    wavelength_edges_A = 1e8 * cst.c_light / nu_edges
    d_wavelength_A = wavelength_edges_A[:-1] - wavelength_edges_A[1:]
    return (np.sqrt(wavelength_edges_A[:-1] * wavelength_edges_A[1:]),
            Lnu * np.diff(nu_edges) / d_wavelength_A)

def StepMean(values, row, n_steps):
    first = max(0, min(row - n_steps // 2, values.shape[0] - n_steps))
    return values[first:first + n_steps].mean(axis=0)

def RelativeDifference(run, reference, signal_fraction):
    signal = reference > signal_fraction * reference.max()
    difference = run[signal] / reference[signal] - 1.0
    return float(np.sqrt(np.mean(difference ** 2))), float(np.mean(difference))

def LightCurvePlot(path, time_days, L_reference, L_run, labels):
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    # The reference is wide, because the two curves are at the same position
    axis.semilogy(time_days, L_reference, color="black", lw=3.5, label=labels[0])
    axis.semilogy(time_days, L_run, color="crimson", lw=1.2, label=labels[1])
    axis.set_ylim(L_reference.max() * 1e-2, L_reference.max() * 2.0)
    axis.set_xlabel("Time [d]", fontsize=16)
    axis.set_ylabel(r"$L$ [erg s$^{-1}$]", fontsize=16)
    axis.legend(fontsize=14)
    axis.tick_params(which="both", labelsize=14)
    figure.savefig(path)
    plt.close(figure)
    return path

def SpectraPlot(path, spectra, labels):
    figure, axes = plt.subplots(len(spectra), 1, figsize=(6.0, 1.0 + 2.1 * len(spectra)),
                                sharex=True, layout="constrained")
    for axis, (time_days, wavelength_A, L_reference, L_run) in zip(axes, spectra):
        # The reference is on top, because it has less noise than the run
        run_line, = axis.loglog(wavelength_A, L_run, color="crimson", lw=0.7)
        reference_line, = axis.loglog(wavelength_A, L_reference, color="black", lw=0.7)
        axis.set_ylim(L_reference.max() * 1e-3, L_reference.max() * 3.0)
        axis.text(0.98, 0.93, f"{time_days:.1f} d", transform=axis.transAxes, fontsize=14,
                  ha="right", va="top")
        axis.tick_params(which="both", labelsize=14)
    axes[-1].set_xlim(*PLOT_WAVELENGTH_LIMITS_A)
    axes[-1].set_xticks(PLOT_WAVELENGTH_TICKS_A, [str(tick) for tick in PLOT_WAVELENGTH_TICKS_A])
    axes[-1].xaxis.set_minor_formatter(NullFormatter())
    axes[-1].set_xlabel(r"Wavelength [$\mathrm{\AA}$]", fontsize=16)
    figure.supylabel(r"$L_\lambda$ [erg s$^{-1}$ $\mathrm{\AA}^{-1}$]", fontsize=16)
    legend = figure.legend([reference_line, run_line], labels, loc="outside upper center",
                           ncols=2, fontsize=14, columnspacing=1.5)
    for line in legend.get_lines():
        line.set_linewidth(2.0)
    figure.savefig(path)
    plt.close(figure)
    return path
