import os
import matplotlib.pyplot as plt
import numpy as np
import radpy as rp
from radpy import constants as cst

# Relevant dirs
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(EXAMPLE_DIR, "output")
stella_path = os.path.join(
    EXAMPLE_DIR, "stella", "Phot_M12_E3_Ni0.01_Z0.007_He0.272274_Eta0.2_AlH3_AlC1.5AlSC10COf0.02_"
                           "COff0.005_COMTH2_WT0_WR0_WV0.csv")
plot_path = os.path.join(output_dir, "light_curve.png")

# Our run starts at 20 days after shock breakout
start_days = 20.0

# Luminosity of a source with an absolute bolometric magnitude of 0 [erg/s]
L_zero_magnitude = 3.0128e35

# Time ranges that we use to measure the plateau and the radioactive tail
plateau_start, plateau_stop = 30.0, 90.0
tail_start, tail_stop = 150.0, 166.0

### Get the light curves

# Add up our spectrum over frequency to get the bolometric luminosity [erg/s]
spectrum = rp.output.ReadSpectrum(os.path.join(output_dir, "spectrum.h5"))
luminosity = (spectrum["Lnu"] * np.diff(spectrum["nu_edges"])).sum(axis=1)
time_days = start_days + (spectrum["time"] - spectrum["time_edges"][0]) / cst.day2s

# Light from the near side of the ejecta reaches the observer before light from the
# far side.  When the run stops, some light is still on its way out, so the last
# time bins are missing a part of it.  We only keep the bins that end before the
# first of this missing light arrives.  The last snapshot is at the end of the run:
snapshot = rp.output.ReadSnapshot(os.path.join(output_dir, "snapshot.h5"))
t_end = snapshot["t"][-1]
r_outer_end = snapshot["geometry/r_borders"][-1, -1]
complete = spectrum["time_edges"][1:] <= t_end - r_outer_end / cst.c_light
time_days = time_days[complete]
luminosity = luminosity[complete]

# Stella's table has the days since the breakout in column 1 and bolometric
# mag in column 7.  Some of its rows are in there twice, so we drop the copies
stella_time_days, stella_magnitude = np.loadtxt(stella_path, delimiter=",", skiprows=1,
                                                usecols=(1, 7), unpack=True)
stella_time_days, rows = np.unique(stella_time_days, return_index=True)
stella_luminosity = L_zero_magnitude * 10.0 ** (-0.4 * stella_magnitude[rows])

### Plot them

fs = 1.3
figure, axis = plt.subplots(figsize=(5*fs, 2*fs), layout="constrained")
axis.semilogy(stella_time_days, stella_luminosity, color="darkorange", label="Stella")
axis.semilogy(time_days, luminosity, color="royalblue", label="RadPy")
axis.set_xlim(20, time_days[-1])
axis.set_ylim(3e40, 1e42)
axis.set_xlabel("Phase [d]", fontsize=16)
axis.set_ylabel(r"$L_\mathrm{bol}$ [erg$\,$s$^{-1}$]", fontsize=16)
axis.add_artist(axis.legend(loc="upper right", fontsize=14))
axis.legend(handles=[], loc="lower left", title="Spherical SN IIP lightcurve, LTE",
            title_fontsize=15, labelspacing=0)
axis.tick_params(which="both", labelsize=14)
figure.savefig(plot_path)
print(f"plot: {plot_path}")

### Compare the plateau and the tail

# This part needs the full run to 170 days, since it measures the tail
in_plateau = (time_days >= plateau_start) & (time_days <= plateau_stop)
in_tail = (time_days >= tail_start) & (time_days <= tail_stop)
tail_middle = 0.5 * (tail_start + tail_stop)

# We put Stella's light curve in our time bins, so both get the same treatment
stella_luminosity_in_bins = np.interp(time_days, stella_time_days, stella_luminosity)

numbers = []
for L_bol in (luminosity, stella_luminosity_in_bins):
    # Luminosity of the plateau (geometric mean)
    L_plateau = np.exp(np.log(L_bol[in_plateau]).mean())

    # The plateau ends when the luminosity drops below half of L_plateau
    last = np.nonzero(L_bol >= 0.5 * L_plateau)[0][-1]
    plateau_end = np.interp(-np.log(0.5 * L_plateau), -np.log(L_bol[last:last + 2]),
                            time_days[last:last + 2])

    # Fit an exponential to the tail
    slope, log_L_tail = np.polyfit(time_days[in_tail] - tail_middle, np.log(L_bol[in_tail]), 1)
    L_tail = np.exp(log_L_tail)
    tail_decay_time = -1.0 / slope

    numbers.append((L_plateau, plateau_end, L_tail, tail_decay_time))

labels = ("luminosity of the plateau [erg/s]", "end of the plateau [d since breakout]",
          f"luminosity at {tail_middle:.0f} d [erg/s]", "decay time of the tail [d]")
print(f"{'':42s}{'RadPy':>12s}{'Stella':>12s}{'ratio':>8s}")
for label, radpy_number, stella_number in zip(labels, *numbers):
    print(f"{label:42s}{radpy_number:#12.4g}{stella_number:#12.4g}"
          f"{radpy_number / stella_number:8.3f}")
