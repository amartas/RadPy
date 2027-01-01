import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import radpy as rp
from radpy import constants as cst

### Preamble

EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(EXAMPLE_DIR, "boos_2021_model.h5")
output_dir = os.path.join(EXAMPLE_DIR, "output") # This has the files from run.py
os.makedirs(output_dir, exist_ok=True)

times_to_plot = [12.0, 20.0, 35.0] # [d]
# One color for each viewing angle: orange for the +z side and blue for the -z side
angle_colors = ["#a3260f", "#ee8a5c", "#5598e0", "#0d366b"]

### The model

with h5py.File(model_path, "r") as file:
    t_start = float(file["time"][()])
    r_borders = file["r_borders"][:]
    phi_borders = file["phi_borders"][:]
    Z = file["Z"][:]
    A = file["A"][:]
    density_2d = file["density"][:]
    mass_fraction_2d = file["mass_fraction"][:]

# The corners of the cells in velocity [1000 km/s] with the shape (n_r + 1, n_phi + 1)
velocity_borders = r_borders / t_start / 1.0e8
v_x = velocity_borders[:, None] * np.sin(phi_borders)
v_z = velocity_borders[:, None] * np.cos(phi_borders)
i_Ni56 = np.flatnonzero((Z == 28) & (A == 56))[0]

figure, axis = plt.subplots(figsize=(7.0, 5.0), layout="compressed")
# The model is the same on both sides of the z axis, so each side can show a
# different quantity
density_map = axis.pcolormesh(-v_x, v_z, density_2d, cmap="Blues",
                              norm=LogNorm(1.0e-15, 2.0e-10), rasterized=True)
Ni56_map = axis.pcolormesh(v_x, v_z, mass_fraction_2d[:, :, i_Ni56], cmap="Reds",
                           vmin=0.0, vmax=1.0, rasterized=True)
figure.colorbar(density_map, ax=axis, location="left", label=r"$\rho$ [g cm$^{-3}$]")
figure.colorbar(Ni56_map, ax=axis, location="right", label=r"$^{56}$Ni mass fraction")
axis.axvline(0.0, color="black", lw=1.0)
axis.set_aspect("equal")
axis.set_xlim(-25.0, 25.0)
axis.set_ylim(-25.0, 25.0)
axis.set_xlabel(r"$v_x$ [$10^3$ km s$^{-1}$]")
axis.set_ylabel(r"$v_z$ [$10^3$ km s$^{-1}$]")
figure.savefig(os.path.join(output_dir, "model.pdf"), dpi=300)

### The spectrum file

spectrum_path = os.path.join(output_dir, "spectrum.h5")
data = rp.output.ReadSpectrum(spectrum_path)
with h5py.File(spectrum_path, "r") as file:
    phi_edges = np.degrees(file["spectrum/phi_edges"][:]) # [degrees]

time = data["time"] / cst.day2s # [d]
# The axes of the cube are (time, polar angle, azimuth, frequency).  We have one
# azimuth bin since the model looks the same from each azimuth
Lnu = data["Lnu_angular"][:, :, 0, :]
angle_labels = [rf"${low:.0f}^\circ$-${high:.0f}^\circ$"
                for low, high in zip(phi_edges[:-1], phi_edges[1:])]

### Light curves

luminosity = (Lnu * np.diff(data["nu_edges"])).sum(axis=-1)              # (n_t, n_phi) [erg/s]
mean_luminosity = (data["Lnu"] * np.diff(data["nu_edges"])).sum(axis=-1) # (n_t,) [erg/s]

figure, axis = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
for i_phi, color in enumerate(angle_colors):
    axis.plot(time, luminosity[:, i_phi], color=color, lw=2.0, label=angle_labels[i_phi])
    peak = np.argmax(luminosity[:, i_phi])
    print(f"{phi_edges[i_phi]:5.0f} to {phi_edges[i_phi + 1]:3.0f} degrees: peak "
          f"{luminosity[peak, i_phi]:.2e} erg/s at {time[peak]:.1f} days")
axis.plot(time, mean_luminosity, color="black", ls="--", lw=1.5, label="Mean")
axis.set_xlim(0.0, 60.0)
axis.set_ylim(bottom=0.0)
axis.set_xlabel("Time since explosion [days]")
axis.set_ylabel(r"$L$ [erg s$^{-1}$]")
axis.legend(title="Viewing angle")
figure.savefig(os.path.join(output_dir, "light_curves.pdf"))

### Spectra

wavelength = cst.c_light / data["nu"] * 1.0e8           # [Angstrom]
L_lambda = Lnu * data["nu"] ** 2 / cst.c_light * 1.0e-8 # [erg/s/Angstrom]

figure, axes = plt.subplots(len(times_to_plot), 1, figsize=(6.0, 7.0), sharex=True,
                            layout="constrained")
for axis, time_to_plot in zip(axes, times_to_plot):
    row = np.argmin(np.abs(time - time_to_plot))
    for i_phi, color in enumerate(angle_colors):
        axis.plot(wavelength, L_lambda[row, i_phi], color=color, lw=0.8,
                  label=angle_labels[i_phi])
    axis.text(0.97, 0.9, f"{time[row]:.1f} days", transform=axis.transAxes, ha="right", va="top")
    axis.set_ylabel(r"$L_\lambda$ [erg s$^{-1}$ $\mathrm{\AA}^{-1}$]")
    axis.set_ylim(bottom=0.0)
axes[0].legend(title="Viewing angle", loc="center right")
axes[-1].set_xlim(2000.0, 10000.0)
axes[-1].set_xlabel(r"Wavelength [$\mathrm{\AA}$]")
figure.savefig(os.path.join(output_dir, "spectra.pdf"))
