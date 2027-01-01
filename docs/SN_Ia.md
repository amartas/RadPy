---
layout: page
parent: Expanding flows
title: SN Ia
nav_order: 1
---

# SN Ia

Let's model a Type Ia supernova (SN Ia) from 2 to $$100\,days$$ after the explosion and look at its spectra.  The ejecta are in homologous expansion, so each layer has a constant velocity and r = vt.  The light comes from the radioactive decay of $$^{56}$$Ni -> $$^{56}$$Co -> $$^{56}$$Fe, which makes gamma rays that heat the gas.  If this is your first RadPy script, start with [Getting started](Getting_started.html), since we'll move faster through the basics here.

Our model is based upon the toy01 model of [Blondin et al. 2022](https://www.aanda.org/10.1051/0004-6361/202244134).  It has silicon, sulfur, and calcium out to ~$$40,000\,km/s$$, with the $$^{56}$$Ni in the center.  The full script is `examples/SN_Ia/run.py`, and it takes ~$$30\,s$$ on an RTX 5090.

## 1. Load the model

```python
import h5py
import numpy as np
import radpy as rp
from radpy import constants as cst

# These paths start at the repository's directory
model_path = "tests/reference/data/snia_toy01_model.h5"
atomic_data_path = "examples/atomic_data/atomic_cmfgen.h5"

t_end = 100.0 * cst.day2s # End of the run [s]
dt_fraction = 0.01        # Each time step is 1% of the current time
nu_min = 1.0e14           # Frequency range [Hz]
nu_max = 2.0e16
n_nu_bins = 4000
T_min = 100.0             # Temperature range [K]
T_max = 1.0e8
packets_per_day = 1.0e5   # New packets per day of model time

with h5py.File(model_path, "r") as file:
    t_start = float(file["time"][()])
    r_borders = np.concatenate(([file["r_0"][()]], file["r_out"][:]))
    Z = file["Z"][:]
    A = file["A"][:]
    number_density = file["ndens"][:]
    number_fraction = file["composition"][:]
    T_gas_start = file["temperature"][:]

isotope_mass = A * cst.amu2g
mean_atom_mass = (number_fraction * isotope_mass).sum(axis=1)
density = number_density * mean_atom_mass
mass_fraction = number_fraction * isotope_mass / mean_atom_mass[:, None]
```

RadPy doesn't have a model format of its own.  You can load your model however you like, as long as you end up with arrays that have one row for each cell.  The mesh wants mass densities and mass fractions, while our file has number densities and number fractions, so the last four lines convert them.

## 2. Build the mesh and attach everything

```python
spectrum = rp.SpectrumGrid(nu_min=nu_min, nu_max=nu_max, n_bins=n_nu_bins, spacing="log")
composition = rp.Composition(Z=Z, A=A)

mesh = rp.mesh.Spherical1D(r_borders, flow="homologous", t=t_start)
mesh.AttachSpectrum(spectrum)
mesh.AttachComposition(composition)

mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
mesh.gas.density = density
mesh.gas.mass_fraction = mass_fraction
mesh.gas.T_gas = T_gas_start
```

There are two changes from the static sphere:

- *The mesh moves.*  `flow="homologous"` tells the mesh to expand, so it needs the time of your model because v = r/t.
- *The gas has a composition.*  `rp.Composition` is a table of isotopes, and attaching it makes the `mass_fraction` field for you.  Each column of that field is one isotope, in the same order as `Z` and `A`.

Our 4,000 bins are each ~$$400\,km/s$$ wide.  Lines in SN Ia spectra are thousands of km/s wide, so this is enough for now.

## 3. Build the operators

```python
atomic_data = rp.atomic.LoadAtomicData(atomic_data_path, composition)
lte = rp.atomic.LTE(atomic_data)

opacity = rp.opacity.TotalOpacity([
    rp.opacity.BoundBound_Sobolev(atomic_data, line_epsilon=1.0),
    rp.opacity.BoundFree(atomic_data),
    rp.opacity.FreeFree(),
    rp.opacity.ElectronScattering()])
gamma_opacity = rp.opacity.GammaRay()

decay_energy = rp.emission.DecayEnergy()
decay_composition = rp.emission.DecayComposition()

find_T = rp.state.RadiativeEquilibrium(ions_and_levels=lte, opacity=opacity,
                                       T_min=T_min, T_max=T_max)

packets_per_second = packets_per_day / cst.day2s
imc = rp.transport.IMC(n_packets={
    "decay_gamma": rp.transport.PacketRate(0.97 * packets_per_second),
    "decay_lepton": rp.transport.PacketRate(0.03 * packets_per_second)},
    compact_every=16)
```

- `lte` finds the electron density, ion fractions, and level populations in local thermodynamic equilibrium (LTE).  The loader reads the elements in your composition and skips the rest.
- `opacity` adds lines, photoionization, free-free absorption, and electron scattering.  `line_epsilon=1.0` means that every interaction with a line is an absorption.  Gamma rays have their own opacity, so they get their own operator.
- `decay_energy` finds the energy from radioactive decay in each step, and `decay_composition` turns the $$^{56}$$Ni into $$^{56}$$Co and $$^{56}$$Fe.
- `find_T` needs both `lte` and `opacity`.  The gas expands in each step, so it updates these two before it looks for the new temperature, and then it calls `lte` again at that temperature.
- `imc` takes a `PacketRate` for each source instead of a fixed number.  Our time steps get longer as the run goes on, so a fixed number would give us fewer packets per day at late times.  `decay_energy` makes the two sources, `"decay_gamma"` for gamma rays and `"decay_lepton"` for the energy in positrons and electrons.  Gamma rays carry most of the energy, so they get most of the packets.

`compact_every` sets how often the kernel drops the packets that are done with their step.  It doesn't change the physics, but 16 makes the transport about twice as fast here as the default of 128.

## 4. Attach the observer

```python
sim = rp.Sim(mesh)
sim.Attach("observer", rp.transport.Observer(spectrum, time_binning="log", t_min=t_start,
                                             t_max=t_end, dt_fraction=0.05))
snapshot = rp.output.Snapshot("snapshot.h5")
```

The observer collects the light that escapes, so this is where our spectra come from.  The default one puts everything into a single time bin, but we want to see the supernova change.  This one has logarithmic time bins that are each 5% of the current time, and it uses the same frequency bins as the mesh.  Attach it before the first call to `imc`, since otherwise the transport makes the default one for you.

## 5. Write the loop

```python
lte(mesh)
opacity(mesh)
gamma_opacity(mesh)

step = 0
while t_end - mesh.t > 1.0:
    dt = min(dt_fraction * mesh.t, t_end - mesh.t)

    snapshot(mesh)              # Write the state of the gas to the file
    decay_energy(mesh, dt)      # Find the energy from radioactivity in dt
    imc(sim, dt)                # Move the packets and find the radiation field
    decay_composition(mesh, dt) # Update the composition
    mesh.Advance(dt)            # Expand the mesh
    find_T(mesh)                # Find the new gas temperature
    opacity(mesh)               # Find the opacities for the next step
    gamma_opacity(mesh)

    step += 1
    if step % 20 == 0:
        print(f"step {step:4d}  t = {mesh.t / cst.day2s:6.2f} d  "
              f"packets = {sim.packets.n:8d}  "
              f"T_gas = {float(mesh.gas.T_gas.min()):7.1f} to "
              f"{float(mesh.gas.T_gas.max()):7.1f} K")

snapshot(mesh)
rp.output.WriteSpectrum(sim.observer, "spectrum.h5")
```

The transport needs an opacity in the first step, and the opacity needs populations, so we call these operators once before the loop.  If your model has the composition at the time of the explosion, call `decay_composition(mesh, t_start)` before `lte`.

The loop is the one from the static sphere with radioactivity added.  The order matters most around `mesh.Advance`.  `decay_energy` and `imc` cover the time from `mesh.t` to `mesh.t + dt`, so they go before it.  `find_T` and the opacities describe the gas at the new time, so they go after it.

## 6. Read the spectrum

`rp.output.WriteSpectrum` saves everything that the observer collected, and `rp.output.ReadSpectrum` gives it back to you as a dictionary of numpy arrays:

| Key | Shape | What it is |
| --- | --- | --- |
| `time`, `time_edges` | (n_t), (n_t + 1) | Time bins [s] |
| `nu`, `nu_edges` | (n_nu), (n_nu + 1) | Frequency bins [Hz] |
| `Lnu` | (n_t, n_nu) | Luminosity [erg s$$^{-1}$$ Hz$$^{-1}$$] |
| `Lnu_angular` | (n_t, n_phi, n_theta, n_nu) | The same, for each viewing direction |

Our model is 1D and looks the same from every direction, so we use `Lnu`.  Each row is the spectrum at one time.  Most SN Ia spectra are plotted versus wavelength, so we convert with $$L_\lambda = L_\nu \nu^{2}/c$$:

```python
import matplotlib.pyplot as plt

data = rp.output.ReadSpectrum("spectrum.h5")
time = data["time"] / cst.day2s                                 # [d]
wavelength = cst.c_light / data["nu"] * 1.0e8                   # [Angstrom]
L_lambda = data["Lnu"] * data["nu"] ** 2 / cst.c_light * 1.0e-8 # [erg/s/Angstrom]

times_to_plot = [13.0, 20.0, 35.0] # [d]
figure, axes = plt.subplots(len(times_to_plot), 1, figsize=(6.0, 7.0), sharex=True,
                            layout="constrained")
for axis, time_to_plot in zip(axes, times_to_plot):
    row = np.argmin(np.abs(time - time_to_plot))
    axis.plot(wavelength, L_lambda[row], color="crimson", lw=0.8,
              label=f"{time[row]:.1f} days")
    axis.set_ylabel(r"$L_\lambda$ [erg s$^{-1}$ $\mathrm{\AA}^{-1}$]")
    axis.set_ylim(bottom=0.0)
    axis.legend()
axes[-1].set_xlim(2000.0, 10000.0)
axes[-1].set_xlabel(r"Wavelength [$\mathrm{\AA}$]")
figure.savefig("spectra.pdf")
```

You should get something like this:

![Spectra of the SN Ia model at 13, 20, and 35 days after the explosion](assets/images/snia_spectra.svg)

The first panel is close to peak brightness, and it has the features that you'd look for in a real SN Ia.  The dip near $$6100\,\AA$$ is Si II λ6355, which is blueshifted since the gas in front of the supernova is moving toward us.  The wide dips near 3500 and $$7700\,\AA$$ are the Ca II H&K lines and the Ca II infrared triplet.  These are blueshifted much more than the silicon, since calcium is opaque all the way to the outer edge of our model.  By $$35\,days$$, the ejecta are cooler and thinner, and the spectrum breaks up into separate peaks.

The small, jagged wiggles are Monte Carlo noise.  They get smaller if you raise `packets_per_day`.  Be careful with the first ~$$5\,days$$, since very little light has escaped by then and those spectra are mostly noise.

As a sanity check, add up each spectrum to get the light curve:

```python
luminosity = (data["Lnu"] * np.diff(data["nu_edges"])).sum(axis=1) # [erg/s]
```

It should peak at ~$$2.9 \times 10^{42}\,erg\,s^{-1}$$ around 12-$$13\,days$$.

## 7. Switch to NLTE

LTE is a good place to start, but the thin, outer layers of a supernova aren't in LTE.  `examples/SN_Ia/run_nlte.py` is the same script without this assumption (NLTE).  The main change is one new operator:

```python
nlte = rp.atomic.NLTE(atomic_data, processes=[
    rp.atomic.CollisionalRates(),              # Collisions with thermal electrons
    rp.atomic.RadiativeRates(use_J_blue=True), # Lines, photoionization, and recombination
    rp.atomic.NonthermalRates()])              # Fast electrons from radioactivity
```

We give this to `find_T` in place of `lte`, and the loop stays exactly the same.  There are three more things to know:

- NLTE needs a radiation field to work with and we don't have one before the first step.  The script keeps `lte` around to make the initial state.
- The opacity uses `line_epsilon="collisional"`, which gets the absorbed fraction of each line from its collision rates instead of setting it to 1.
- `imc` gets `line_resonance=True`, `line_J_blue=True`, and `line_downbranching=True`.  These follow packets through individual strong lines, save the radiation that reaches each line for the rate equations, and let a packet leave through a different line than the one it came in on.
