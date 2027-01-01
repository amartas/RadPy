---
layout: page
title: Getting started
nav_order: 4
---

# Getting started

Let's write a RadPy script from scratch for a simple static problem.  We have a sphere of gas with a mirror for its outer wall, and we fill it with ultraviolet light at (almost) a single frequency.  The gas absorbs this light and emits it again as thermal radiation.  Since nothing can escape, the gas and radiation should settle at the same temperature, and the spectrum should converge to a Planck function.  This is a good first problem because we know the answer before we start.  It also needs no atomic data and runs in a few seconds.  Before you begin, make sure that you've [installed](Installation.html) RadPy, built the Kokkos library, and read [Architecture](Architecture.html).

## 1. Choose the settings

```python
import numpy as np
import torch as tch
import matplotlib.pyplot as plt
import radpy as rp
from radpy import constants as cst

radius = 1.0          # Radius of the sphere [cm]
n_cells = 10          # Number of shells in the sphere
n_bins = 60           # Number of frequency bins
T_gas_start = 3.0e3   # Gas temperature at the start [K]
T_equilibrium = 1.0e4 # Temperature that we expect at the end [K]
n_packets = 600000    # Number of Monte Carlo packets
n_steps = 8           # Number of time steps
```

## 2. Build the mesh

```python
mesh = rp.mesh.Spherical1D(np.linspace(0.0, radius, n_cells + 1))
mesh.SetBorder("r_outer", "reflect")
```

`Spherical1D` is a set of concentric shells.  You give it the radii of the shell borders, so 10 cells need 11 radii.  A mesh is static unless you ask for a flow, which means that we're already done with the geometry.  The outer border is `"open"` by default, which lets light escape.  We want to keep all of ours, so we change it to `"reflect"`.  Our innermost radius is zero, so there's no inner border to set.

## 3. Attach the spectrum

```python
mesh.AttachSpectrum(rp.SpectrumGrid(nu_min=1.0e13, nu_max=1.0e16, n_bins=n_bins))
```

This gives the mesh 60 frequency bins from $$10^{13}$$ to $$10^{16}\,Hz$$, with logarithmic spacing by default.  Every field that depends on frequency now uses this grid, so the opacity, for example, has one value for each cell and bin.  Make sure that your grid covers the light you start with and the light you expect to end with.  Ours holds more than 99.99% of the energy in a Planck function at $$10,000\,K$$, so we're safe.

## 4. Put the gas on the mesh

```python
mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
mesh.gas.density = 1.0
mesh.gas.T_gas = T_gas_start
```

A new mesh doesn't have a density or a temperature yet.  `mesh.Require` makes these fields and fills them with zeros, and then we write our own values.  A single number fills every cell.  If your model has structure, give the field an array with one value for each cell instead.  Most scripts also attach a composition here.  Our gas has the same opacity at every frequency no matter what it's made of, so we can skip that step.

## 5. Build the operators

```python
opacity = rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=5.0)])
find_T = rp.state.RadiativeEquilibrium()
imc = rp.transport.IMC(n_packets={"initial": n_packets})
```

These lines save the settings of each operator.  No physics happens until we call them.

- `opacity` adds together a list of opacities.  Our list has one entry, a gray absorption opacity of $$5\,cm^{2}\,g^{-1}$$.  With a density of $$1\,g\,cm^{-3}$$ and a radius of $$1\,cm$$, the optical depth from the center to the surface is 5.
- `find_T` finds the temperature where each cell emits as much energy as it absorbs (radiative equilibrium).  In a run with atomic data, you'd also give it an operator for the ion and level populations.
- `imc` moves the radiation with Implicit Monte Carlo (IMC), where each packet carries a small part of the energy.  `n_packets` sets how many packets each source gets, so its keys have to match the names of your sources.  We'll make the `"initial"` source next.

## 6. Define the source

```python
mesh.DefineSource(rp.emission.SourceSpec("initial", spectrum=mesh.spectrum,
                                         emission_time="start"))
mesh.source.initial_energy = cst.a_rad * T_equilibrium ** 4 * mesh.geometry.volume
mesh.source.initial_spectrum[:, 5 * n_bins // 6] = 1.0
```

A source tells the transport how much energy each cell emits in the next step and at which frequencies.  `mesh.DefineSource` makes two fields with the source's name in them and we fill in both:

- `initial_energy` is the energy that each cell emits.  Radiation at a temperature T has an energy density of aT$$^{4}$$, so we use this to give every cell the right amount of energy for $$10,000\,K$$.  This is how we know where the run should end up.
- `initial_spectrum` is the relative energy in each frequency bin.  We put everything into bin 50, which is at ~$$3.3 \times 10^{15}\,Hz$$ (~$$900\,\AA$$).  A Planck function at $$10,000\,K$$ peaks near $$6 \times 10^{14}\,Hz$$, so the gas has some work to do.

`emission_time="start"` releases all of the energy at the start of the step, as if the light was already there.  The default is `"uniform"`, which spreads the energy across the step and makes more sense for something like radioactive decay.  The transport sets a source's energy back to zero after emitting it, so this source emits once.  The same 600,000 packets then bounce around for the rest of the run.  You usually won't need to do this by hand, since the operators in `rp.emission` define their own sources.  If you want a run to start with a Planck spectrum, `rp.emission.InitialRadiation` does it for you.  We skipped it because we want to start with the wrong (read: non-steady-state) spectrum.

## 7. Write the loop

```python
sim = rp.Sim(mesh)
opacity(mesh)

dt = 2.0 * radius / cst.c_light
for step in range(n_steps):
    imc(sim, dt)     # Move the packets and find the radiation field
    mesh.Advance(dt) # Move the clock forward
    find_T(mesh)     # Find the new gas temperature
    opacity(mesh)    # Find the opacity and emissivity for the next step
    print(f"step {step + 1}: T_gas = {float(mesh.gas.T_gas.min()):.1f} to "
          f"{float(mesh.gas.T_gas.max()):.1f} K")
```

The sim holds our packets, so the transport takes `sim` while everything else takes `mesh`.  We call `opacity` once before the loop since the packets need an opacity in the first step.  Our time step is the time that light takes to cross the sphere.  A packet covers 10 mean free paths in that time, so the gas absorbs nearly every packet at least once in each step.

Why do we call `opacity` again if a gray opacity never changes?  `TotalOpacity` also writes the emissivity, which depends on the temperature.  Without that last call, the gas would find its new temperature and then keep emitting as if it were still at $$3,000\,K$$.  RadPy won't stop you from doing this, so keep it in mind when you write your own loops.

## 8. Read the output

### The temperature

Run the script, and you should see something like this:

```
step 1: T_gas = 9991.0 to 10002.6 K
step 2: T_gas = 9956.6 to 10009.7 K
step 3: T_gas = 9986.0 to 10013.1 K
step 4: T_gas = 9995.9 to 10014.1 K
step 5: T_gas = 9990.2 to 10029.3 K
step 6: T_gas = 9994.5 to 10036.3 K
step 7: T_gas = 9995.9 to 10026.3 K
step 8: T_gas = 9991.3 to 10007.7 K
```

Your numbers will be a little different since the packets are random.  Every cell stays within ~1% of $$10,000\,K$$ and the scatter is Monte Carlo noise.  The innermost cell is usually the worst, since it has 0.1% of the volume and therefore ~600 of our 600,000 packets.

The gas reaches $$10,000\,K$$ in a single step, which looks suspiciously fast.  Is the run already finished?  Not yet.  With a gray opacity, the gas temperature depends on the total energy of the radiation, whatever its frequency.  We set that total ourselves, so `find_T` has the right answer immediately.  The spectrum takes longer.  During the first step, the gas is still emitting at $$3,000\,K$$, so the radiation ends up with a peak near $$1.7 \times 10^{14}\,Hz$$.  The gas emits at $$10,000\,K$$ from the second step onward, and the spectrum settles into the right shape a few steps later.  This has an important consequence for your own runs, since one quantity that's stopped changing doesn't mean that the rest have.

### The spectrum

Next, we compare the radiation field with the Planck function:

```python
# Mean intensity of the full sphere, where each cell counts by its volume
volume = mesh.geometry.volume
J_nu = (mesh.radiation.J_nu * volume[:, None]).sum(dim=0) / volume.sum()

T_planck = tch.tensor([T_equilibrium], device=mesh.device, dtype=tch.float64)
planck = rp.utils.Planck.Planck(mesh.spectrum.nu, T_planck)[0]

# Matplotlib needs numpy arrays on the CPU
nu = mesh.spectrum.nu.cpu().numpy()
J_nu = J_nu.cpu().numpy()
planck = planck.cpu().numpy()

figure, axis = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
axis.loglog(nu, planck, color="black", label=f"Planck function at {T_equilibrium:.0f} K")
axis.loglog(nu, J_nu, "o", ms=3, color="crimson", label="RadPy mean intensity")
axis.set_ylim(planck.max() * 1e-6, planck.max() * 3.0)
axis.set_xlabel("Frequency [Hz]")
axis.set_ylabel(r"$J_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$ sr$^{-1}$]")
axis.legend()
figure.savefig("static_sphere.pdf")
```

`mesh.radiation.J_nu` is the mean intensity in each cell and frequency bin, averaged over the last time step.  Fields are PyTorch tensors on your GPU, so you can do math with them directly and move the result to the CPU when you want to plot it.

![Mean intensity of the sphere after eight steps, on top of the Planck function at 10,000 K](assets/images/static_sphere.svg)

The points follow the Planck function, and the spike that we started with at $$3.3 \times 10^{15}\,Hz$$ is gone.  You can see some scatter at the lowest frequencies, since few packets end up in those bins.

### Everything else

The plot uses one field, but the mesh holds plenty more.  `mesh.Describe()` prints all of them with the operators that read and write each one.  Here are a few of its rows:

```
field                shape     unit                        made by       read by                             written by
-------------------  --------  --------------------------  ------------  ----------------------------------  --------------------------
gas.density          (10,)     g cm^-3                     user          Gray, TotalOpacity                  user
gas.T_gas            (10,)     K                           user          TotalOpacity, RadiativeEquilibrium  user, RadiativeEquilibrium
opacity.emissivity   (10, 60)  erg s^-1 cm^-3 Hz^-1 sr^-1  TotalOpacity  IMC                                 TotalOpacity
radiation.J_nu       (10, 60)  erg s^-1 cm^-2 Hz^-1 sr^-1  IMC           RadiativeEquilibrium                IMC
```

You can follow our loop through this table.  `IMC` writes `J_nu`, `RadiativeEquilibrium` reads it to write `T_gas`, and `TotalOpacity` reads that to write the emissivity for the next `IMC` call.

The sim has its own output.  As a sanity check, `sim.packets.n` should be 600,000 and `sim.observer.n_escaped` should be 0, since our mirror doesn't let anything out.

To save the run to a file, make a snapshot writer before the loop:

```python
snapshot = rp.output.Snapshot("snapshot.h5", fields=[rp.fields.J_NU])
```

Then, call `snapshot(mesh)` at the end of each step.  Every call adds one row to the HDF5 file with the time, the geometry, and the gas and radiation fields.  Fields with a frequency axis can get large, so the writer leaves them out unless you ask for them like we did with `J_NU`.  `rp.output.ReadSnapshot("snapshot.h5")` reads the file back as a dictionary of numpy arrays.

## Things to try

You now have a working RadPy script, so go break it:

- *Open the border.*  Change `"reflect"` to `"open"`.  The light escapes and nothing replaces it, so the sphere cools from the outside in.
- *Use fewer packets.*  With 6,000 packets, the temperature is off by hundreds of K in the worst cells.  The noise drops with the root of the number of packets, so 10 times less noise costs 100 times more packets.
- *Make the gas thinner.*  Change `kappa_abs` to 0.1.  The temperature still looks right after one step, but the original spike is still in the spectrum after eight.  How many steps do you need to get rid of it?

When you're ready for gas that moves, go to [Expanding flows](Expanding_flows.html).  The loop there has the same idea but with a few more operators.
