---
layout: page
parent: Expanding flows
title: Kilonova
nav_order: 3
---

# Kilonova

Let's model a kilonova, which is the glow from the debris of a neutron star merger.  The merger throws out neutron-rich gas, and rapid neutron captures build it up into heavy elements (the r-process).  These are radioactive, so their decays keep the gas hot for weeks.  This is also likely where a lot of the universe's gold comes from, but our model stops at ytterbium, so there's none in this one (sorry).

RadPy has one decay chain built in, $$^{56}$$Ni -> $$^{56}$$Co -> $$^{56}$$Fe, which is no help here.  Instead, we'll write our own operator for the heat from the r-process and call it in the loop next to the built-in ones.  The rest of the script has the same structure as the one in [SN Ia](SN_Ia.html).

Our model is a *red kilonova component* from [Kasen et al. 2017](https://doi.org/10.1038/nature24453)'s paper on AT 2017gfo, the kilonova from GW170817.  The blue one is made of the lighter r-process elements, moves at ~0.3c, and dominates for the first ~$$2\,days$$.  The red one has more lanthanides, moves at ~0.1c, and takes over after ~$$5\,days$$.

There's no example script for this page since our atomic data is private for now.  It'll be released with Martas & Brethauer 2027 (in prep).  The setup is the same for any other atomic dataset, so you can follow along with your own.  You do need one, since the atomic data that comes with RadPy stops at nickel.  [Installation](Installation.html) covers the file format.  With our data, the run takes ~$$5.5\,minutes$$ on an RTX 5090.

## 1. Build the ejecta

```python
import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst

M_ejecta = 0.03 * cst.Msun_g
v_kinetic = 0.1 * cst.c_light # sqrt(2 * kinetic energy / mass)
X_lanthanide = 0.01           # Mass fraction of the lanthanides
t_start = 0.25 * cst.day2s    # [s]
n_shells = 80

# These two integrals set the mass and kinetic energy of the density profile
mass_integral = 1.0 / (3 - 1) + 1.0 / (10 - 3)
energy_integral = 1.0 / (5 - 1) + 1.0 / (10 - 5)
v_transition = v_kinetic * np.sqrt(mass_integral / energy_integral)

# x is v / v_transition at the outer edge of each shell.  The ejecta end where the
# density is 1000 times less than it is at the transition
x = np.linspace(1.0e-3, 10.0 ** 0.3, n_shells)
r_borders = np.concatenate(([0.0], x * v_transition * t_start))
volume = 4.0 / 3.0 * np.pi * np.diff(r_borders ** 3)
density = np.where(x < 1.0, x ** -1.0, x ** -10.0)
density *= M_ejecta / (density * volume).sum()

# Z, A, and solar_r_process are yours, with one entry for each element
X = np.zeros(Z.size)
for group, X_group in ((Z >= 57, X_lanthanide), (Z < 57, 1.0 - X_lanthanide)):
    X[group] = X_group * solar_r_process[group] / solar_r_process[group].sum()
mass_fraction = np.tile(X, (n_shells, 1))
```

We follow the default model from Kasen et al. 2017.  The ejecta are spherical, in homologous expansion, and have the same composition everywhere.  Their density is a broken power law, which falls off slowly on the inside ($$v^{-1}$$) and steeply on the outside ($$v^{-10}$$).  This leaves us with three parameters to pick:

- *Mass:*  We use $$0.03\,M_\odot$$.
- *Kinetic velocity:*  This is the velocity that gives $$E = Mv^{2}/2$$ for the whole ejecta.  Ours is 0.1c, which puts the density break at 0.12c and outer edge at 0.24c.
- *Lanthanide mass fraction:*  This mostly controls the opacity.  We use 1%, which makes our kilonova red (lanthanides are *very* opaque).

`solar_r_process` is the mass of each element in the solar r-process pattern, and we use gallium (Z = 31) to ytterbium (Z = 70).  The code scales the lanthanides to 1% of the mass and everything else to 99%, so the units don't matter.

## 2. Write the heating operator

An operator is a class that reads fields from the mesh and writes its results back.  Ours needs to answer two questions in each time step: how much energy the decays release and where that energy goes.

### How much energy

```python
def HeatingRatePerMass(t):
    """Energy from the decays of the r-process elements at the time t [s], in erg/s/g."""
    t_days = t / cst.day2s
    return (8.4939e9 * t_days ** -1.3642
            + 8.3425e9 * np.exp(-t_days / 3.6280)
            + 8.8616e8 * np.exp(-t_days / 10.847))
```

There are far too many r-process isotopes to follow one-by-one, so we use a fit to their total from [Lippuner & Roberts 2015](https://doi.org/10.1088/0004-637X/815/2/82).  The coefficients depend on the conditions in the merger.  Ours are for an electron fraction of 0.13, an entropy of 32 $$k_B$$ per baryon, and an expansion timescale of $$0.84\,ms$$.  These fits cover 0.1 to $$100\,days$$ and our run is well within that.

### Where it goes

Each decay splits its energy between a few kinds of particles.  We use the shares from [Bulla 2023](https://doi.org/10.1093/mnras/stad232):

| Particle | Share | What happens to it |
| --- | --- | --- |
| Gamma rays | 40% | Travel through the ejecta and can escape |
| Beta particles | 20% | Heat the gas where they're made |
| Alpha particles | 5% | Heat the gas where they're made |
| Neutrinos | 35% | Leaves without interacting |

RadPy already knows how to move gamma rays, so we just have to hand them over.  We can also ignore the neutrinos.  This leaves the alpha and beta particles, which slow down by running into the gas.  Dense gas stops them right away, but as the ejecta thin out, it takes them longer to lose their energy and some of it never makes it into the gas.  The fraction that does is $$ln(1 + \eta)/\eta$$ with $$\eta = 2A/(t\rho)$$ ([Barnes et al. 2016](https://doi.org/10.3847/0004-637X/829/2/110); [Wollaeger et al. 2018](https://doi.org/10.1093/mnras/sty1018)), where A is $$1.2 \times 10^{-11}\,g\,s\,cm^{-3}$$ for alpha particles and $$1.3 \times 10^{-11}\,g\,s\,cm^{-3}$$ for beta particles.

Be careful if you get this from Bulla 2023 since Equation 7 has $$1 + \eta$$ in the denominator.  This is likely a typo.  It sends the fraction to zero in dense gas, which is where the particles should lose all of their energy.

### Put it together

```python
class RProcessHeating(rp.Operator):
    reads = (rp.fields.DENSITY,)

    def __init__(self):
        # All of our gamma rays have 1 MeV, so they fit in one bin
        nu_gamma = 1.0 * cst.MeV2erg / cst.h_planck
        gamma_spectrum = rp.SpectrumGrid(nu_min=0.999 * nu_gamma, nu_max=1.001 * nu_gamma,
                                         n_bins=1)
        self.gamma_source = rp.emission.SourceSpec("rprocess_gamma", spectrum=gamma_spectrum,
                                                   particle="gamma")
        self.lepton_source = rp.emission.SourceSpec("rprocess_lepton")

    def Prepare(self, mesh):
        mesh.DefineSource(self.gamma_source)
        mesh.DefineSource(self.lepton_source)
        super().Prepare(mesh)

    def AbsorbedFraction(self, mesh, loss_coefficient):
        eta = 2.0 * loss_coefficient / (mesh.t * mesh.gas.density)
        return tch.log1p(eta) / eta

    def __call__(self, mesh, dt):
        self.Prepare(mesh)
        mass = mesh.gas.density * mesh.geometry.volume
        E_decay = mass * HeatingRatePerMass(mesh.t) * dt # [erg] in each cell

        # Gamma rays
        mesh.source.rprocess_gamma_energy = 0.40 * E_decay
        mesh.source.rprocess_gamma_spectrum = 1.0

        # Alpha and beta particles
        mesh.source.rprocess_lepton_energy = E_decay * (
            0.05 * self.AbsorbedFraction(mesh, 1.2e-11)
            + 0.20 * self.AbsorbedFraction(mesh, 1.3e-11))
```

Let's go through the pieces:

- `reads` lists the fields that the operator needs.  Ours is the density.  If your operator makes a new field, you'd list it in `writes`.
- `SourceSpec` describes a source of energy.  The gamma-ray source has `particle="gamma"` and its own frequency grid, since our main one stops well short of $$1\,MeV$$.  The other source has no frequency grid, which makes it a *thermal* source.  The transport emits its energy as light with the same spectrum as the gas's own emission.
- `Prepare` tells the mesh about our sources.  The mesh then makes the `rprocess_gamma_energy`, `rprocess_gamma_spectrum`, and `rprocess_lepton_energy` fields for us.
- `__call__` does the work.  Each source wants the energy in erg that each cell emits over the *whole step*, so remember the `dt`.  The spectrum is a relative weight for each bin.  We have one bin, so any positive number works.

(Yes, alpha particles aren't leptons.  `rprocess_lepton_and_also_alpha_particle` was a bit long.)

Nothing here depends on the number of dimensions.  `mesh.gas.density` has one entry per cell on every mesh, so the same operator works in 2D and 3D.  It also never mentions a packet since that's the transport's job.

We use the heating rate from the start of the step, but the real one drops as the step goes on.  Our steps are at most 2% of the current time, so we get ~1% too much heat over the whole run.  If you want longer steps, average the rate over the step instead.

## 3. Use it in the loop

```python
rprocess_heating = RProcessHeating()

packets_per_second = 1.0e7 / cst.day2s
imc = rp.transport.IMC(n_packets={
    "rprocess_gamma": rp.transport.PacketRate(0.5 * packets_per_second),
    "rprocess_lepton": rp.transport.PacketRate(0.5 * packets_per_second)},
    compact_every=16)
```

`imc` finds our sources on the mesh by itself, but it needs to know how many packets each one gets.  Use the names that you gave to `SourceSpec`.  If you forget one, RadPy raises an error.  Gamma rays have more of the energy, but most of them escape at late times and the other source makes most of the light, so we split the packets evenly.  By the end of the run, there are ~39 million packets on the GPU, so lower the rate if yours runs out of memory.

```python
while t_end - mesh.t > 1.0:
    dt = min(0.02 * mesh.t, 0.1 * cst.day2s, t_end - mesh.t)

    rprocess_heating(mesh, dt) # Our operator
    imc(sim, dt)
    mesh.Advance(dt)
    find_T(mesh)
    opacity(mesh)
    gamma_opacity(mesh)
```

This is the SN Ia loop with `rprocess_heating` in place of `decay_energy`.  Call it before every `imc`, since the transport empties the sources once it has emitted their energy.  We also don't need `decay_composition` because the fit already accounts for the decays and we keep the composition fixed.

There's one thing to know before you write a heat source of your own.  `find_T` balances the light that the gas emits with the light that it absorbs, and doesn't look at the sources.  Our heat gets into the gas temperature after the transport turns it into light and the gas absorbs that light.  This is fine while the ejecta are opaque, but the gas can end up too cold once they're transparent.

The other changes are smaller:

- *The frequency grid goes further into the infrared:*  We use 1,524 bins from $$10^{13}$$ to $$2 \times 10^{16}\,Hz$$.  The SN Ia grid stops at ~$$30,000\,\AA$$, but here ~27% of our light is past that at $$10\,days$$ because the lanthanides reprocess light into the IR.
- *`lte` has an extra ion stage:*  The center of the ejecta starts out hot enough to strip off more electrons than many r-process datasets have ions for.  `rp.atomic.LTE(atomic_data, saha_extra_stage=True)` adds one more stage on top of the last one in the data.
- *The starting temperature is a rough estimate:*  We take the heat released before $$0.25\,days$$, subtract what the expansion takes out, and assume that the rest is radiation.  The first `find_T` replaces it.

```python
t_past = np.geomspace(1.0, t_start, 1000)
heat_per_mass = np.trapezoid(HeatingRatePerMass(t_past) * t_past, t_past) / t_start
T_gas_start = (density * heat_per_mass / cst.a_rad) ** 0.25
```

## 4. Look at the results

We run to $$15\,days$$, but the plots that compare light stop at $$11.4\,days$$.  The outer edge moves at 0.24c, so light from the far side is late by a few days and the last spectra are incomplete.

### Heating

First, let's check that our operator does what we want:

![Fraction of the energy in gamma rays and in alpha and beta particles that the gas absorbs](assets/images/kilonova_absorbed_fraction.svg)

The gas absorbs ~90% of the gamma-ray energy at $$0.5\,days$$, ~10% at $$5\,days$$, and ~3% at $$10\,days$$.  The alpha and beta particles do much better, with ~92% of their energy going into the gas at $$10\,days$$.  They start with less energy than the gamma rays, but they're the larger source of heat after ~$$1.3\,days$$.  This is why it's worth treating the two separately.

### Light curve

Next, we add up each spectrum like we did for the SN Ia.  As a sanity check, we also ran the same ejecta, heating, and atomic data through Sedona ([Kasen et al. 2006](https://doi.org/10.1086/506190)), with one small change so that its packets stop at the exact edge of a frequency bin like ours do:

![Bolometric light curves of the kilonova from RadPy and Sedona with the heat that the gas absorbs](assets/images/kilonova_light_curve.svg)

After the first day, the two codes agree to within 3%.  Before that, they're within ~9%.  For the first ~$$5\,days$$, the gas absorbs more heat than it radiates.  The ejecta are opaque, so the light is stuck inside and loses energy to the expansion while it waits.  The curves then cross, and by $$10\,days$$ the kilonova is ~1.7 times brighter than its heating since the trapped light is finally getting out.

Don't read too much into the rise at the start.  The ejecta should already be full of radiation at $$0.25\,days$$, but ours start out empty in both codes, so they need time to fill up.  If you care about the first few days, add the missing radiation before the loop like in [SN IIP](SN_IIP.html):

```python
initial_radiation = rp.emission.InitialRadiation()
initial_radiation(mesh)
```

This source is named `"initial"`, and it needs its own entry in `n_packets`.  With the starting temperature from above, it makes the kilonova ~2 times brighter at $$1\,day$$ and ~27% brighter at $$2\,days$$, and the light curve fades from the start.  By $$7\,days$$, the difference is ~3%.

### Spectra

![Spectra of the kilonova from RadPy and Sedona at 1.5, 4.5, and 10 days after the merger](assets/images/kilonova_spectra.svg)

This is why it's called the red component.  At $$1.5\,days$$, ~73% of the light is past $$10,000\,\AA$$, and by $$4.5\,days$$ it's ~97%.  Lanthanides have a partially filled f-shell, which gives them a massive number of lines.  These lines block the optical, so the light leaves in the infrared instead.

The wide bumps are blends of many lines smeared together because the ejecta move at ~0.1c.  Where they're positioned depends on your atomic data, so don't worry if yours are in different places than ours.  [Brethauer et al. 2024](https://iopscience.iop.org/article/10.3847/1538-4357/ad7d83/meta) does a good job of highlighting the enormous differences that atomic data can make.

Finally, remember that this is all in LTE.  It's a good approximation while the ejecta are opaque, but it [breaks down](https://iopscience.iop.org/article/10.3847/1538-4357/ae1b8d/meta) as they become transparent, so the latest spectra should be treated with much caution.
