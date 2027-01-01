---
layout: page
parent: Expanding flows
title: SN IIP
nav_order: 2
---

# SN IIP

Let's model a Type IIP supernova (SN IIP).  We'll start at $$20\,days$$ after shock breakout and run out to to $$170\,days$$.  The hydrogen envelope traps much of the radiation deposited by the shock.  Then, as the ejecta expand, the hydrogen recombines inwards, letting the radiation out at about a constant rate, making the plateau.  Once the hydrogen has all recombined, the decay of $$^{56}$$Co dominates and the light curve falls onto a radioactive tail.

The script has the same structure as the one in [SN Ia](SN_Ia.html).  We'll cover what's different here:

1. The mesh has a hole in the middle
2. The ejecta start out full of radiation
3. The transport is a hybrid of IMC and DDMC

The full script is `examples/SN_IIP/run.py`, which runs in ~$$17\,minutes$$ on an RTX 5090.  Our starting model is a Stella table with 316 shells.  It has $$9.3\,M_\odot$$ of ejecta, about $$5.3\,M_\odot$$ of which is hydrogen and $$0.01\,M_\odot$$ $$^{56}$$Ni.

## 1. Expand around a hole

```python
r_0 = np.cbrt(r_outer[0] ** 3 - 3.0 * shell_mass[0] / (4.0 * np.pi * density[0]))
r_borders = np.concatenate(([r_0], r_outer))

t_start = np.sqrt((shell_mass * (r_velocity - r_0) ** 2).sum()
                  / (shell_mass * velocity ** 2).sum())
t_breakout = t_start - t_start_since_breakout

mesh = rp.mesh.Spherical1D(r_borders, flow="homologous", t=t_start, r_0=r_0)
```

Our SN Ia went all the way down to r = 0.  This model stops at ~$$1.1 \times 10^{13}\,cm$$ since MESA cuts out the core that collapsed into a neutron star.  The table has the outer radius of each shell, so we use the mass and density of the first one to find its inner radius.  A mesh with a hole has a second border named `"r_inner"`, which reflects by default.  This is what we want because light that enters an empty hole comes out of the other side, and in 1D the other side looks the same as this one.

By default, homologous expansion starts at the center with v = r/t.  This would move our inner border too, and the hole would grow along with the ejecta.  `r_0` is the radius where the expansion starts, so the velocity becomes $$v = (r - r_0)/t$$ and the inner border stays put.

Next, we need `t`, which is the time since the *explosion*.  The table is from $$20\,days$$ after *breakout*, and the shock took a while to reach the surface of the star.  Stella doesn't tell us how long, so we pick the `t` that gives our ejecta the same kinetic energy as Stella's and get $$21.4\,days$$.  If you use $$20\,days$$ instead, the ejecta have ~14% more kinetic energy and the plateau ends ~$$3\,days$$ early.  Keep in mind that `mesh.t` now runs $$1.4\,days$$ ahead of the time since breakout, so subtract `t_breakout` before you compare anything.

## 2. Add the initial radiation

```python
initial_radiation = rp.emission.InitialRadiation()
initial_radiation(mesh, energy_density=radiation_energy_density, T_rad=T_rad_start)
```

At $$20\,days$$, our ejecta hold ~$$1.4 \times 10^{49}\,erg$$ of radiation, while radioactive decay adds ~$$9 \times 10^{47}\,erg$$ over the entire run.  `InitialRadiation` makes the `"initial"` source that we built by hand in [Getting started](Getting_started.html).  Each cell gets a Planck spectrum at `T_rad`, scaled to `energy_density`.  Call it once before the loop, and the first transport step emits everything.  Stella gives us the radiation pressure, which we multiply by three to get the energy density.  If your model doesn't have these, `initial_radiation(mesh)` uses the gas temperature for both.  This is a good assumption where the gas is opaque.  In our model, the two temperatures agree to better than 1% there, but the radiation is up to 24% cooler than the gas in the transparent outer layers.

## 3. Use hybrid transport

At the start, the optical depth from the surface of our ejecta to the center is ~18,000.  Implicit Monte Carlo (IMC) follows a packet interaction-by-interaction, so in a gas this opaque, each packet has many interaction events.  IMC transport cost increases with the number of interaction events, so each packet works hard and goes nowhere (we've all had weeks like this).  Discrete Diffusion Monte Carlo (DDMC) bypasses this issue by applying a diffusive approximation.  A DDMC packet knows which cell it's in but has no position inside of it, and crosses to neighboring cells at a rate from the diffusion equation.  One hop replaces a huge number of interactions.  However, diffusion is a bad approximation in transparent gas, so we need IMC for the outer layers.  Hybrid Monte Carlo (HMC) uses both:

```python
imc = rp.transport.IMC(n_packets={
    "initial": n_initial_packets,
    "decay_gamma": rp.transport.PacketRate(0.97 * packets_per_second),
    "decay_lepton": rp.transport.PacketRate(0.03 * packets_per_second)},
    max_substeps=1000000,
    compact_every=16)
ddmc = rp.transport.DDMC(tau_lump=7.0)
hmc = rp.transport.HMC(imc, ddmc, tau_ddmc=8.0, tau_spatial=16.0)
```

In the loop, `hmc(sim, dt)` replaces `imc(sim, dt)`.  It writes the same fields and uses the same observer, so the other operators have no idea that anything changed (this is why RadPy is modular).  At the start of the run, a step takes ~$$0.3\,s$$ with HMC and ~$$9\,s$$ with IMC.  HMC picks a method for each frequency bin of each cell, so one cell can use DDMC in the ultraviolet and IMC in the infrared.  Three optical depths control this, all measured across a single cell:

- `tau_ddmc` is where DDMC takes over.  Bins with at least this optical depth use DDMC and the rest use IMC.
- `tau_spatial` is the optical depth that a bin needs before IMC can hand over a packet in the middle of a step.  Use ~2 times `tau_ddmc`.  If the two are too close, packets that leak out of the opaque gas can return back in and too much radiation piles up at the edge.
- `tau_lump` is for absorption alone.  The gas absorbs and re-emits a packet in these bins almost constantly, so DDMC lumps them together and treats them as one.  It can't be larger than `tau_ddmc`.

Gamma rays always use IMC, and HMC handles this for you.  The one rule for your loop is that `mesh.Advance` needs the same `dt` that you gave to `hmc`, since DDMC moves its packets along with the gas.  We also raise `max_substeps`, which limits how many events a packet can have in one step.  Bins just below `tau_ddmc` are still pretty opaque, and we want their packets to finish.

Should you use HMC for everything?  Probably not.  It needs a `Spherical1D` mesh for now, and it can lose accuracy when many bins are opaque but below `tau_ddmc`.  Packets then switch methods constantly, and a packet that leaves DDMC often gets a random position in its cell, so the radiation spreads out too quickly.  Our SN Ia has this problem.  With the default thresholds, HMC makes it up to ~8% brighter than IMC does between 5 and $$10\,days$$, so we stuck with IMC there.  As a sanity check, run a few days of your own model with both before you commit to HMC.

## 4. Smaller changes

- *The time step is fixed at $$0.1\,days$$:*  The SN Ia used 1% of the current time, which would be a full day by day 100.  A cell's opacity drops sharply when its hydrogen recombines, and `find_T` works with the opacity from before the drop.  With steps that long, these cells flip back and forth between ionized and neutral.
- *The spectrum has 60 bins:*  This is enough for a light curve.  If you want line profiles, use a few thousand.
- *The $$^{56}$$Ni needs to decay first:*  Stella's table lists the $$^{56}$$Ni from the time of the explosion, so we call `decay_composition(mesh, t_start)` before the first `lte(mesh)`.  The table has no $$^{56}$$Co, but we keep a column for it since the $$^{56}$$Ni has to turn into something.

## 5. Compare with Stella

`examples/SN_IIP/plot_light_curve.py` gets the bolometric luminosity like we did for the SN Ia and plots it with Stella's:

![Bolometric light curves of the SN IIP model from RadPy and Stella](assets/images/sniip_light_curve.svg)

It also prints a few numbers:

| Quantity | RadPy | Stella |
| --- | --- | --- |
| Mean plateau luminosity, 30 to $$90\,days$$ [erg s$$^{-1}$$] | $$7.4 \times 10^{41}$$ | $$7.8 \times 10^{41}$$ |
| End of the plateau (half of the mean luminosity) [days] | 106 | 105 |
| Tail luminosity at $$158\,days$$ [erg s$$^{-1}$$] | $$3.43 \times 10^{40}$$ | $$3.39 \times 10^{40}$$ |
| Decay time of the tail [days] | 110 | 112 |

You can follow the plateau in the snapshots.  The hydrogen recombines at ~$$6,000\,K$$, and this layer moves inward through the ejecta as they cool.  Half of the mass is neutral by day 80 and all of it is by day 140, which is around when the tail starts.  The tail's decay time should be close to the 111-day mean life of $$^{56}$$Co, and it is.

The two codes don't agree everywhere.  RadPy is ~4-12% fainter before day 60, and it's missing the shoulder in Stella's light curve near $$130\,days$$.  Stella is known to have some problems with how it calculates opacities, which [Tsang et al. 2020](https://iopscience.iop.org/article/10.3847/1538-4357/ab989d/meta) discussed in more detail.  Stella also solves hydrodynamics and our gas doesn't release any ionization energy when it recombines.  Both of these differences contribute to an imperfect reproduction, but we're certainly close.

You may have noticed that the plot stops before day 170.  Light from the far side of the ejecta takes longer to reach us, and some of it is still on its way out when the run ends.  This means that the last ~$$3\,days$$ of `spectrum.h5` are too faint, so cut them if you make your own light curve.
