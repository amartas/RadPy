---
layout: page
title: Architecture
nav_order: 3
---

# Architecture

RadPy has four pieces:

- *Operators* do the physics
- The *mesh* holds everything that has a value in each cell
- The *sim* holds everything else that doesn't
- Your *script* calls the operators in some order

## Why modularity matters

Radiative transport is a loop of problems that all depend on each other.  The radiation field sets the gas temperature, the gas temperature sets the ion and level populations, the level populations set the opacity, and the opacity helps decide where the radiation goes next.  Each of these problems also have several reasonable solving methods that trade accuracy for computational expense.

If these methods are wired into each other, swapping one means hunting down every place that assumed it.  RadPy avoids this issue by making each piece of physics its own operator, each of which knows nothing about the others beyond the quantities it reads.  This gives us three powerful benefits:

1. *Clean comparisons:*  If you change one operator and keep the rest of the run the same, changes come from that operator.
2. *You only do the physics you need:*  Populations in local thermodynamic equilibrium (LTE) are cheap, while populations without that assumption (NLTE) are considerably more expensive.  Both operators write the same fields, so the opacity has zero clue which one ran.  You can get your model working in LTE first and upgrade to NLTE if you want it, like in the [SN Ia](SN_Ia.html) example.
3. *New physics slots right in:*  If RadPy is missing something, you can write an operator in your own script and call it next to the built-in ones.  The [Kilonova](Kilonova.html) example does this for r-process heating, and the transport treats it like any other source of energy.

## The mesh

The mesh is a database with the cell as its index.  Every quantity that has a value in each cell, like the density, opacity, or radiation field, is a *field* on the mesh.  Each *field* is a PyTorch tensor, and fields are sorted into groups, so e.g. the gas temperature is `mesh.gas.T_gas` and mean intensity `mesh.radiation.J_nu`.  Units are CGS.

A new mesh holds its geometry and little else.  Operators ask for the fields they need with `mesh.Require`, and the mesh makes any that don't exist yet.  This means that a new operator can bring a new quantity with it without any change to the mesh code.  The mesh also keeps track of:

- *Time.*  `mesh.t` is the one clock in a run.  `mesh.Advance(dt)` moves it forward.  If the mesh is in homologous expansion, this also moves the cells and rescales the densities/other relevant cellular quantities.
- *Frequency grid and composition,* which you attach to the mesh at the start.
- *Borders,* which can let radiation escape, absorb, or reflect.

RadPy has spherical meshes in one, two, and three dimensions (`Spherical1D`, `Spherical2D`, and `Spherical3D`), plus `Voronoi3D`, which builds its cells around any set of points that you give it.  [Multiple dimensions](Multiple_dimensions.html) covers the ones beyond 1D.  Importantly, the mesh remembers what modifies it.  `mesh.Describe()` prints a table of every field with its shape, unit, and operators that read and write it.  When a run gives you something strange, start there.

## Operators

An operator is one step of physics.  It reads fields from the mesh, does its job, and writes its results back to the mesh.  Using one takes two steps.  You first build the operator with its settings, like the atomic data or a temperature range.  Then, you call it like a function as many times as you need.  Operators that cover a span of time, like transport and radioactive decay, also take the length of the timestep.

The built-in operators come in five families:

| Module | What it finds | Operators |
| --- | --- | --- |
| `rp.atomic` | Electron density, ion fractions, and level populations | `LTE`, `NLTE` |
| `rp.opacity` | Absorption, scattering, and emissivity | `TotalOpacity`, `GammaRay` |
| `rp.emission` | Energy that each cell emits in the next step, and the composition after decay | `DecayEnergy`, `DecayComposition`, `ThermalEmission`, `InitialRadiation` |
| `rp.transport` | Radiation field and escaping light | `IMC`, `DDMC`, `HMC` |
| `rp.state` | Gas temperature | `RadiativeEquilibrium`, `IdealGas` |

The transport operators are Implicit Monte Carlo (IMC), which follows packets through the gas, Discrete Diffusion Monte Carlo (DDMC), which lets packets diffuse through opaque gas, and Hybrid Monte Carlo (HMC), which uses each one where it works best.  If you came here from statistics, this is a different HMC.  IMC runs on every mesh, while DDMC and HMC currently need `Spherical1D` (will change in future).

### How operators work together

Operators communicate through the mesh.  The opacity reads the level populations and doesn't need to know what wrote them, which lets us swap one operator for another.

Sometimes an operator needs another one to do its job, so you hand it over when you build it.  For example, a new gas temperature also changes the populations, so `RadiativeEquilibrium` takes your LTE or NLTE operator and calls it at the new temperature.  Similarly, `HMC` takes an `IMC` operator and a `DDMC` operator.  The same idea applies one level down.  `TotalOpacity` takes a list of opacities to add together, like lines, photoionization, and electron scattering.  `NLTE` takes a list of rate processes, which is where [nonthermal processes](Nonthermal_processes.html) come in.  If a process isn't in your list, it isn't in your physics.

### The order is up to you

This freedom (like Linux) has one pro and one con:
- *pro:* RadPy does what you tell it to do
- *con:* RadPy does what you tell it to do

An operator uses whatever is on the mesh when you call it, so if you update the temperature and forget the opacity, the transport will happily use the old one.  Additionally, a field that nothing's written yet is full of zeros.  RadPy raises an error for some of these mistakes, like transport before any opacity exists, but it can't know that you meant to update something.  The example scripts all have a working order, so we recommend starting from one of those.

## The sim

Some data doesn't belong to a cell.  Monte Carlo packets wander between cells and the observer, which collects the escaping light, isn't on the mesh at all.  This data lives in the sim, a container that holds your mesh, *stores* like `sim.packets` and `sim.observer`, and a set of counters and timers in `sim.stats`.  Despite the name, the sim doesn't run anything.  There's no `sim.Run()` or clock since the time is on the mesh.  The rule to remember is that transport operators take the sim and all other operators take the mesh.

Transport makes the stores it needs on its first call.  The one you'll likely want to make yourself is the observer, since the default puts all escaping light into a single time bin.  This is fine for a static problem, but a light curve with one point isn't much of a curve.  For those, attach an observer with your own time bins before the loop starts.

## Kokkos kernels

Wherever we can, we write operators with PyTorch operations on whole tensors.  GPUs are great at this since every cell gets the same arithmetic at the same time.

Some work doesn't fit that shape.  One packet may escape right away while its neighbor scatters thousands of times, and one cell may find its temperature in a few iterations while another needs dozens.  Other work, like adding up millions of lines in every cell, can need far more temporary memory than your GPU has.  For these, RadPy has *kernels*, which are C++ functions written with [Kokkos](https://kokkos.org), a library for parallel code.  In a kernel, each packet or cell can follow its own path.

Kernels handle:

- The packets in `IMC` and `DDMC`
- The rate equations in `NLTE`
- The partition functions and electron density in `LTE`
- The line opacity in `BoundBound_Sobolev`
- The temperature solve in `RadiativeEquilibrium`

The handoff between the two is small.  The operator sets up its tensors in PyTorch and gives the kernel their addresses in GPU memory.  The kernel then works on that memory directly, so the fields don't take a round trip through the CPU.  From your side, an operator with a kernel looks the same as one without, and you never need to call a kernel yourself.

In practice, this means that:

- You need an NVIDIA GPU to run any operator in this list.
- You need to build the kernels with `radpy-build` before your first run and again if you edit one.  [Installation](Installation.html) covers this.

If you're writing your own operator, start with PyTorch.  A kernel is worth the trouble once you run out of memory (or patience).

## How to use RadPy

You use RadPy by writing a Python script.  There's no input file to fill out, since the script does that job too.  Every script has the same basic parts:

1. Build the mesh, attach the frequency grid and the composition, and write your starting density, temperature, and so on to its fields.
2. Build the operators with the physics and settings you want.
3. Make the sim, and attach an observer if you want your own time bins.
4. Write the time loop, where each line calls one operator and `mesh.Advance(dt)` moves the run forward.
5. Save your results with `rp.output`, which writes spectra and snapshots of the mesh to HDF5 files.

Writing the loop yourself takes a few more lines than a run command would.  In exchange, you can see everything that happens in a time step and change any of it.  You can also stop between any two lines, plot a field, and keep going.  [Getting started](Getting_started.html) walks you through your first script.
