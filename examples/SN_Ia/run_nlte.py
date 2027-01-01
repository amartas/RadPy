# This is run.py with NLTE populations.  Each comment that starts with "NLTE:"
# marks a change from run.py.

import os
import h5py
import numpy as np
import radpy as rp
from radpy import constants as cst


### Preamble

# Relevant dirs
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
REPOSITORY_DIR = os.path.dirname(os.path.dirname(EXAMPLE_DIR))
model_path = os.path.join(REPOSITORY_DIR, "tests", "reference", "data", "snia_toy01_model.h5")
atomic_data_path = os.path.join(REPOSITORY_DIR, "examples", "atomic_data", "atomic_cmfgen.h5")
output_dir = os.path.join(EXAMPLE_DIR, "output", "nlte")

# We stop the model at 100 days (in seconds)
t_end = 100.0 * cst.day2s
dt_fraction = 0.01 # dt/t, so each timestep is 1% of the current time

# Upper and lower bounds on the frequency grid [Hz]
nu_min = 1.0e14
nu_max = 2.0e16
n_nu_bins = 4000 # How many bins in this range

# Temperature range for our model [K]
T_min = 100.0
T_max = 1.0e8

# We use Monte Carlo transport, so we add new packets each timestep from energy
# sources (radioactivity).  This sets how many packets we add per time [d^-1]:
packets_per_day = 1.0e5

# Load the model with h5py
with h5py.File(model_path, "r") as file:
    t_start = float(file["time"][()])
    r_borders = np.concatenate(([file["r_0"][()]], file["r_out"][:]))
    Z = file["Z"][:]
    A = file["A"][:]
    number_density = file["ndens"][:]
    number_fraction = file["composition"][:]
    T_gas_start = file["temperature"][:]

# The mass of an atom is A atomic mass units (the binding energy is small)
isotope_mass = A * cst.amu2g
mean_atom_mass = (number_fraction * isotope_mass).sum(axis=1)
density = number_density * mean_atom_mass
mass_fraction = number_fraction * isotope_mass / mean_atom_mass[:, None]

### Now we get to the actual RadPy interface

# We set up our spectrum grid:
spectrum = rp.SpectrumGrid(nu_min=nu_min, nu_max=nu_max, n_bins=n_nu_bins, spacing="log")

# Tell RadPy what elements & isotopes we have
composition = rp.Composition(Z=Z, A=A)

# We tell RadPy that we are using a mesh of spherical shells:
mesh = rp.mesh.Spherical1D(r_borders,         # cell borders
                           flow="homologous", # in homologous expansion (r = vt)
                           t=t_start          # when our initial model is
                           )

# Now we attach the spectrum and composition to our mesh
mesh.AttachSpectrum(spectrum)
mesh.AttachComposition(composition)

# Now that we have our mesh, we need to put quantities on that mesh.  Let's
# start with density, mass fractions, and temperature, all of which are gas
# quantities:
mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
mesh.gas.density = density
mesh.gas.mass_fraction = mass_fraction
mesh.gas.T_gas = T_gas_start

# Get our atomic data
atomic_data = rp.atomic.LoadAtomicData(atomic_data_path, composition)

# NLTE: We want our state solving operator to be NLTE.  It solves the rate
# equations of the atomic levels with the processes in this list.  To add more
# physics, add a process, for example rp.atomic.NonthermalRates() for the
# ionization by the fast electrons from radioactivity
# For this example, we want the NLTE state solving operator.  We'll include
# collisional, radiative, and nonthermal (radioactivity) rates:
nlte = rp.atomic.NLTE(atomic_data, processes=[
    rp.atomic.CollisionalRates(),              # collisions with thermal electrons
    rp.atomic.RadiativeRates(use_J_blue=True), # lines, photoionization, and recombination
    rp.atomic.NonthermalRates()
    ])

# We still need the LTE operator to get the initial state
lte = rp.atomic.LTE(atomic_data)

# We want our opacity operator to have these processes:
opacity = rp.opacity.TotalOpacity([
    rp.opacity.BoundBound_Sobolev(atomic_data, line_epsilon="collisional"), # line opacity
    rp.opacity.BoundFree(atomic_data),                            # photoionization/recombination
    rp.opacity.FreeFree(),                                        # free-free processes
    rp.opacity.ElectronScattering()])                             # Thomson scattering

# Gamma-ray opacities are calculated separately, and we will need them
gamma_opacity = rp.opacity.GammaRay()

# We want the operators for getting the energy and subsequent composition change
# from 56Ni -> 56Co -> 56Fe:
decay_energy = rp.emission.DecayEnergy()
decay_composition = rp.emission.DecayComposition()

# We'll use radiative equilibrium as our state closure:
find_T = rp.state.RadiativeEquilibrium(
    ions_and_levels=nlte, # use our NLTE operator in the solve
    opacity=opacity,     # use the opacity operator we defined
    T_min=T_min, T_max=T_max # and use this temperature range
    )

# We'll use Implicit Monte Carlo transport.  We'll use 97% of our new packets
# to sample the gamma-rays emitted from decay and 3% for the photons emitted
# by thermalized lepton energy:
packets_per_second = packets_per_day / cst.day2s
imc = rp.transport.IMC(n_packets={
    "decay_gamma": rp.transport.PacketRate(0.97 * packets_per_second),
    "decay_lepton": rp.transport.PacketRate(0.03 * packets_per_second)},
    line_resonance=True, # Treat strong lines as exact Sobolev resonances
    line_J_blue=True,    # Get the radiation that arrives at the line (radiative rates need this)
    line_downbranching=True # packets can leave at the frequency of another transition from the upper level
    )

# The sim object holds all the data that doesn't have a cell index, like
# Monte Carlo packets and the observer:
sim = rp.Sim(mesh)
sim.Attach("observer", rp.transport.Observer(spectrum, time_binning="log", t_min=t_start,
                                             t_max=t_end, dt_fraction=0.05))

# We'll dump snapshots of our model at different times to this file
snapshot = rp.output.Snapshot(os.path.join(output_dir, "snapshot.h5"))

### The actual logic loop

# Now that we've defined the mesh we're doing our operations on, alongside all
# the operators we will use, we can define the logic loop.

# Our initial model carries the composition at the time of explosion, so we
# decay it to our start time
decay_composition(mesh, t_start)

# Solve for the state:
# NLTE: We have no radiation field before the first transport step, so we start
# from the LTE state
lte(mesh)

# Get the opacities from the newly solved state:
opacity(mesh)
gamma_opacity(mesh)

# Now we have all the info we need at the start of the simulation!  We will now
# loop forwards until we hit our finish time.  I note that the NLTE change doesn't
# affect this since we're just plugging it into find_T
step = 0
# The limit of 1 s prevents one more step from the rounding error of mesh.t
while t_end - mesh.t > 1.0:
    dt = min(dt_fraction * mesh.t, t_end - mesh.t)

    snapshot(mesh)              # Write the state of the gas to the file
    decay_energy(mesh, dt)      # Get the energy emitted by radioactivity in dt
    imc(sim, dt)                # Transport the radiation and find the radiation field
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

# Take one last snapshot at the end
snapshot(mesh)

# Export our spectrum
spectrum_path = rp.output.WriteSpectrum(sim.observer, os.path.join(output_dir, "spectrum.h5"))
print(f"spectrum: {spectrum_path}")
print(f"snapshot: {snapshot.path}")
print("Done!")
