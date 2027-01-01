import os
import h5py
import numpy as np
import radpy as rp
from radpy import constants as cst

### Preamble

# Relevant dirs
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
REPOSITORY_DIR = os.path.dirname(os.path.dirname(EXAMPLE_DIR))
model_path = os.path.join(EXAMPLE_DIR, "boos_2021_model.h5")
atomic_data_path = os.path.join(REPOSITORY_DIR, "examples", "atomic_data", "atomic_cmfgen.h5")
output_dir = os.path.join(EXAMPLE_DIR, "output")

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
# sources (radioactivity).  This sets how many packets we add per time [d^-1].
# It's 10 times more than in 1D, since each viewing angle only gets a part of them:
packets_per_day = 1.0e6

# The supernova looks different from each side, so we sort the light that escapes
# by its polar angle.  This sets how many bins we use:
n_viewing_angles = 4

# Load the model with h5py.  This is a double detonation of a 0.85 Msun white
# dwarf, remapped to a spherical mesh from a model of Boos et al. 2021
# (https://doi.org/10.3847/1538-4357/ac07a2).  It has symmetry about the z axis.
with h5py.File(model_path, "r") as file:
    t_start = float(file["time"][()])
    r_borders = file["r_borders"][:]            # (n_r + 1)
    phi_borders = file["phi_borders"][:]        # (n_phi + 1), angle from the +z axis
    Z = file["Z"][:]
    A = file["A"][:]
    density_2d = file["density"][:]             # (n_r, n_phi)
    mass_fraction_2d = file["mass_fraction"][:] # (n_r, n_phi, n_isotopes)
    T_gas_start_2d = file["temperature"][:]     # (n_r, n_phi)

# RadPy keeps the cells of every mesh in one flat list.  The cell (i_r, i_phi) of
# a 2D mesh is number i_r * n_phi + i_phi in this list, so the angle changes
# fastest.  Our arrays have the axes (r, phi), and a reshape gives us this order:
density = density_2d.reshape(-1)
mass_fraction = mass_fraction_2d.reshape(-1, Z.size)
T_gas_start = T_gas_start_2d.reshape(-1)

### Now we get to the actual RadPy interface

# We set up our spectrum grid:
spectrum = rp.SpectrumGrid(nu_min=nu_min, nu_max=nu_max, n_bins=n_nu_bins, spacing="log")

# Tell RadPy what elements & isotopes we have
composition = rp.Composition(Z=Z, A=A)

# We tell RadPy that we are using a mesh of spherical shells, each of which is
# cut into rings by the polar angle:
mesh = rp.mesh.Spherical2D(r_borders,         # shell borders
                           phi_borders,       # polar angle borders
                           flow="homologous", # in homologous expansion (r = vt)
                           t=t_start          # when our initial model is
                           )

# Now we attach the spectrum and composition to our mesh
mesh.AttachSpectrum(spectrum)
mesh.AttachComposition(composition)

# put quantities on mesh
mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
mesh.gas.density = density
mesh.gas.mass_fraction = mass_fraction
mesh.gas.T_gas = T_gas_start

# Get our atomic data
atomic_data = rp.atomic.LoadAtomicData(atomic_data_path, composition)

# We want our state solving operator to be LTE
lte = rp.atomic.LTE(atomic_data)

# We want our opacity operator to have these processes:
opacity = rp.opacity.TotalOpacity([
    rp.opacity.BoundBound_Sobolev(atomic_data, line_epsilon=1.0), # line opacity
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
    ions_and_levels=lte, # use our LTE operator in the solve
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
    compact_every=16 # Drop finished packets from the kernel more often (faster here)
    )

# The sim object holds all the data that doesn't have a cell index, like
# Monte Carlo packets and the observer:
sim = rp.Sim(mesh)
sim.Attach("observer", rp.transport.Observer(spectrum, time_binning="log", t_min=t_start,
                                             t_max=t_end, dt_fraction=0.05,
                                             n_phi=n_viewing_angles,
                                             phi_binning="cos")) # bins of equal solid angle

# We'll dump snapshots of our model at different times to this file.  We have
# thousands of cells now, so we only save the fields we want:
snapshot = rp.output.Snapshot(os.path.join(output_dir, "snapshot.h5"), groups=(),
                              fields=[rp.fields.DENSITY, rp.fields.T_GAS])

### The actual logic loop

# Now that we've defined the mesh we're doing our operations on, alongside all
# the operators we will use, we can define the logic loop.

# Our model has the composition from right after the explosion, so the 56Ni
# needs to decay until the start of the run:
decay_composition(mesh, t_start)

# Solve for the state:
lte(mesh)

# Get the opacities from the newly solved state:
opacity(mesh)
gamma_opacity(mesh)

# Now we have all the info we need at the start of the simulation!  We will now
# loop forwards until we hit our finish time:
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
