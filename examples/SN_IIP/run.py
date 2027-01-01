import os
import numpy as np
import radpy as rp
from radpy import constants as cst


### Preamble

# Our model is a red supergiant 20 days after shock breakout.  The progenitor
# was built by MESA and the explosion with Stella.  The radiation that the
# shock leaves in the hydrogen envelope powers the light curve's plateau.  Once
# the hydrogen has recombined, the radioactive recay of 56Co dominates.

# Relevant dirs
EXAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(EXAMPLE_DIR, "stella",
                          "mesa.day020_post_Lbol_max_100in250out_r1.00e14.data")
atomic_data_path = os.path.join(os.path.dirname(EXAMPLE_DIR), "atomic_data", "atomic_cmfgen.h5")
output_dir = os.path.join(EXAMPLE_DIR, "output")

# Stella counts time from the shock breakout.  Our model is at 20 days (the first
# line of the table has this number), and we stop at 170 days (in seconds)
t_start_since_breakout = 20.0 * cst.day2s
t_end_since_breakout = 170.0 * cst.day2s

# Length of a timestep [s].  The temperature solve uses the opacity of the step
# before, and the opacity of a cell drops sharply when its hydrogen recombines.
# With steps of a full day, these cells flip between ionized and neutral
dt_max = 0.1 * cst.day2s

# Upper and lower bounds on the frequency grid [Hz]
nu_min = 1.0e14
nu_max = 2.0e16
n_nu_bins = 60 # Enough for a light curve, but line profiles need a few thousand

# Temperature range for our model [K]
T_min = 100.0
T_max = 1.0e6

# We use Monte Carlo transport.  The radiation that the shock left behind gets all
# of its packets at the start:
n_initial_packets = 1000000

# We also add new packets each timestep from energy sources (radioactivity).  This
# sets how many packets we add per time [d^-1]:
packets_per_day = 1.0e5

# Load the model.  Each row of the Stella table is one shell of the ejecta
table = np.loadtxt(model_path, skiprows=6)
shell_mass = table[:, 1]                     # [g]
r_outer = table[:, 3]                        # Outer radius [cm] (the header says "center")
velocity = table[:, 4]                       # [cm/s], at the radius r_velocity
density = table[:, 5]                        # [g/cm^3]
radiation_energy_density = 3.0 * table[:, 6] # 3 times the radiation pressure [erg/cm^3]
T_gas_start = table[:, 7]                    # [K]
T_rad_start = table[:, 8]                    # [K]
r_velocity = table[:, 12]                    # [cm]
mass_fraction = table[:, 13:34]              # One column for each isotope in Z and A
Z = np.array([1, 2, 2, 6, 7, 8, 10, 11, 12, 14, 16, 18, 20, 22, 24, 24, 26, 26, 26, 27, 28])
A = np.array([1, 3, 4, 12, 14, 16, 20, 23, 24, 28, 32, 36, 40, 44, 48, 60, 52, 54, 56, 56, 56])

# We leave out the isotopes that the model doesn't have, except for 56Co.  There's
# none of it in the table, but our 56Ni decays to it
in_model = mass_fraction.any(axis=0) | ((Z == 27) & (A == 56))
Z = Z[in_model]
A = A[in_model]
mass_fraction = mass_fraction[:, in_model]

# The table has no inner radius for the first shell, but the mass and density of
# the shell give us its volume.  Inside of this radius is the neutron star
r_0 = np.cbrt(r_outer[0] ** 3 - 3.0 * shell_mass[0] / (4.0 * np.pi * density[0]))
r_borders = np.concatenate(([r_0], r_outer))

# Our mesh expands with v = (r - r_0) / t, so we need the t that fits the model.
# This isn't 20 days, because the shock took more than a day to reach the surface
# of the star.  We use the t that gives our ejecta the kinetic energy of Stella's:
t_start = np.sqrt((shell_mass * (r_velocity - r_0) ** 2).sum()
                  / (shell_mass * velocity ** 2).sum())
t_breakout = t_start - t_start_since_breakout
t_end = t_breakout + t_end_since_breakout

### Now we get to the actual RadPy interface

# We set up our spectrum grid:
spectrum = rp.SpectrumGrid(nu_min=nu_min, nu_max=nu_max, n_bins=n_nu_bins, spacing="log")

# Tell RadPy what elements & isotopes we have
composition = rp.Composition(Z=Z, A=A)

# We tell RadPy that we are using a mesh of spherical shells.  The innermost
# border is at r_0, and it reflects the packets that hit it:
mesh = rp.mesh.Spherical1D(r_borders,         # cell borders
                           flow="homologous", # in homologous expansion
                           t=t_start,         # when our initial model is
                           r_0=r_0            # where the expansion starts (v = 0)
                           )

# Now we attach the spectrum and composition to our mesh
mesh.AttachSpectrum(spectrum)
mesh.AttachComposition(composition)

# Put quantities on the mesh:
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
gamma_opacity = rp.opacity.GammaRay()

# We want an operator for the radiation that is already in the ejecta at the start
initial_radiation = rp.emission.InitialRadiation()

# We want the operators for getting the energy and subsequent composition change
# from 56Ni -> 56Co -> 56Fe:
decay_energy = rp.emission.DecayEnergy()
decay_composition = rp.emission.DecayComposition()

# We'll use radiative equilibrium as our state closure:
find_T = rp.state.RadiativeEquilibrium(
    ions_and_levels=lte,     # use our LTE operator in the solve
    opacity=opacity,         # use the opacity operator we defined
    T_min=T_min, T_max=T_max # and use this temperature range
    )

# The envelope is opaque for months, and following each packet through it would be
# very slow.  We'll use Hybrid Monte Carlo (HMC) transport, which needs two other
# transport operators
packets_per_second = packets_per_day / cst.day2s
imc = rp.transport.IMC(n_packets={
    "initial": n_initial_packets,
    "decay_gamma": rp.transport.PacketRate(0.97 * packets_per_second),
    "decay_lepton": rp.transport.PacketRate(0.03 * packets_per_second)},
    max_substeps=1000000, # Let packets in the opaque gas finish their timestep
    compact_every=16      # Drop finished packets from the kernel more often (faster here)
    )

# DDMC transport operator (diffusive half of HMC)
ddmc = rp.transport.DDMC(tau_lump=7.0)

# Now we put them together.  HMC picks the method for each frequency bin of each
# cell from its optical depth:
hmc = rp.transport.HMC(imc, ddmc,
                       tau_ddmc=8.0,    # use DDMC at this optical depth or more
                       tau_spatial=16.0 # but only hand over IMC packets at this one or more
                       )

# Our light curve has one point per day:
sim = rp.Sim(mesh)
sim.Attach("observer", rp.transport.Observer(spectrum, time_binning="linear", t_min=t_start,
                                             t_max=t_end, dt_bin=1.0 * cst.day2s))

# We'll dump snapshots of our model at different times to this file, with only the
# fields in this list
snapshot = rp.output.Snapshot(os.path.join(output_dir, "snapshot.h5"), groups=(),
                              fields=[rp.fields.DENSITY, rp.fields.T_GAS, rp.fields.N_E,
                                      rp.fields.T_RAD])

### The actual logic loop

# Stella's table has the 56Ni from the time of the explosion, so we decay it to
# the start of our run:
decay_composition(mesh, t_start)

# Solve for the state:
lte(mesh)

# Get the opacities from the newly solved state:
opacity(mesh)
gamma_opacity(mesh)

# Put the radiation from Stella in the ejecta
initial_radiation(mesh, energy_density=radiation_energy_density, T_rad=T_rad_start)

# Now we have all the info we need at the start of the simulation!  We will now
# loop forwards until we hit our finish time:
step = 0
# The limit of 1 s prevents one more step from the rounding error of mesh.t
while t_end - mesh.t > 1.0:
    dt = min(dt_max, t_end - mesh.t)

    if step % 10 == 0:
        snapshot(mesh)          # Write the state of the gas to the file (once per day)
    decay_energy(mesh, dt)      # Get the energy emitted by radioactivity in dt
    hmc(sim, dt)                # Transport the radiation and find the radiation field
    decay_composition(mesh, dt) # Update the composition
    mesh.Advance(dt)            # Expand the mesh
    find_T(mesh)                # Find the new gas temperature
    opacity(mesh)               # Find the opacities for the next step
    gamma_opacity(mesh)

    step += 1
    if step % 50 == 0:
        print(f"step {step:4d}  "
              f"t = {(mesh.t - t_breakout) / cst.day2s:6.2f} d since breakout  "
              f"packets = {sim.packets.n:8d}  "
              f"cells with diffusion = {sim.stats['n_diffusion_cells']:4d}  "
              f"T_gas = {float(mesh.gas.T_gas.min()):7.1f} to "
              f"{float(mesh.gas.T_gas.max()):8.1f} K")

# Take one last snapshot at the end
snapshot(mesh)

# Export our spectrum
spectrum_path = rp.output.WriteSpectrum(sim.observer, os.path.join(output_dir, "spectrum.h5"))
print(f"spectrum: {spectrum_path}")
print(f"snapshot: {snapshot.path}")
print("Done!")
