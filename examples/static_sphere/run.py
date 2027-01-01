import os
import numpy as np
import torch as tch
import matplotlib.pyplot as plt
import radpy as rp
from radpy import constants as cst


### Preamble

# A gray sphere with a mirror for its outer wall holds light that starts in one
# frequency bin.  The gas absorbs this light and emits it as thermal radiation,
# so the spectrum converges to a Planck function at T_equilibrium

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

radius = 1.0          # Radius of the sphere [cm]
n_cells = 10          # Number of shells in the sphere
n_bins = 60           # Number of frequency bins
T_gas_start = 3.0e3   # Gas temperature at the start [K]
T_equilibrium = 1.0e4 # Temperature that we expect at the end [K]
n_packets = 600000    # Number of Monte Carlo packets
n_steps = 8           # Number of time steps

### Now we get to the actual RadPy interface

# We use a static mesh of spherical shells, and the mirror keeps all light inside
mesh = rp.mesh.Spherical1D(np.linspace(0.0, radius, n_cells + 1))
mesh.SetBorder("r_outer", "reflect")

# Attach the frequency grid to our mesh
mesh.AttachSpectrum(rp.SpectrumGrid(nu_min=1.0e13, nu_max=1.0e16, n_bins=n_bins))

# Put the gas on the mesh.  A single number fills every cell
mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
mesh.gas.density = 1.0
mesh.gas.T_gas = T_gas_start

# Our operators find the opacity, the gas temperature, and the radiation field
opacity = rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=5.0)])
find_T = rp.state.RadiativeEquilibrium()
imc = rp.transport.IMC(n_packets={"initial": n_packets})

# The source gives each cell the radiation energy density a T^4 at T_equilibrium,
# but with all of it in one frequency bin.  It emits once, at the start of the
# first step
mesh.DefineSource(rp.emission.SourceSpec("initial", spectrum=mesh.spectrum,
                                         emission_time="start"))
mesh.source.initial_energy = cst.a_rad * T_equilibrium ** 4 * mesh.geometry.volume
mesh.source.initial_spectrum[:, 5 * n_bins // 6] = 1.0

### The actual logic loop

# The sim holds the packets and the first step needs an opacity
sim = rp.Sim(mesh)
opacity(mesh)

# Each step is the time that light takes to cross the sphere
dt = 2.0 * radius / cst.c_light
for step in range(n_steps):
    imc(sim, dt)     # Move the packets and find the radiation field
    mesh.Advance(dt) # Move the clock forward
    find_T(mesh)     # Find the new gas temperature
    opacity(mesh)    # Find the opacity and emissivity for the next step
    print(f"step {step + 1}: T_gas = {float(mesh.gas.T_gas.min()):.1f} to "
          f"{float(mesh.gas.T_gas.max()):.1f} K")

### Compare the spectrum with the Planck function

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

os.makedirs(output_dir, exist_ok=True)
plot_path = os.path.join(output_dir, "static_sphere.pdf")
figure.savefig(plot_path)
print(f"plot: {plot_path}")
