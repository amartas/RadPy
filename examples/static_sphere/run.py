"""
A static gray sphere that comes to radiative equilibrium.

A sphere with reflecting walls holds radiation that starts in one frequency
bin.  The gas absorbs the radiation and emits a thermal spectrum.  The run
needs no atomic data: the opacity is gray, and the gas temperature is the
temperature of radiative equilibrium.  At the end, the spectrum of the
radiation is the Planck function at the temperature that has the energy
density of the radiation.

Usage:
    python run.py
"""
import os
import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst

HERE = os.path.dirname(os.path.abspath(__file__))

def Run(output_dir, T_equilibrium=1.0e4, n_cells=10, n_bins=60, n_packets=600000,
        n_steps=8, device=None, verbose=True):
    """
    Returns
    -------
    dict
        The objects and the plot of the run, with these keys:

        - mesh
        - sim
        - plot_path
    """
    radius = 1.0
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, radius, n_cells + 1), device=device)
    mesh.SetBorder("r_outer", "reflect")
    mesh.AttachSpectrum(rp.SpectrumGrid(nu_min=1e13, nu_max=1e16, n_bins=n_bins))
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
    mesh.gas.density = 1.0
    mesh.gas.T_gas = 3.0e3

    opacity = rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=5.0)])
    find_T = rp.state.RadiativeEquilibrium()
    imc = rp.transport.IMC(n_packets={"initial": n_packets})

    # Radiation with the energy density a T^4 in one frequency bin
    mesh.DefineSource(rp.emission.SourceSpec("initial", spectrum=mesh.spectrum,
                                             emission_time="start"))
    mesh.source.initial_energy = cst.a_rad * T_equilibrium ** 4 * mesh.geometry.volume
    mesh.source.initial_spectrum[:, 5 * n_bins // 6] = 1.0

    sim = rp.Sim(mesh)
    opacity(mesh)
    dt = 2.0 * radius / cst.c_light
    for step in range(n_steps):
        imc(sim, dt)
        mesh.Advance(dt)
        find_T(mesh)
        opacity(mesh)
        if verbose:
            print(f"step {step + 1}: T_gas = {float(mesh.gas.T_gas.min()):.1f} to "
                  f"{float(mesh.gas.T_gas.max()):.1f} K (equilibrium {T_equilibrium:.1f} K)")

    # Plot the mean intensity against the Planck function
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    volume = mesh.geometry.volume
    J_nu = ((mesh.radiation.J_nu * volume[:, None]).sum(dim=0) / volume.sum()).cpu().numpy()
    nu = mesh.spectrum.nu.cpu().numpy()
    planck = rp.utils.Planck.Planck(
        mesh.spectrum.nu, tch.tensor([T_equilibrium], device=mesh.device,
                                     dtype=tch.float64))[0].cpu().numpy()
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, "static_sphere.pdf")
    figure, axis = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
    axis.loglog(nu, planck, color="black", label=f"Planck function at {T_equilibrium:.0f} K")
    axis.loglog(nu, J_nu, "o", ms=3, color="crimson", label="RadPy mean intensity")
    axis.set_ylim(planck.max() * 1e-6, planck.max() * 3.0)
    axis.set_xlabel("Frequency [Hz]")
    axis.set_ylabel(r"$J_\nu$ [erg s$^{-1}$ cm$^{-2}$ Hz$^{-1}$ sr$^{-1}$]")
    axis.legend()
    figure.savefig(plot_path)
    plt.close(figure)
    return dict(mesh=mesh, sim=sim, plot_path=plot_path)

if __name__ == "__main__":
    result = Run(os.path.join(HERE, "output"))
    print(f"plot: {result['plot_path']}")
