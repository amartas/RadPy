"""
Type Ia supernova in LTE with radioactive decay and Monte Carlo transport.

The script reads a model file with spherical shells in homologous expansion,
and computes spectra and the temperature of the ejecta as the 56Ni decays.
The time loop in Run is the full run: each line is one operator.

Usage:
    python run.py --model model.h5 --atomic-data atomic.h5
    python run.py --model model.h5 --atomic-data atomic.h5 --ideal-gas
    python run.py --model model.h5 --atomic-data atomic.h5 --line-epsilon collisional \
        --line-resonance --line-downbranching
    python run.py --model model.h5 --atomic-data atomic.h5 --hmc --tau-ddmc 20 --tau-spatial 40

The model file is an HDF5 file with these datasets:

- time [s]
- r_0 and r_out (shell radii [cm])
- ndens (number density [cm^-3])
- Z and A (the isotopes)
- composition (number fraction of each isotope at the time of the explosion)
- temperature [K]
"""
import argparse
import os
import h5py
import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst

HERE = os.path.dirname(os.path.abspath(__file__))

def ReadModel(path):
    """
    Read a model file.

    Returns
    -------
    dict
        The data of the model, with these keys:

        - t
        - r_borders
        - Z
        - A
        - density [g cm^-3]
        - mass_fraction (cells, isotopes)
        - T_gas
    """
    with h5py.File(path, "r") as file:
        t = float(file["time"][()])
        r_borders = np.concatenate(([float(file["r_0"][()])], file["r_out"][:]))
        Z = file["Z"][:].astype(np.int64)
        A = file["A"][:].astype(np.int64)
        number_fraction = file["composition"][:].astype(np.float64)
        number_density = file["ndens"][:].astype(np.float64)
        T_gas = file["temperature"][:].astype(np.float64)
    # The mass of an atom is A atomic mass units (the binding energy is small)
    atom_mass = A * cst.amu2g
    mean_mass = (number_fraction * atom_mass[None, :]).sum(axis=1)
    return dict(t=t, r_borders=r_borders, Z=Z, A=A, density=number_density * mean_mass,
                mass_fraction=number_fraction * atom_mass[None, :] / mean_mass[:, None],
                T_gas=T_gas)

def Run(model_path, atomic_data_path, output_dir, t_end=100.0 * cst.day2s, dt_fraction=0.01,
        n_bins=4000, nu_min=1.0e14, nu_max=2.0e16, packets_per_day=1.0e5,
        thermal_packets_per_step=20000, line_epsilon=1.0, line_resonance=False,
        line_resonance_tau_min=0.01, line_downbranching=False, T_min=100.0, T_max=1.0e8,
        T_change_damp=1.0, ideal_gas=False, mesh_class="1D", n_phi=8, n_theta=4, hmc=False,
        tau_ddmc=5.0, tau_spatial=10.0, device=None, seed=None, verbose=True):
    """
    Run the supernova model and write the spectrum file and the snapshot file.

    Parameters
    ----------
    model_path, atomic_data_path : str
    output_dir : str
        Directory of the output files spectrum.h5 and snapshot.h5.
    t_end : float
        End time of the run [s].
    dt_fraction : float
        Each time step has the length dt_fraction * t.
    n_bins : int
        Number of bins of the frequency grid.
    nu_min, nu_max : float
        Range of the frequency grid [Hz].
    packets_per_day : float
        Number of packets of the radioactive decay for each day.
    thermal_packets_per_step : int
        Number of packets of the thermal emission of the gas for each step
        (only with ideal_gas).
    line_epsilon : float or "collisional"
        Fraction of a line interaction that is absorption.
    line_resonance : bool
        Make each line with a Sobolev optical depth of line_resonance_tau_min
        or more a resonance of the transport.  If False, all lines are in
        the opacity of their frequency bin.
    line_resonance_tau_min : float
    line_downbranching : bool
        Let a packet that scatters on a line leave in a different line of
        the same upper level.  This has an effect only with line_epsilon
        below 1.
    T_change_damp : float
        Fraction of the temperature change of a step that the temperature
        operator applies.  With 1.0 and radiative equilibrium, the
        temperature of many cells goes up and down in alternate steps at
        late times.  The value 0.5 removes this.
    ideal_gas : bool
        False: the gas has the temperature of radiative equilibrium.
        True: the gas has a heat capacity (IdealGas and ThermalEmission).
    mesh_class : str
        One of these names:

        - "1D" for Spherical1D
        - "2D" for Spherical2D with n_phi polar bins
        - "3D" for Spherical3D with n_phi polar bins and n_theta azimuth bins
    hmc : bool
        False: the IMC operator moves all packets.
        True: the HMC operator moves the packets.  It uses the DDMC operator
        where the gas is opaque and the IMC operator in all other places.
        The HMC operator needs the mesh class "1D".
    tau_ddmc : float
        The HMC operator puts a comoving bin of a cell in the diffusion
        region if the optical depth of the cell in the bin is this value or
        more.
    tau_spatial : float
        A packet that comes to the diffusion region from a different cell
        goes into the region if the optical depth of the cell in the bin is
        this value or more.  If it is less, the packet stays with the IMC
        operator.
    seed : int, optional
        Seed of the random numbers.

    Returns
    -------
    dict
        The objects and the files of the run, with these keys:

        - sim
        - mesh
        - spectrum_path
        - snapshot_path
    """
    if seed is not None:
        tch.manual_seed(seed)
    model = ReadModel(model_path)
    t_start = model["t"]
    n_shells = model["density"].size

    # Mesh with its frequency grid and its composition
    if mesh_class == "3D":
        mesh = rp.mesh.Spherical3D(model["r_borders"], np.linspace(0.0, np.pi, n_phi + 1),
                                   np.linspace(0.0, 2.0 * np.pi, n_theta + 1),
                                   flow="homologous", t=t_start, device=device)
        # Each shell has the same state in all of its polar and azimuth bins
        cell_shell = np.repeat(np.arange(n_shells), n_phi * n_theta)
    elif mesh_class == "2D":
        mesh = rp.mesh.Spherical2D(model["r_borders"], np.linspace(0.0, np.pi, n_phi + 1),
                                   flow="homologous", t=t_start, device=device)
        # Each shell has the same state in all of its polar bins
        cell_shell = np.repeat(np.arange(n_shells), n_phi)
    else:
        mesh = rp.mesh.Spherical1D(model["r_borders"], flow="homologous", t=t_start,
                                   device=device)
        cell_shell = np.arange(n_shells)
    spectrum = rp.SpectrumGrid(nu_min=nu_min, nu_max=nu_max, n_bins=n_bins, spacing="log")
    composition = rp.Composition(Z=model["Z"], A=model["A"])
    mesh.AttachSpectrum(spectrum)
    mesh.AttachComposition(composition)
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
    mesh.gas.density = model["density"][cell_shell]
    mesh.gas.mass_fraction = model["mass_fraction"][cell_shell]
    mesh.gas.T_gas = model["T_gas"][cell_shell]

    # Operators
    atomic_data = rp.atomic.LoadAtomicData(atomic_data_path, composition, device=mesh.device)
    lte = rp.atomic.LTE(atomic_data)
    opacity = rp.opacity.TotalOpacity([
        rp.opacity.BoundBound_Sobolev(atomic_data, line_epsilon=line_epsilon),
        rp.opacity.BoundFree(atomic_data),
        rp.opacity.FreeFree(),
        rp.opacity.ElectronScattering()])
    gamma_opacity = rp.opacity.GammaRay()
    decay = rp.emission.DecayEnergy()
    decay_composition = rp.emission.DecayComposition()
    # The energy of the leptons is a few percent of the decay energy
    packets_per_second = packets_per_day / cst.day2s
    n_packets = {"decay_gamma": rp.transport.PacketRate(0.97 * packets_per_second),
                 "decay_lepton": rp.transport.PacketRate(0.03 * packets_per_second)}
    if ideal_gas:
        find_T = rp.state.IdealGas(lte, opacity, atomic_data, T_min=T_min, T_max=T_max,
                                   T_change_damp=T_change_damp)
        thermal_emission = rp.emission.ThermalEmission()
        n_packets["gas_thermal"] = int(thermal_packets_per_step)
    else:
        find_T = rp.state.RadiativeEquilibrium(ions_and_levels=lte, opacity=opacity,
                                               T_min=T_min, T_max=T_max,
                                               T_change_damp=T_change_damp)
    imc = rp.transport.IMC(n_packets=n_packets, max_substeps=1000000, compact_every=16,
                           line_resonance=line_resonance,
                           line_resonance_tau_min=line_resonance_tau_min,
                           line_downbranching=line_downbranching)
    if hmc:
        transport = rp.transport.HMC(imc, rp.transport.DDMC(), tau_ddmc=tau_ddmc,
                                     tau_spatial=tau_spatial)
    else:
        transport = imc

    sim = rp.Sim(mesh)
    sim.Attach("observer", rp.transport.Observer(spectrum, time_binning="log", t_min=t_start,
                                                 t_max=t_end, dt_fraction=0.05))
    os.makedirs(output_dir, exist_ok=True)
    snapshot = rp.output.Snapshot(os.path.join(output_dir, "snapshot.h5"))

    # The model file has the composition at the time of the explosion
    decay_composition(mesh, t_start)
    if not ideal_gas:
        lte(mesh)
        opacity(mesh)
        gamma_opacity(mesh)

    step = 0
    while mesh.t < t_end * (1.0 - 1e-12):
        dt = min(dt_fraction * mesh.t, t_end - mesh.t)
        if ideal_gas:
            # The energy balance of the last step gives the temperature, and
            # the length of this step gives the Fleck factor
            find_T(mesh, dt)
            gamma_opacity(mesh)
            thermal_emission(mesh, dt)
        snapshot(mesh)
        decay(mesh, dt)
        transport(sim, dt)
        decay_composition(mesh, dt)
        mesh.Advance(dt)
        if not ideal_gas:
            find_T(mesh)
            opacity(mesh)
            gamma_opacity(mesh)
        step += 1
        if verbose and (step % 20 == 0 or mesh.t >= t_end * (1.0 - 1e-12)):
            print(f"step {step:4d}  t = {mesh.t / cst.day2s:7.2f} d  "
                  f"packets = {sim.packets.n:9d}  escaped = {sim.observer.n_escaped:10d}  "
                  f"T_gas = {float(mesh.gas.T_gas.min()):9.1f} to "
                  f"{float(mesh.gas.T_gas.max()):9.1f} K", flush=True)
    if ideal_gas:
        find_T(mesh, 0.0)
    snapshot(mesh)
    spectrum_path = rp.output.WriteSpectrum(sim.observer,
                                            os.path.join(output_dir, "spectrum.h5"))
    return dict(sim=sim, mesh=mesh, spectrum_path=spectrum_path, snapshot_path=snapshot.path)

def Main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="model file (HDF5)")
    parser.add_argument("--atomic-data", required=True, help="atomic database (HDF5)")
    parser.add_argument("--output-dir", default=os.path.join(HERE, "output"))
    parser.add_argument("--t-end-days", type=float, default=100.0)
    parser.add_argument("--packets-per-day", type=float, default=1.0e5)
    parser.add_argument("--ideal-gas", action="store_true",
                        help="give the gas a heat capacity")
    parser.add_argument("--line-epsilon", default="1.0",
                        help="fraction of a line interaction that is absorption: a "
                             "number, or 'collisional'")
    parser.add_argument("--line-resonance", action="store_true",
                        help="make each strong line a resonance of the transport")
    parser.add_argument("--line-resonance-tau-min", type=float, default=0.01,
                        help="Sobolev optical depth from which a line is a resonance")
    parser.add_argument("--line-downbranching", action="store_true",
                        help="let a packet that scatters on a line leave in a different "
                             "line of the same upper level")
    parser.add_argument("--mesh", choices=("1D", "2D", "3D"), default="1D")
    parser.add_argument("--n-phi", type=int, default=8,
                        help="polar bins of the 2D and 3D meshes")
    parser.add_argument("--n-theta", type=int, default=4,
                        help="azimuth bins of the 3D mesh")
    parser.add_argument("--hmc", action="store_true",
                        help="move the packets with the HMC operator: DDMC where the gas "
                             "is opaque, and IMC in all other places")
    parser.add_argument("--tau-ddmc", type=float, default=5.0,
                        help="optical depth of a cell in a bin from which the HMC operator "
                             "puts the bin of the cell in the diffusion region")
    parser.add_argument("--tau-spatial", type=float, default=10.0,
                        help="optical depth of a cell in a bin from which a packet from a "
                             "different cell goes into the diffusion region")
    parser.add_argument("--seed", type=int, default=None)
    arguments = parser.parse_args()
    line_epsilon = (arguments.line_epsilon if arguments.line_epsilon == "collisional"
                    else float(arguments.line_epsilon))
    result = Run(arguments.model, arguments.atomic_data, arguments.output_dir,
                 t_end=arguments.t_end_days * cst.day2s,
                 packets_per_day=arguments.packets_per_day, line_epsilon=line_epsilon,
                 line_resonance=arguments.line_resonance,
                 line_resonance_tau_min=arguments.line_resonance_tau_min,
                 line_downbranching=arguments.line_downbranching,
                 ideal_gas=arguments.ideal_gas,
                 mesh_class=arguments.mesh, n_phi=arguments.n_phi,
                 n_theta=arguments.n_theta, hmc=arguments.hmc, tau_ddmc=arguments.tau_ddmc,
                 tau_spatial=arguments.tau_spatial, seed=arguments.seed)
    print(f"spectrum: {result['spectrum_path']}")
    print(f"snapshot: {result['snapshot_path']}")

if __name__ == "__main__":
    Main()
