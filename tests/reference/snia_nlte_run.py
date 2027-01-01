"""
Type Ia supernova in NLTE for the reference tests, with options.

The function Run is the run of examples/SN_Ia/run_nlte.py with more options:

- the line transport
- the estimate of J_blue
- the nonthermal rates
- the dielectronic recombination
- the hybrid transport

The model file is that of snia_run.py.
"""
import os
import torch as tch
import radpy as rp
from radpy import constants as cst
from tests.reference.snia_run import ReadModel

def MeanCharge(mesh):
    """(n_cells,) number of free electrons for each atom."""
    return mesh.gas.n_e / mesh.composition.NumberDensity(mesh)

def Run(model_path, atomic_data_path, output_dir, t_end=100.0 * cst.day2s, dt_fraction=0.01,
        n_bins=4000, nu_min=1.0e14, nu_max=2.0e16, packets_per_day=1.0e5,
        line_epsilon="collisional", line_resonance_tau_min=0.01, line_downbranching=True,
        line_J_blue=True, nonthermal=False, dielectronic=False, dielectronic_fits_path=None,
        T_min=100.0, T_max=1.0e8, T_change_damp=0.5, hmc=False, device=None, seed=None,
        verbose=True):
    """
    Run the supernova model with NLTE populations and write the spectrum file
    and the snapshot file.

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
    line_epsilon : float or "collisional"
        Fraction of a line interaction that is absorption.
    line_resonance_tau_min : float
        Each line with a Sobolev optical depth of this value or more is a
        resonance of the transport.
    line_downbranching : bool
        Let a packet that scatters on a line leave in a different line of
        the same upper level.
    line_J_blue : bool
        True: the transport estimates J_blue of each line, and the NLTE
        operator uses it for the rates of the lines.  False: the NLTE
        operator uses J_nu of the frequency bin of each line.
    nonthermal : bool
        Add the ionization and the excitation by fast electrons to the rate
        equations (rp.atomic.NonthermalRates).
    dielectronic : bool
        Add the dielectronic recombination to the rate equations
        (rp.atomic.DielectronicRecombination).
    dielectronic_fits_path : str, optional
        File with fits of the dielectronic recombination coefficients
        (rp.atomic.LoadDielectronicFits).  An ion without a fit has the
        constant coefficient of the process.
    T_change_damp : float
        Fraction of the temperature change of a step that the temperature
        operator applies.
    hmc : bool
        False: the IMC operator moves all packets.
        True: the HMC operator moves the packets.  It uses the DDMC operator
        where the gas is opaque and the IMC operator in all other places.
        A line whose frequency bin is in the diffusion region of a cell
        then gets J_nu of that bin as its J_blue.
    seed : int, optional
        Seed of the random numbers.

    Returns
    -------
    dict
        The objects and the files of the run, with these keys:

        - sim
        - mesh
        - nlte
        - spectrum_path
        - snapshot_path
    """
    if seed is not None:
        tch.manual_seed(seed)
    model = ReadModel(model_path)
    t_start = model["t"]

    # Mesh with its frequency grid and its composition
    mesh = rp.mesh.Spherical1D(model["r_borders"], flow="homologous", t=t_start, device=device)
    spectrum = rp.SpectrumGrid(nu_min=nu_min, nu_max=nu_max, n_bins=n_bins, spacing="log")
    composition = rp.Composition(Z=model["Z"], A=model["A"])
    mesh.AttachSpectrum(spectrum)
    mesh.AttachComposition(composition)
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
    mesh.gas.density = model["density"]
    mesh.gas.mass_fraction = model["mass_fraction"]
    mesh.gas.T_gas = model["T_gas"]

    # Populations.  The NLTE operator has one rate process for the
    # collisions with thermal electrons and one for the radiative
    # transitions.  This list is the default of the operator
    atomic_data = rp.atomic.LoadAtomicData(atomic_data_path, composition, device=mesh.device)
    lte = rp.atomic.LTE(atomic_data)
    processes = [rp.atomic.CollisionalRates(),
                 rp.atomic.RadiativeRates(use_J_blue=line_J_blue)]
    if nonthermal:
        # The process reads radiation.gamma_deposition_rate, which the
        # transport writes, and gas.lepton_deposition_rate, which the decay
        # operator writes
        processes.append(rp.atomic.NonthermalRates())
    if dielectronic:
        fits = (rp.atomic.LoadDielectronicFits(dielectronic_fits_path)
                if dielectronic_fits_path else None)
        processes.append(rp.atomic.DielectronicRecombination(fits))
    nlte = rp.atomic.NLTE(atomic_data, processes=processes)

    # The other operators
    opacity = rp.opacity.TotalOpacity([
        rp.opacity.BoundBound_Sobolev(atomic_data, line_epsilon=line_epsilon),
        rp.opacity.BoundFree(atomic_data),
        rp.opacity.FreeFree(),
        rp.opacity.ElectronScattering()])
    gamma_opacity = rp.opacity.GammaRay()
    decay = rp.emission.DecayEnergy()
    decay_composition = rp.emission.DecayComposition()
    # The temperature operator calls the populations operator with the mesh.
    # It does not know that the operator is NLTE
    find_T = rp.state.RadiativeEquilibrium(ions_and_levels=nlte, opacity=opacity, T_min=T_min,
                                           T_max=T_max, T_change_damp=T_change_damp)
    # The energy of the leptons is a few percent of the decay energy
    packets_per_second = packets_per_day / cst.day2s
    n_packets = {"decay_gamma": rp.transport.PacketRate(0.97 * packets_per_second),
                 "decay_lepton": rp.transport.PacketRate(0.03 * packets_per_second)}
    # line_J_blue makes the field radiation.J_blue.  It needs line_resonance
    imc = rp.transport.IMC(n_packets=n_packets, max_substeps=1000000, compact_every=16,
                           line_resonance=True, line_resonance_tau_min=line_resonance_tau_min,
                           line_downbranching=line_downbranching, line_J_blue=line_J_blue)
    transport = rp.transport.HMC(imc, rp.transport.DDMC()) if hmc else imc

    sim = rp.Sim(mesh)
    sim.Attach("observer", rp.transport.Observer(spectrum, time_binning="log", t_min=t_start,
                                                 t_max=t_end, dt_fraction=0.05))
    os.makedirs(output_dir, exist_ok=True)
    snapshot = rp.output.Snapshot(os.path.join(output_dir, "snapshot.h5"))

    # The model file has the composition at the time of the explosion
    decay_composition(mesh, t_start)
    # The mesh has no radiation field before the first transport step, so
    # the start populations are the LTE populations
    lte(mesh)
    opacity(mesh)
    gamma_opacity(mesh)

    step = 0
    while mesh.t < t_end * (1.0 - 1e-12):
        dt = min(dt_fraction * mesh.t, t_end - mesh.t)
        snapshot(mesh)
        decay(mesh, dt)
        # The transport writes radiation.J_nu and radiation.J_blue
        transport(sim, dt)
        decay_composition(mesh, dt)
        mesh.Advance(dt)
        # The NLTE operator starts from the populations of the last step
        find_T(mesh)
        opacity(mesh)
        gamma_opacity(mesh)
        step += 1
        if verbose and (step % 20 == 0 or mesh.t >= t_end * (1.0 - 1e-12)):
            mean_charge = MeanCharge(mesh)
            print(f"step {step:4d}  t = {mesh.t / cst.day2s:7.2f} d  "
                  f"packets = {sim.packets.n:9d}  escaped = {sim.observer.n_escaped:10d}  "
                  f"T_gas = {float(mesh.gas.T_gas.min()):9.1f} to "
                  f"{float(mesh.gas.T_gas.max()):9.1f} K  "
                  f"electrons for each atom = {float(mean_charge.min()):5.2f} to "
                  f"{float(mean_charge.max()):5.2f}  "
                  f"NLTE passes = {nlte.last_n_passes:3d}  "
                  f"cells with no solution = {nlte.last_n_failed_cells}", flush=True)
    snapshot(mesh)
    spectrum_path = rp.output.WriteSpectrum(sim.observer,
                                            os.path.join(output_dir, "spectrum.h5"))
    return dict(sim=sim, mesh=mesh, nlte=nlte, spectrum_path=spectrum_path,
                snapshot_path=snapshot.path)
