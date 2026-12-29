import math
import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.transport.IMC import Kernel, Packets, EmissionTable
from radpy.transport.IMC import KleinNishina as kn
from radpy.utils import Planck as plk
from radpy.utils import Sampling
from tests.support import GraySphere, UniformPackets, SimWithPackets, OutputPath, needs_library

# Phase 3 gate 2: the static analytic tests

pytestmark = needs_library

# Energy density of a pulse that diffuses from a thin shell at the radius
# r_shell in an infinite medium, as the mean in each shell of the mesh and in
# the time range [t_low, t_high].  The radial integral of the Green function
# of the spherical diffusion equation is analytic
def _AnalyticPulseEnergyDensity(r_borders, t_low, t_high, diffusion_coefficient, r_shell,
                                E_total, volume):
    from scipy.special import erf
    nodes, weights = np.polynomial.legendre.leggauss(8)
    energy_density = np.zeros(volume.shape)
    for node, weight in zip(nodes, weights):
        t = 0.5 * (t_high + t_low) + 0.5 * (t_high - t_low) * node
        width_squared = 4.0 * diffusion_coefficient * t
        width = math.sqrt(width_squared)
        integral = (-0.5 * width_squared * (np.exp(-(r_borders - r_shell) ** 2 / width_squared)
                                            - np.exp(-(r_borders + r_shell) ** 2
                                                     / width_squared))
                    + 0.5 * r_shell * math.sqrt(math.pi * width_squared)
                    * (erf((r_borders - r_shell) / width) + erf((r_borders + r_shell) / width)))
        energy_density += (0.5 * weight * E_total / (r_shell * math.sqrt(math.pi * width_squared))
                           * np.diff(integral) / volume)
    return energy_density

# A gray pulse diffuses in a static sphere with pure scattering.  The
# radiation temperature profile agrees with the solution of the diffusion
# equation
def test_diffusing_pulse():
    n_cells, cell_width, alpha_scat = 200, 0.5, 1.0
    E_pulse, dt, n_steps, n_packets = 1.0e4, 5.0e-10, 20, 1000000
    r_shell = 4.5 * cell_width
    compare_steps = (8, 12, 16, 20)
    mesh, _ = GraySphere(n_cells=n_cells, r_outer=n_cells * cell_width, kappa_scat=alpha_scat,
                         density=1.0, T_gas=1.0e3, n_bins=40)
    packets = Packets(n_packets, device=mesh.device)
    packets.X = Sampling.IsotropicDirections(n_packets, device=mesh.device) * r_shell
    packets.D = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.nu = float(mesh.spectrum.nu[20])
    packets.E = E_pulse / n_packets
    packets.idx = 4
    packets.tau_remaining = Sampling.SampleOpticalDepth(n_packets, device=mesh.device)
    packets.t_remaining = dt
    sim = SimWithPackets(mesh, packets)
    imc = rp.transport.IMC(n_packets={})
    r_borders = mesh.geometry.r_borders.cpu().numpy()
    volume = mesh.geometry.volume.cpu().numpy()
    diffusion_coefficient = cst.c_light / (3.0 * alpha_scat)
    profiles = {}
    for step in range(1, n_steps + 1):
        imc(sim, dt)
        mesh.Advance(dt)
        if step in compare_steps:
            profiles[step] = mesh.radiation.T_rad.cpu().numpy().copy()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    r_center = 0.5 * (r_borders[1:] + r_borders[:-1])
    mean_errors = {}
    for step, color in zip(compare_steps, ("black", "crimson", "forestgreen", "royalblue")):
        t = step * dt
        analytic = _AnalyticPulseEnergyDensity(r_borders, t - dt, t, diffusion_coefficient,
                                               r_shell, E_pulse, volume)
        T_analytic = (analytic / cst.a_rad) ** 0.25
        mean_errors[step] = float(np.abs(profiles[step] - T_analytic).mean()
                                  / T_analytic.mean())
        axis.scatter(r_center, profiles[step], s=14, color=color, marker="1",
                     label=f"RadPy, t = {t:.1e} s")
        axis.plot(r_center, T_analytic, color=color, lw=1.5, label=f"analytic, t = {t:.1e} s")
    axis.set_xlim(0.0, 80.0)
    axis.set_ylim(0.0)
    axis.set_xlabel(r"Radius [cm]", fontsize=16)
    axis.set_ylabel(r"$T_\mathrm{rad}$ [K]", fontsize=16)
    axis.legend(fontsize=14)
    axis.tick_params(which="both", labelsize=14)
    figure.savefig(OutputPath("diffusing_pulse.png"), dpi=300)
    plt.close(figure)
    print(f"mean relative errors: {mean_errors}, plot: {OutputPath('diffusing_pulse.pdf')}")
    assert all(error <= 0.05 for error in mean_errors.values())

# A static gray sphere with reflecting walls comes to radiative equilibrium.
# The radiation starts in one frequency bin.  The gas absorbs it and emits a
# thermal spectrum.  A gray gas in radiative equilibrium has T_gas = T_rad, so
# the test sets the gas temperature from the radiation field after each step.
# At the end, the spectrum is the Planck function at the temperature that
# has the energy density of the radiation
def test_closed_gray_sphere_comes_to_radiative_equilibrium():
    T_equilibrium = 1.0e4
    n_cells, n_bins, n_packets = 10, 60, 600000
    mesh, opacity = GraySphere(n_cells=n_cells, kappa_abs=5.0, T_gas=3.0e3, n_bins=n_bins)
    mesh.SetBorder("r_outer", "reflect")
    grid = mesh.spectrum
    source = rp.emission.SourceSpec("initial", spectrum=grid, emission_time="start")
    mesh.DefineSource(source)
    volume = mesh.geometry.volume
    E_total = float(cst.a_rad * T_equilibrium ** 4 * volume.sum())
    mesh.source.initial_energy = cst.a_rad * T_equilibrium ** 4 * volume
    start_bin = 50
    mesh.source.initial_spectrum[:, start_bin] = 1.0
    sim = rp.Sim(mesh)
    imc = rp.transport.IMC(n_packets={"initial": n_packets})
    dt = 2.0 / cst.c_light
    for step in range(8):
        imc(sim, dt)
        mesh.Advance(dt)
        # The radiative equilibrium of a gray gas
        mesh.gas.T_gas = mesh.radiation.T_rad
        opacity(mesh)
        assert abs(sim.packets.EnergySum() / E_total - 1.0) < 1e-10
    assert float((mesh.gas.T_gas / T_equilibrium - 1.0).abs().max()) < 0.02
    # Volume mean of J_nu against the Planck function
    J_nu = (mesh.radiation.J_nu * volume[:, None]).sum(dim=0) / volume.sum()
    planck = plk.PlanckBinIntegral(grid.nu_edges, tch.tensor([T_equilibrium],
                                                            device=mesh.device,
                                                            dtype=tch.float64))[0] / grid.dnu
    strong = planck > 0.05 * planck.max()
    assert float((J_nu[strong] / planck[strong] - 1.0).abs().max()) < 0.05
    assert float(J_nu[start_bin] / planck[start_bin]) < 1.5
    # The first step has the radiation of the one bin
    assert sim.observer.n_escaped == 0

# With a Fleck factor, the gas keeps a part of the absorbed energy:
# packets + escaped + absorbed = emitted
def test_absorbed_energy_with_a_fleck_factor():
    mesh, _ = GraySphere(n_cells=20, kappa_abs=3.0, kappa_scat=1.0)
    mesh.Require(fields.FLECK_FACTOR)
    mesh.gas.fleck_factor = np.linspace(0.2, 0.9, 20)
    E_emitted = 5.0
    dt = 0.5 / cst.c_light
    sim = SimWithPackets(mesh, UniformPackets(mesh, 100000, E_emitted, 1e15, dt))
    imc = rp.transport.IMC(n_packets={})
    E_absorbed = 0.0
    for _ in range(5):
        imc(sim, dt)
        E_absorbed += float(mesh.radiation.E_absorbed.sum())
        balance = sim.packets.EnergySum() + sim.observer.E_escaped + E_absorbed
        assert abs(balance / E_emitted - 1.0) < 1e-6
    assert E_absorbed > 0.5 * E_emitted
    # With the Fleck factor 1 and no scattering, the energy of a packet
    # decreases as exp(-alpha c t)
    mesh, _ = GraySphere(n_cells=5, kappa_abs=2.0)
    mesh.SetBorder("r_outer", "reflect")
    mesh.Require(fields.FLECK_FACTOR)
    mesh.gas.fleck_factor = 1.0
    sim = SimWithPackets(mesh, UniformPackets(mesh, 20000, E_emitted, 1e15, dt))
    rp.transport.IMC(n_packets={})(sim, dt)
    assert abs(sim.packets.EnergySum() / (E_emitted * math.exp(-2.0 * 0.5)) - 1.0) < 1e-5
    assert abs(float(mesh.radiation.E_absorbed.sum()) / (E_emitted * (1 - math.exp(-1.0)))
               - 1.0) < 1e-5

# Gamma-ray packets deposit their energy and continue as optical packets
def test_gamma_ray_energy_deposit():
    mesh, _ = GraySphere(n_cells=10, kappa_scat=0.5, n_bins=30)
    mesh.AttachComposition(rp.Composition(Z=[28], A=[56]))
    mesh.gas.mass_fraction = 1.0
    mesh.gas.density = 10.0
    rp.opacity.GammaRay()(mesh)
    grid = rp.SpectrumGrid(1e19, 1e21, 10)
    source = rp.emission.SourceSpec("decay", spectrum=grid, particle="gamma",
                                    emission_time="start")
    mesh.DefineSource(source)
    E_emitted = 3.0
    mesh.source.decay_energy = E_emitted * mesh.geometry.volume / mesh.geometry.volume.sum()
    mesh.source.decay_spectrum[:, 4] = 1.0
    sim = rp.Sim(mesh)
    sim.Attach("observer", rp.transport.Observer(mesh.spectrum, keep_packets=True))
    imc = rp.transport.IMC(n_packets={"decay": 100000})
    dt = 0.5 / cst.c_light
    E_deposited = 0.0
    for _ in range(2):
        imc(sim, dt)
        E_deposited += float(mesh.radiation.E_gamma_deposited.sum())
        # The deposition rate is the deposited energy for each second and
        # each unit of volume
        assert tch.allclose(mesh.radiation.gamma_deposition_rate,
                            mesh.radiation.E_gamma_deposited / (dt * mesh.geometry.volume),
                            rtol=1e-12)
    packets = sim.packets.shards[0]
    assert int(packets.gamma.sum()) > 1000 and int((~packets.gamma).sum()) > 1000
    E_gamma_in_mesh = float(packets.E[packets.gamma].sum())
    E_optical_in_mesh = float(packets.E[~packets.gamma].sum())
    E_gamma_escaped = sum(float(escaped.E[escaped.gamma].sum())
                          for escaped in sim.observer.packets)
    E_optical_escaped = sim.observer.E_escaped - E_gamma_escaped
    total = E_gamma_in_mesh + E_optical_in_mesh + sim.observer.E_escaped
    assert abs(total / E_emitted - 1.0) < 1e-6
    # The deposited energy is the energy that is now in optical packets
    assert abs(E_deposited / (E_optical_in_mesh + E_optical_escaped) - 1.0) < 1e-6
    assert 0.2 * E_emitted < E_deposited < E_emitted
    assert E_gamma_escaped > 0.0
    # The frequency of a gamma ray can only decrease in a scattering
    assert float(packets.nu[packets.gamma].max()) <= float(grid.nu_edges[5]) * (1 + 1e-6)
    assert float(packets.nu[~packets.gamma].max()) < 1.1e16

# One Compton scattering: the direction change and the energy change of a
# gamma ray that stays a gamma ray agree with the Compton formula
def test_compton_scattering_kinematics():
    mesh, _ = GraySphere(n_cells=1, r_outer=1.0e12, kappa_scat=0.0, n_bins=10)
    mesh.Require([fields.GAMMA_COMPTON_COEFFICIENT, fields.GAMMA_PHOTOELECTRIC_COEFFICIENT])
    mesh.opacity.gamma_compton_coefficient = 1.0
    imc = rp.transport.IMC(n_packets={})
    tables = imc.BuildKernelTables(mesh, mesh.device, 1.0, EmissionTable(mesh), True)
    n_packets = 200000
    E_MeV = 1.0
    packets = Packets(n_packets, device=mesh.device)
    packets.X = Sampling.IsotropicDirections(n_packets, device=mesh.device) * 1.0e11
    D_in = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.D = D_in
    packets.nu = E_MeV * cst.MeV2erg / cst.h_planck
    packets.E = 1.0
    packets.idx = 0
    # The optical depth is small, so each packet interacts in the first substep
    packets.tau_remaining = 1e-3
    packets.t_remaining = 1.0
    packets.gamma = True
    nu_in = packets.nu.clone().to(tch.float64)
    Kernel.Substep(tables.struct, packets, n_packets, 1234, 0)
    survived = packets.gamma
    E_over_m_e = E_MeV / cst.m_e_MeV
    cos_scatter = (D_in * packets.D).sum(dim=1)[survived]
    energy_ratio = packets.nu[survived].to(tch.float64) / nu_in[survived]
    expected_ratio = 1.0 / (1.0 + E_over_m_e * (1.0 - cos_scatter))
    assert float((energy_ratio / expected_ratio - 1.0).abs().max()) < 1e-5
    # The packet energy does not change: the electron takes a part of the
    # packets and not a part of each packet
    assert float((packets.E - 1.0).abs().max()) < 1e-12
    # A packet stays a gamma ray with the probability nu_out / nu_in, so the
    # fraction of the packets that stay is the mean of that ratio in the
    # Klein-Nishina distribution of the scattering cosine
    cos_table, log_x = imc._KleinNishinaTable(mesh.device)
    uniform = tch.rand(n_packets, device=mesh.device, dtype=tch.float64)
    cos_sample = kn.SampleScatterCos(tch.full_like(uniform, E_over_m_e), uniform, cos_table,
                                     log_x)
    survival_probability = float((1.0 / (1.0 + E_over_m_e * (1.0 - cos_sample))).mean())
    assert abs(float(survived.float().mean()) - survival_probability) < 0.01
    assert abs(float(tables.E_gamma_tally.sum()) - float((~survived).sum())) < 1e-9
    assert float(packets.nu[~survived].max()) < 1.1e16

# The random number of an optical depth sample, -ln(u), can be zero.  The
# packet then gets a large optical depth that is finite, so it can interact
# again
def test_a_zero_random_number_gives_a_finite_optical_depth():
    mesh, _ = GraySphere(n_cells=1, r_outer=1.0e12, kappa_scat=1.0, n_bins=10)
    imc = rp.transport.IMC(n_packets={})
    tables = imc.BuildKernelTables(mesh, mesh.device, 1.0, EmissionTable(mesh), False)
    n_packets = 1000
    packets = Packets(n_packets, device=mesh.device)
    packets.X = Sampling.IsotropicDirections(n_packets, device=mesh.device) * 1.0e11
    packets.D = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.nu = 1.0e15
    packets.E = 1.0
    packets.idx = 0
    # The optical depth is small, so each packet interacts in the first substep
    packets.tau_remaining = 1e-3
    packets.t_remaining = 1.0
    random = tch.rand((Kernel.N_RANDOM_STREAMS, n_packets), device=mesh.device,
                      dtype=tch.float64)
    # The last stream is the random number of the optical depth sample
    random[Kernel.N_RANDOM_STREAMS - 1] = 0.0
    Kernel.Substep(tables.struct, packets, n_packets, 0, 0, supplied_random=random.contiguous())
    tch.cuda.synchronize()
    assert bool(tch.isfinite(packets.tau_remaining).all())
    assert float(packets.tau_remaining.min()) > 20.0
