import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.transport import Packets, tracking
from radpy.transport.DDMC import Kernel
from radpy.utils import Planck as plk
from radpy.utils import Sampling
from tests.support import (GraySphere, UniformPackets, ShellPackets, SimWithPackets, OutputPath,
                           AnalyticPulseEnergyDensity, needs_library)

# The DDMC operator alone: analytic tests, the census, the energy, and the
# borders

pytestmark = needs_library

DAY = 86400.0

def _RadiationEnergy(mesh):
    """(n_cells,) energy of the radiation in each cell from radiation.J_nu [erg]."""
    energy_density = (4.0 * math.pi / cst.c_light) * (
        mesh.radiation.J_nu * mesh.spectrum.dnu[None, :]).sum(dim=1)
    return energy_density * mesh.geometry.volume

# A gray pulse diffuses in a static sphere with pure scattering and 2000
# mean free paths in each cell.  The radiation temperature profile agrees
# with the solution of the diffusion equation, and the energy stays on the
# mesh
def test_diffusing_pulse():
    n_cells, cell_width, alpha_scat = 150, 2.0, 1.0e3
    E_pulse, dt, n_steps, n_packets = 1.0e3, 1.0e-6, 200, 1000000
    r_shell = 2.5 * cell_width
    compare_steps = (25, 50, 75, 100)
    mesh, _ = GraySphere(n_cells=n_cells, r_outer=n_cells * cell_width, kappa_scat=alpha_scat,
                         density=1.0, T_gas=1.0e3, n_bins=100)
    sim = SimWithPackets(mesh, ShellPackets(mesh, n_packets, r_shell, E_pulse,
                                            float(mesh.spectrum.nu[50]), dt))
    ddmc = rp.transport.DDMC()
    r_borders = mesh.geometry.r_borders.cpu().numpy()
    volume = mesh.geometry.volume.cpu().numpy()
    diffusion_coefficient = cst.c_light / (3.0 * alpha_scat)
    profiles, E_mesh = {}, []
    for step in range(1, n_steps + 1):
        ddmc(sim, dt)
        E_mesh.append(float(_RadiationEnergy(mesh).sum()))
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
        analytic = AnalyticPulseEnergyDensity(r_borders, t - dt, t, diffusion_coefficient,
                                              r_shell, E_pulse, volume)
        T_analytic = (analytic / cst.a_rad) ** 0.25
        mean_errors[step] = float(np.abs(profiles[step] - T_analytic).mean()
                                  / T_analytic.mean())
        axis.scatter(r_center, profiles[step], s=14, color=color, marker="1",
                     label=f"RadPy, t = {t:.1e} s")
        axis.plot(r_center, T_analytic, color=color, lw=1.5, label=f"analytic, t = {t:.1e} s")
    axis.set_xlim(0.0, n_cells * cell_width)
    axis.set_ylim(0.0)
    axis.set_xlabel(r"Radius [cm]", fontsize=16)
    axis.set_ylabel(r"$T_\mathrm{rad}$ [K]", fontsize=16)
    axis.legend(fontsize=14)
    axis.tick_params(which="both", labelsize=14)
    figure.savefig(OutputPath("ddmc_diffusing_pulse.png"), dpi=300)
    plt.close(figure)
    energy_error = float(np.abs(np.array(E_mesh) / E_pulse - 1.0).max())
    print(f"mean relative errors: {mean_errors}, largest energy error: {energy_error:.2e}, "
          f"plot: {OutputPath('ddmc_diffusing_pulse.png')}")
    assert all(error <= 0.03 for error in mean_errors.values())
    assert energy_error <= 0.03

# The J_nu tally against the tally of E * path * absorption.  The mesh has a
# block of bins with strong absorption, which is a lump.  For each cell, the
# sum of alpha_abs * J_nu tally across the bins is the second tally.  This
# checks the division of the lump tally between the bins of the lump
def test_J_nu_tally_agrees_with_the_absorption_tally():
    n_cells, n_bins, n_packets = 8, 200, 5000
    t, dt = 1.0e6, DAY
    mesh = rp.mesh.Spherical1D(np.linspace(1.0e7, 2.0e8, n_cells + 1) * t, flow="homologous",
                               t=t)
    spectrum = rp.SpectrumGrid(1.0e14, 2.0e15, n_bins)
    mesh.AttachSpectrum(spectrum)
    mesh.Require([fields.T_GAS, fields.ALPHA_ABS, fields.ALPHA_SCAT, fields.EMISSIVITY])
    mesh.gas.T_gas = 8.0e3
    alpha_abs = np.full((n_cells, n_bins), 1.0e-14)
    alpha_scat = np.full((n_cells, n_bins), 1.0e-14)
    alpha_abs[:, 50:100] = 1.0e-13
    alpha_abs[:, 70:75] = 5.0e-11
    alpha_scat[:, 50:100] += 2.0e-13
    mesh.opacity.alpha_abs = alpha_abs
    mesh.opacity.alpha_scat = alpha_scat
    mesh.opacity.emissivity = mesh.opacity.alpha_abs * plk.Planck(spectrum.nu, mesh.gas.T_gas)
    width = (mesh.geometry.r_outer - mesh.geometry.r_inner)[:, None]
    region = (mesh.opacity.alpha_abs + mesh.opacity.alpha_scat) * width >= 3.0

    packets = Packets(n_packets, device=mesh.device)
    cells = tch.arange(n_packets, device=mesh.device) % n_cells
    packets.X[:, 0] = mesh.geometry.r_center[cells]
    packets.D = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.nu = spectrum.SampleInBin(
        tch.randint(50, 100, (n_packets,), device=mesh.device),
        tch.rand(n_packets, device=mesh.device, dtype=tch.float64))
    packets.E = 1.0e30
    packets.idx = cells
    sim = SimWithPackets(mesh, packets)
    ddmc = rp.transport.DDMC(tau_lump=0.1, max_substeps=20000)
    step = ddmc.BeginStep(sim, dt)
    tables = ddmc.BuildTables(mesh, step, region=region, path_absorbed_tally=True)
    assert float(tables[0].region_tables.in_lump.double().mean()) > 0.2
    admitted = ddmc.Split(step, tables)
    assert admitted[0].n > 0.9 * n_packets
    _, _, counters = ddmc.Pass(sim, step, tables, admitted)
    from_J_nu = (mesh.opacity.alpha_abs * step.tallies[0].J_nu).sum(dim=1)
    direct = tables[0].E_path_absorbed_tally
    assert bool((direct > 0.0).all())
    relative_difference = float(((from_J_nu - direct).abs() / direct).max())
    print(f"largest relative difference: {relative_difference:.2e}, counters: {counters}")
    assert relative_difference < 1e-3

# A homologous sphere with pure scattering holds a pulse of radiation.  The
# expansion of the gas does work on the radiation, so the energy of the
# radiation decreases as 1 / t and its temperature as 1 / t
def test_expansion_of_trapped_radiation():
    t_start, t_end, dt_fraction = 20.0 * DAY, 80.0 * DAY, 0.03
    n_cells, velocity_outer, velocity_pulse = 100, 1.0e9, 0.5e9
    T_start, alpha_scat, n_packets = 1.0e4, 2.0e-11, 30000
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, velocity_outer * t_start, n_cells + 1),
                               flow="homologous", t=t_start)
    mesh.AttachSpectrum(rp.SpectrumGrid(1.0e13, 1.0e16, 100))
    mesh.Require([fields.T_GAS, fields.ALPHA_ABS, fields.ALPHA_SCAT, fields.EMISSIVITY])
    mesh.gas.T_gas = T_start
    mesh.opacity.alpha_scat = alpha_scat
    velocity_center = mesh.geometry.r_center / t_start
    in_pulse = velocity_center < velocity_pulse
    rp.emission.InitialRadiation()(
        mesh, energy_density=tch.where(in_pulse, cst.a_rad * T_start ** 4, 0.0), T_rad=T_start)
    E_start = float(mesh.source.initial_energy.sum())
    compare_cells = (velocity_center > 0.1 * velocity_pulse) & (
        velocity_center < 0.7 * velocity_pulse)
    sim = rp.Sim(mesh)
    ddmc = rp.transport.DDMC(n_packets={"initial": n_packets})
    times, E_radiation, T_radiation = [], [], []
    while mesh.t < t_end - 1.0:
        dt = min(dt_fraction * mesh.t, t_end - mesh.t)
        ddmc(sim, dt)
        # The estimators are means of the time step
        times.append(mesh.t + 0.5 * dt)
        E_radiation.append(float(_RadiationEnergy(mesh).sum()))
        T_radiation.append(float(mesh.radiation.T_rad[compare_cells].mean()))
        mesh.Advance(dt)
    times, E_radiation, T_radiation = (np.array(values) for values in
                                       (times, E_radiation, T_radiation))
    slope = float(np.polyfit(np.log(times), np.log(E_radiation), 1)[0])
    T_analytic = T_start * t_start / times
    temperature_error = float(np.mean(np.abs(T_radiation - T_analytic) / T_analytic))
    escaped_fraction = sim.observer.E_escaped / E_start
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, values, analytic, label in (
            ("energy", E_radiation, E_start * t_start / times, r"Radiation energy [erg]"),
            ("temperature", T_radiation, T_analytic, r"$T_\mathrm{rad}$ [K]")):
        figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
        axis.loglog(times / DAY, analytic, color="black", lw=1.5, label=r"analytic, $1 / t$")
        axis.loglog(times / DAY, values, color="crimson", lw=0.0, marker="o", ms=3,
                    label="RadPy")
        axis.set_xlabel(r"Time [days]", fontsize=16)
        axis.set_ylabel(label, fontsize=16)
        axis.legend(fontsize=14)
        axis.tick_params(which="both", labelsize=14)
        figure.savefig(OutputPath(f"ddmc_expansion_{name}.png"), dpi=300)
        plt.close(figure)
    print(f"slope of the energy: {slope:+.3f}, temperature error: {temperature_error:.4f}, "
          f"escaped fraction: {escaped_fraction:.4f}, "
          f"plots: {OutputPath('ddmc_expansion_energy.png')}, "
          f"{OutputPath('ddmc_expansion_temperature.png')}")
    assert -1.30 <= slope <= -0.80
    assert temperature_error <= 0.10
    assert escaped_fraction <= 0.05

def _CellRadius(mesh, cells, volume_fraction):
    """Radius at a fraction of the volume of each cell, from the inner border."""
    r_inner_cubed = mesh.geometry.r_inner[cells] ** 3
    r_outer_cubed = mesh.geometry.r_outer[cells] ** 3
    return (r_inner_cubed + volume_fraction * (r_outer_cubed - r_inner_cubed)) ** (1.0 / 3.0)

# On a homologous mesh, the census moves each packet with the flow through
# dt.  After mesh.Advance(dt), each packet is in its stored cell, and the
# entry of the next step gives back its comoving frequency and energy
@pytest.mark.parametrize("relativity", [True, False])
def test_census_on_a_homologous_mesh(relativity):
    t, dt, n_packets = 10.0 * DAY, 0.3 * DAY, 20000
    mesh, _ = GraySphere(n_cells=20, r_outer=1.0e9 * t, kappa_scat=1.0e-10, flow="homologous",
                         t=t)
    sim = SimWithPackets(mesh, UniformPackets(mesh, n_packets, 1.0, 1.0e15, dt))
    ddmc = rp.transport.DDMC(relativity=relativity)
    tracker = tracking.TrackerFor(mesh)
    step = ddmc.BeginStep(sim, dt)
    tables = ddmc.BuildTables(mesh, step)
    moved = step.packets.shards[0]
    cells = moved.idx.clone().long()
    E_lab = moved.E.clone()
    Kernel.Entry(tables[0].struct, moved)
    E_cmf, nu_cmf = moved.E.clone(), moved.nu.clone()
    # With the velocity, the comoving energy is different from the lab energy
    assert bool((E_cmf != E_lab).any()) == relativity
    exits = Kernel.Exits(n_packets, mesh.device)
    supplied_random = tch.rand((Kernel.N_EXIT_STREAMS, n_packets), dtype=tch.float64,
                               device=mesh.device)
    Kernel.Exit(tables[0].struct, moved, exits, dt, mesh.t, 0, supplied_random)
    # The position is a sample in the cell at the start of the step, moved
    # with the flow
    radius_start = _CellRadius(mesh, cells, 1e-7 + supplied_random[0] * (1.0 - 2e-7))
    radius = tch.linalg.vector_norm(moved.X, dim=1)
    assert tch.allclose(radius, radius_start * (t + dt) / t, rtol=1e-12)
    assert float(moved.t_remaining.abs().max()) == 0.0
    assert bool((moved.idx == cells).all())
    mesh.Advance(dt)
    assert bool((tracker.Locate(mesh, moved.X)[0] == cells).all())
    next_step = ddmc.BeginStep(sim, dt)
    next_tables = ddmc.BuildTables(mesh, next_step)
    moved = next_step.packets.shards[0]
    assert bool((moved.idx == cells).all())
    Kernel.Entry(next_tables[0].struct, moved)
    assert tch.allclose(moved.E, E_cmf, rtol=1e-12)
    assert tch.allclose(moved.nu, nu_cmf, rtol=1e-6)

@pytest.mark.parametrize("relativity", [True, False])
def test_packets_stay_in_their_cells_on_a_homologous_mesh(relativity):
    t, n_packets = 10.0 * DAY, 20000
    mesh, _ = GraySphere(n_cells=20, r_outer=1.0e9 * t, kappa_scat=1.0e-10, flow="homologous",
                         t=t)
    mesh.SetBorder("r_outer", "reflect")
    dt = 0.03 * t
    sim = SimWithPackets(mesh, UniformPackets(mesh, n_packets, 1.0, 1.0e15, dt))
    ddmc = rp.transport.DDMC(relativity=relativity)
    tracker = tracking.TrackerFor(mesh)
    for _ in range(3):
        ddmc(sim, dt)
        mesh.Advance(dt)
        packets = sim.packets.shards[0]
        assert packets.n == n_packets
        assert bool((tracker.Locate(mesh, packets.X)[0] == packets.idx).all())

# On a static mesh, the census does not move the packets
def test_census_on_a_static_mesh():
    dt, n_packets = 1.0e-9, 20000
    mesh, _ = GraySphere(n_cells=20, r_outer=10.0, kappa_scat=50.0)
    mesh.SetBorder("r_outer", "reflect")
    sim = SimWithPackets(mesh, UniformPackets(mesh, n_packets, 1.0, 1.0e15, dt))
    ddmc = rp.transport.DDMC()
    tracker = tracking.TrackerFor(mesh)
    step = ddmc.BeginStep(sim, dt)
    tables = ddmc.BuildTables(mesh, step)
    moved = step.packets.shards[0]
    cells = moved.idx.clone().long()
    Kernel.Entry(tables[0].struct, moved)
    exits = Kernel.Exits(n_packets, mesh.device)
    supplied_random = tch.rand((Kernel.N_EXIT_STREAMS, n_packets), dtype=tch.float64,
                               device=mesh.device)
    Kernel.Exit(tables[0].struct, moved, exits, dt, mesh.t, 0, supplied_random)
    radius_expected = _CellRadius(mesh, cells, 1e-7 + supplied_random[0] * (1.0 - 2e-7))
    assert tch.allclose(tch.linalg.vector_norm(moved.X, dim=1), radius_expected, rtol=1e-12)
    # The full operator
    sim = SimWithPackets(mesh, UniformPackets(mesh, n_packets, 1.0, 1.0e15, dt))
    for _ in range(3):
        ddmc(sim, dt)
        mesh.Advance(dt)
        packets = sim.packets.shards[0]
        assert bool((tracker.Locate(mesh, packets.X)[0] == packets.idx).all())
        assert tch.allclose(tch.linalg.vector_norm(packets.D, dim=1),
                            tch.ones(n_packets, dtype=tch.float64, device=mesh.device))

# With a Fleck factor, the gas keeps a part of the absorbed energy.  The
# energy that the packets lose is the E_absorbed tally
def test_absorbed_energy_with_a_fleck_factor():
    mesh, _ = GraySphere(n_cells=20, kappa_abs=30.0, kappa_scat=10.0)
    mesh.Require(fields.FLECK_FACTOR)
    mesh.gas.fleck_factor = np.linspace(0.2, 0.9, 20)
    E_emitted = 5.0
    dt = 0.5 / cst.c_light
    sim = SimWithPackets(mesh, UniformPackets(mesh, 100000, E_emitted, 1e15, dt))
    ddmc = rp.transport.DDMC()
    E_absorbed = 0.0
    for _ in range(5):
        ddmc(sim, dt)
        E_absorbed += float(mesh.radiation.E_absorbed.sum())
        balance = sim.packets.EnergySum() + sim.observer.E_escaped + E_absorbed
        assert abs(balance / E_emitted - 1.0) < 1e-10
    assert E_absorbed > 0.5 * E_emitted
    assert float(mesh.radiation.E_gamma_deposited.abs().max()) == 0.0
    # With the Fleck factor 1 in a closed sphere, the energy of a packet
    # decreases as exp(-alpha c t)
    mesh, _ = GraySphere(n_cells=5, kappa_abs=20.0)
    mesh.SetBorder("r_outer", "reflect")
    mesh.Require(fields.FLECK_FACTOR)
    mesh.gas.fleck_factor = 1.0
    dt = 0.05 / cst.c_light
    sim = SimWithPackets(mesh, UniformPackets(mesh, 20000, E_emitted, 1e15, dt))
    rp.transport.DDMC()(sim, dt)
    assert abs(sim.packets.EnergySum() / (E_emitted * math.exp(-20.0 * 0.05)) - 1.0) < 1e-5
    assert abs(float(mesh.radiation.E_absorbed.sum()) / (E_emitted * (1 - math.exp(-1.0)))
               - 1.0) < 1e-5

# The border conditions of the mesh
def test_borders():
    E_emitted, n_packets = 3.0, 50000
    dt = 2.0 / cst.c_light

    def Run(r_hollow=0.0, **borders):
        mesh, _ = GraySphere(n_cells=10, r_inner=r_hollow, kappa_scat=40.0)
        for name, condition in borders.items():
            mesh.SetBorder(name, condition)
        sim = SimWithPackets(mesh, UniformPackets(mesh, n_packets, E_emitted, 1e15, dt))
        ddmc = rp.transport.DDMC()
        for _ in range(6):
            ddmc(sim, dt)
            mesh.Advance(dt)
        return mesh, sim

    # An open border: the escaped energy and the energy on the mesh are the
    # source energy
    mesh, sim = Run()
    assert 0.2 * E_emitted < sim.observer.E_escaped < E_emitted
    assert abs((sim.observer.E_escaped + sim.packets.EnergySum()) / E_emitted - 1.0) < 1e-10
    assert sim.border_energy.total["r_outer"] == 0.0
    # A border that absorbs
    mesh, sim = Run(r_outer="absorb")
    assert sim.observer.n_escaped == 0
    assert 0.2 * E_emitted < sim.border_energy.total["r_outer"] < E_emitted
    assert abs((sim.border_energy.total["r_outer"] + sim.packets.EnergySum()) / E_emitted
               - 1.0) < 1e-10
    # A closed sphere
    mesh, sim = Run(r_outer="reflect")
    assert sim.observer.n_escaped == 0 and sim.packets.n == n_packets
    assert abs(sim.packets.EnergySum() / E_emitted - 1.0) < 1e-10
    # A hollow sphere whose two borders absorb
    mesh, sim = Run(r_hollow=0.3, r_inner="absorb", r_outer="absorb")
    assert sim.border_energy.total["r_inner"] > 0.0
    assert sim.border_energy.total["r_outer"] > sim.border_energy.total["r_inner"]
    assert abs((sim.border_energy.total["r_inner"] + sim.border_energy.total["r_outer"]
                + sim.packets.EnergySum()) / E_emitted - 1.0) < 1e-10

# A packet that escapes is on the open border with a direction out of the
# mesh, and it has an observer time
def test_escaped_packets():
    dt = 2.0 / cst.c_light
    mesh, _ = GraySphere(n_cells=10, kappa_scat=40.0)
    mesh.t = 5.0
    sim = SimWithPackets(mesh, UniformPackets(mesh, 20000, 1.0, 1e15, dt))
    sim.Attach("observer", rp.transport.Observer(mesh.spectrum, keep_packets=True))
    rp.transport.DDMC()(sim, dt)
    escaped = rp.transport.CatPackets(sim.observer.packets)
    assert escaped.n > 100
    radius = tch.linalg.vector_norm(escaped.X, dim=1)
    assert tch.allclose(radius, tch.ones_like(radius), rtol=1e-12)
    cos_normal = (escaped.X * escaped.D).sum(dim=1) / radius
    assert float(cos_normal.min()) >= 0.0
    # The cosine law about the normal of the border: the mean cosine is 2 / 3
    assert abs(float(cos_normal.mean()) - 2.0 / 3.0) < 0.02
    # The observer time is the time of the escape minus the travel time from
    # the origin to the plane of the escape position
    t_escape = escaped.t_escape.double()
    assert float(t_escape.min()) >= mesh.t - 1.0 / cst.c_light - 1e-6 * dt
    assert float(t_escape.max()) <= mesh.t + dt
    assert bool((escaped.idx == -2).all())

# The number of substeps between two compactions does not change the results
def test_compact_every_does_not_change_the_results():
    n_cells, n_packets = 30, 200000
    dt = 3.0 / cst.c_light

    def Run(compact_every):
        mesh, _ = GraySphere(n_cells=n_cells, kappa_scat=300.0)
        mesh.SetBorder("r_outer", "reflect")
        sim = SimWithPackets(mesh, ShellPackets(mesh, n_packets, 0.5, 1.0, 1e15, dt))
        ddmc = rp.transport.DDMC(compact_every=compact_every)
        for _ in range(4):
            ddmc(sim, dt)
            mesh.Advance(dt)
        return tch.bincount(sim.packets.shards[0].idx.long(), minlength=n_cells).double()

    count_1, count_1024 = Run(1), Run(1024)
    assert int(count_1.sum()) == n_packets and int(count_1024.sum()) == n_packets
    has_packets = (count_1 + count_1024) > 200
    assert int(has_packets.sum()) >= 10
    # The difference of the two counts of a cell, in units of its standard
    # deviation
    deviation = ((count_1 - count_1024) / tch.sqrt(count_1 + count_1024))[has_packets]
    print(f"deviations: largest {float(deviation.abs().max()):.2f}, "
          f"root mean square {float(deviation.pow(2).mean().sqrt()):.2f}")
    assert float(deviation.abs().max()) < 5.0
    assert float(deviation.pow(2).mean().sqrt()) < 2.0
