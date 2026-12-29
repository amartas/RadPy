import math
import h5py
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.atomic.NLTE.Occupation import StateOccupation
from radpy.atomic.NLTE.processes import SpencerFano as sf
from radpy.atomic.NLTE.processes.Photoionization import InterpolateLogT
from radpy.utils import Planck as plk
from tests.support import needs_library, needs_atomic_data, AtomicDataPath
from tests.atomic.nlte_support import LTEStateMesh, ProcessRates, StatePopulations

pytestmark = [needs_library]

# These tests check the Spencer-Fano solver against its limits, and then the
# process NonthermalRates in the NLTE operator:
# - Without ionization and excitation, all energy heats the gas, and the
#   degradation spectrum has a closed form.
# - The energy fractions of hydrogen atoms agree with Kozma and Fransson
#   (1992), and the results do not change on a finer energy grid.
# - Without deposition, the process changes no population.
# - With the recombination as the only other process, the ionization of
#   hydrogen has a closed form.
# - The deposition ionizes a gas more than LTE.

ELECTRON_FRACTIONS = [1e-4, 1e-3, 1e-2, 1e-1, 0.3, 0.9]
N_HYDROGEN = 1.0e8

def Process(atomic_data, **options):
    """A prepared nonthermal process and the NLTE operator that holds it."""
    process = rp.atomic.NonthermalRates(**options)
    nlte = rp.atomic.NLTE(atomic_data, processes=[process])
    process.Prepare(nlte.layout, None)
    return process, nlte

def HydrogenSplit(n_energy=2400):
    """
    The energy fractions for hydrogen atoms in the ground state at the
    electron fractions ELECTRON_FRACTIONS.
    """
    composition = rp.Composition(Z=[1], A=[1])
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    process, nlte = Process(atomic_data)
    assert process.ionization.n_channels == 1 and process.excitation.n_lines > 0
    electron_fraction = tch.tensor(ELECTRON_FRACTIONS, device=atomic_data.device,
                                   dtype=tch.float64)
    n_HI = (1.0 - electron_fraction) * N_HYDROGEN
    populations = tch.zeros((len(ELECTRON_FRACTIONS), nlte.layout.n_states),
                            device=atomic_data.device, dtype=tch.float64)
    populations[:, nlte.layout.State(0, 0)] = n_HI
    return sf.SolveSpencerFano(electron_fraction * N_HYDROGEN, n_HI[:, None], process.ionization,
                               process.excitation, populations, process.output_line,
                               n_energy=n_energy)

def IronGroupSplit(n_energy, electron_fraction=1e-3):
    """
    The energy fractions for a mix of oxygen, silicon, iron, and cobalt with
    its LTE populations at 4000 K and the given electron fraction.  The mix
    has many lines with an energy of a few eV.
    """
    mesh, atomic_data, _ = LTEStateMesh([8, 14, 26, 27], [0.1, 0.3, 0.4, 0.2], 1e-14, 4e3,
                                        n_cells=1, n_bins=100)
    process, nlte = Process(atomic_data)
    populations = StatePopulations(nlte, mesh)
    n_ion = nlte.layout.IonDensity(populations)[:, process.channel_element,
                                                process.channel_charge]
    n_e = electron_fraction * mesh.composition.ElementNumberDensity(mesh).sum(dim=1)
    return sf.SolveSpencerFano(n_e, n_ion, process.ionization, process.excitation, populations,
                               process.output_line, n_energy=n_energy), process

def test_loss_function():
    # Kozma and Fransson (1992), eqs. 1 to 3, at one energy above and one
    # energy below the 14 eV limit of the two forms of the logarithm
    n_e = 3.0e7
    energy = tch.tensor([5.0, 800.0], dtype=tch.float64)
    loss = sf.CoulombLossFunction(energy, tch.tensor([n_e], dtype=tch.float64))[0]
    omega_plasma = math.sqrt(4.0 * math.pi * n_e * cst.e_charge ** 2 / cst.m_e)
    velocity = math.sqrt(2.0 * 5.0 * cst.ev2erg / cst.m_e)
    logarithm_slow = math.log(cst.m_e * velocity ** 3
                              / (math.exp(0.5772156649015329) * cst.e_charge ** 2
                                 * omega_plasma))
    logarithm_fast = math.log(2.0 * 800.0 * cst.ev2erg / (cst.hbar * omega_plasma))
    coefficient = n_e * 2.0 * math.pi * cst.e_charge ** 4 * cst.erg2ev
    assert float(loss[0]) == pytest.approx(coefficient / (5.0 * cst.ev2erg) * logarithm_slow,
                                           rel=1e-12)
    assert float(loss[1]) == pytest.approx(coefficient / (800.0 * cst.ev2erg) * logarithm_fast,
                                           rel=1e-12)
    # 2 pi e^4 / E is 2.6e-28 erg cm^2 at 800 eV, and the logarithm is 23,
    # so the electron loses approximately 1.1e-7 eV in each cm
    assert 1.0e-7 < float(loss[1]) < 1.2e-7

def test_all_energy_heats_a_gas_without_channels():
    # With the Coulomb loss as the only process, each electron goes through
    # each energy below its start energy one time.  The degradation
    # spectrum is thus the number of source electrons above E divided by the
    # loss function, and all of the energy is heat
    device = rp.settings.ResolveDevice(None)
    n_e = tch.tensor([1.0e3, 1.0e7, 1.0e11], device=device, dtype=tch.float64)
    no_ions = tch.zeros((3, 0), device=device, dtype=tch.float64)
    no_lines = tch.zeros((0,), device=device, dtype=tch.long)
    fractions = sf.SolveSpencerFano(n_e, no_ions, None, None, no_ions, no_lines,
                                    n_energy=600, energy_max=2000.0)
    energy = fractions.energy
    loss = sf.CoulombLossFunction(energy, n_e)
    source_above = ((2000.0 - energy.clamp(min=0.97 * 2000.0)) / (0.03 * 2000.0)).clamp(0.0, 1.0)
    analytic = source_above[None, :] / loss
    assert tch.allclose(fractions.degradation_spectrum, analytic, rtol=1e-12, atol=0.0)
    assert tch.allclose(fractions.heating_fraction, tch.ones_like(n_e))
    # The integral of the loss is the integral of the number of source
    # electrons above E, plus the energy of the electrons that go below the
    # grid.  It is the mean energy of the source electrons, to the accuracy
    # of the trapezoid rule in the segment that holds the low limit of the
    # source
    source_energy_mean = 0.5 * (1.0 + 0.97) * 2000.0
    loss_integral = float((sf.TrapezoidWeights(energy) * source_above).sum() + energy[0])
    assert tch.allclose(fractions.heating_fraction_direct,
                        tch.full_like(n_e, loss_integral / source_energy_mean), rtol=1e-12)
    assert float((fractions.heating_fraction_direct - 1.0).abs().max()) < 2e-3
    assert fractions.ionization_fraction.shape == (3, 0)
    assert float(fractions.excitation_fraction.abs().max()) == 0.0

@needs_atomic_data
def test_split_of_hydrogen_atoms():
    fractions = HydrogenSplit()
    heating = fractions.heating_fraction
    ionization = fractions.ionization_fraction.sum(dim=1)
    excitation = fractions.excitation_fraction
    print("electron fraction  heating (direct)  ionization  excitation")
    for i, electron_fraction in enumerate(ELECTRON_FRACTIONS):
        print(f"{electron_fraction:.0e}  {float(heating[i]):.4f} "
              f"({float(fractions.heating_fraction_direct[i]):.4f})  "
              f"{float(ionization[i]):.4f}  {float(excitation[i]):.4f}")
    assert tch.allclose(heating + ionization + excitation, tch.ones_like(heating))
    # The energy balance on the grid: the heating from the integral of the
    # Coulomb loss agrees with 1 minus the two other fractions
    assert float((heating - fractions.heating_fraction_direct).abs().max()) < 5e-3
    # The heating fraction increases with the electron fraction, and an
    # ionized gas takes almost all of the energy as heat
    assert bool((heating[1:] > heating[:-1]).all())
    assert float(heating[-1]) > 0.95
    # Kozma and Fransson (1992) give 0.13, 0.40, and 0.45 for hydrogen at the
    # electron fraction 1e-4, with the ionization cross section of Arnaud
    # and Rothenflug (1985).  The cross section of Lotz (1967) in the
    # database gives more ionization
    assert 0.10 < float(heating[0]) < 0.25
    assert 0.35 < float(ionization[0]) < 0.65
    assert 0.20 < float(excitation[0]) < 0.50
    # The fractions for the formulas of Lotz, Opal et al. (1971), and Bethe,
    # from which the tables of the database come
    formula = tch.tensor([[0.1695, 0.5387, 0.2918], [0.2220, 0.5220, 0.2560],
                          [0.3721, 0.4426, 0.1853]], device=heating.device, dtype=heating.dtype)
    table = tch.stack([heating[:3], ionization[:3], excitation[:3]], dim=1)
    assert float((table - formula).abs().max()) < 2e-2
    for coefficient in (fractions.ionization_coefficient, fractions.excitation_coefficient):
        assert bool(tch.isfinite(coefficient).all()) and bool((coefficient >= 0.0).all())
    # The ionization fraction is the potential times the number of
    # ionizations for each unit of deposited energy
    n_HI = (1.0 - tch.tensor(ELECTRON_FRACTIONS, device=heating.device)) * N_HYDROGEN
    assert tch.allclose(ionization, n_HI * 13.598 * cst.ev2erg
                        * fractions.ionization_coefficient[:, 0], rtol=1e-3)

@needs_atomic_data
def test_split_does_not_change_on_a_finer_grid():
    coarse, fine = HydrogenSplit(), HydrogenSplit(n_energy=4800)
    for fractions in (coarse, fine):
        assert float((fractions.heating_fraction
                      - fractions.heating_fraction_direct).abs().max()) < 5e-3
    assert float((coarse.heating_fraction - fine.heating_fraction).abs().max()) < 2e-3
    # A mix with lines of a few eV: at 3 keV, the segments of the default
    # grid are 10 eV wide, so the excitation windows of these lines are
    # narrower than a segment (ExcitationWindows)
    coarse, process = IronGroupSplit(2400)
    fine, _ = IronGroupSplit(9600)
    assert float(process.excitation.energy.min()) < 2.0
    print(f"mix: heating {float(coarse.heating_fraction):.5f} and "
          f"{float(fine.heating_fraction):.5f}, ionization "
          f"{float(coarse.ionization_fraction.sum()):.5f} and "
          f"{float(fine.ionization_fraction.sum()):.5f}, excitation "
          f"{float(coarse.excitation_fraction):.5f} and {float(fine.excitation_fraction):.5f}")
    assert float(fine.excitation_fraction) > 0.3 and float(fine.ionization_fraction.sum()) > 0.3
    assert float((coarse.heating_fraction - fine.heating_fraction).abs()) < 1e-3
    assert float((coarse.excitation_fraction - fine.excitation_fraction).abs()) < 1e-3
    assert float((coarse.ionization_fraction - fine.ionization_fraction).abs().max()) < 1e-3
    assert tch.allclose(coarse.ionization_coefficient, fine.ionization_coefficient, rtol=2e-3)
    assert float((coarse.heating_fraction - coarse.heating_fraction_direct).abs()) < 5e-3

@needs_atomic_data
def test_tables_of_the_atomic_data():
    composition = rp.Composition(Z=[1, 2], A=[1, 4])
    data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    n_u, n_share = data.nonthermal_ionization_u.numel(), data.nonthermal_share.numel()
    assert float(data.nonthermal_ionization_u[0]) == 1.0
    assert float(data.nonthermal_share[0]) == 0.0 and float(data.nonthermal_share[-1]) == 1.0
    # H I, He I, and He II have tables
    assert (data.ion_nonthermal_row >= 0).all()
    assert data.nonthermal_ionization_sigma.shape == (data.n_ions, n_u)
    assert data.nonthermal_secondary_cdf.shape == (data.n_ions, n_u, n_share)
    # A cumulative distribution goes from 0 to 1
    cdf = data.nonthermal_secondary_cdf[:, 1:, :]
    assert float(cdf[:, :, 0].abs().max()) == 0.0
    assert tch.allclose(cdf[:, :, -1], tch.ones_like(cdf[:, :, -1]))
    assert bool((cdf.diff(dim=2) >= 0.0).all())
    # The cross section of each line in the file is the row of that line
    with h5py.File(AtomicDataPath(), "r") as file:
        group = file["2/0"]
        ion = int(data.ion_index[2, 0])
        table = {(int(lower), int(upper)): group["nt_exc_sigma"][row]
                 for row, (lower, upper) in enumerate(zip(group["nt_exc_lo"][:],
                                                          group["nt_exc_up"][:]))}
        assert np.allclose(data.nonthermal_ionization_sigma[data.ion_nonthermal_row[ion]].cpu(),
                           group["nt_ion_sigma"][:])
    first_line, last_line = int(data.ion_line_start[ion]), int(data.ion_line_start[ion + 1])
    first_level = int(data.ion_level_start[ion])
    n_with_table = 0
    for line in range(first_line, last_line):
        key = (int(data.line_lower_level[line]) - first_level,
               int(data.line_upper_level[line]) - first_level)
        row = int(data.line_nonthermal_row[line])
        assert (row >= 0) == (key in table)
        if row >= 0:
            n_with_table += 1
            assert np.allclose(data.nonthermal_excitation_sigma[row].cpu(), table[key])
    assert n_with_table == len(table) > 10

@needs_atomic_data
def test_rates_in_the_rate_matrix():
    mesh, atomic_data, _ = LTEStateMesh([1], [1.0], 1e-13, 1.0e4, n_cells=4, n_bins=100)
    process = rp.atomic.NonthermalRates()
    nlte = rp.atomic.NLTE(atomic_data, processes=[process])
    nlte.Prepare(mesh)
    deposition_rate = tch.tensor([0.0, 1e-6, 1e-3, 1.0], device=mesh.device, dtype=tch.float64)
    mesh.gas.lepton_deposition_rate = 0.25 * deposition_rate
    mesh.radiation.gamma_deposition_rate = 0.75 * deposition_rate
    (rate,), occupation = ProcessRates(nlte, mesh, process)
    block_rates = process.last_block_rates[0]
    layout = nlte.layout
    assert tch.allclose(block_rates.deposition_rate, deposition_rate, rtol=1e-14)
    # The rates are the coefficients of the solver times the deposition rate
    assert tch.allclose(block_rates.ionization_rate,
                        block_rates.fractions.ionization_coefficient * deposition_rate[:, None])
    assert float(block_rates.ionization_rate[0].abs().max()) == 0.0
    assert float(block_rates.ionization_rate[1:].min()) > 0.0
    # Each level of H I has the ionization rate of the ion, into H II
    proton = layout.State(0, 1)
    levels = (layout.state_parent >= 0).nonzero(as_tuple=False).squeeze(1)
    assert levels.numel() == atomic_data.n_levels - 1 or levels.numel() == atomic_data.n_levels
    expected = tch.zeros_like(rate)
    expected[:, proton, levels] = (block_rates.ionization_rate * occupation[:, proton:proton + 1]
                                   ).expand(-1, levels.numel())
    # Each output line has its excitation rate, with the occupation
    # probability of its upper level
    lower = process.excitation.lower_state[process.output_line]
    upper = process.excitation.upper_state[process.output_line]
    assert lower.numel() == process.excitation.n_lines > 10
    expected[:, upper, lower] += block_rates.excitation_rate * occupation[:, upper]
    assert tch.allclose(rate, expected, rtol=1e-13, atol=0.0)
    assert float(rate[1:, upper, lower].min()) > 0.0
    # A selection of the cells gets the rows of the same rates, and the
    # process does not solve the Spencer-Fano equation again
    process.Prepare(layout, mesh)
    rows = tch.tensor([3, 1], device=mesh.device)
    (rate_rows,), _ = ProcessRates(nlte, mesh, process, rows=rows)
    assert tch.allclose(rate_rows, rate[rows], rtol=1e-13, atol=0.0)
    assert len(process.last_block_rates) == 1

@needs_atomic_data
def test_no_deposition_changes_no_population():
    mesh, atomic_data, _ = LTEStateMesh([1, 2], [0.7, 0.3], 1e-13, 1.2e4)
    mesh.radiation.J_nu = plk.Planck(mesh.spectrum.nu, mesh.gas.T_gas)
    start = (mesh.gas.n_e.clone(), mesh.gas.ion_fraction.clone(),
             mesh.gas.level_population.clone())
    results = []
    for extra in ([], [rp.atomic.NonthermalRates()]):
        mesh.gas.n_e, mesh.gas.ion_fraction, mesh.gas.level_population = start
        nlte = rp.atomic.NLTE(atomic_data, processes=[rp.atomic.CollisionalRates(),
                                                      rp.atomic.RadiativeRates()] + extra)
        nlte(mesh)
        assert nlte.last_n_failed_cells == 0
        results.append((mesh.gas.n_e.clone(), StatePopulations(nlte, mesh)))
    (n_e, populations), (n_e_nonthermal, populations_nonthermal) = results
    n_atoms = mesh.gas.number_density[:, None]
    assert float(((populations_nonthermal - populations).abs() / n_atoms).max()) < 1e-10
    assert float(((n_e_nonthermal - n_e).abs() / n_e).max()) < 1e-8
    assert mesh.Has(fields.GAMMA_DEPOSITION_RATE) and mesh.Has(fields.LEPTON_DEPOSITION_RATE)

@needs_atomic_data
def test_ionization_balance_of_hydrogen():
    # Recombination against the ionization by fast electrons, with no
    # radiation.  Each level of H I has the ionization rate of the ion, so
    # the balance of the two stages is
    # n_HI * rate = n_e * n_p * sum(alpha_l * w_l) for the recombination
    # coefficients alpha_l and the occupation probabilities w_l of the levels
    mesh, atomic_data, _ = LTEStateMesh([1], [1.0], 1e-14, 1.0e4, n_cells=3)
    radiative = rp.atomic.RadiativeRates(bound_bound=False)
    nonthermal = rp.atomic.NonthermalRates()
    nlte = rp.atomic.NLTE(atomic_data, processes=[radiative, nonthermal],
                          population_tolerance=1e-9)
    nlte.Prepare(mesh)
    mesh.gas.lepton_deposition_rate = [1e-5, 1e-3, 1e-1]
    n_H = mesh.composition.ElementNumberDensity(mesh)[:, 0]
    # The process solves the Spencer-Fano equation for the populations at
    # the start of a call, so the ionization rate of a call changes with the
    # state of the call before it.  The balance is exact for the rate of
    # each call
    changes = []
    electron_fraction = mesh.gas.n_e / n_H
    for _ in range(6):
        electron_fraction_last = electron_fraction
        nlte(mesh)
        assert nlte.last_n_failed_cells == 0
        electron_fraction = mesh.gas.n_e / n_H
        changes.append(float(((electron_fraction - electron_fraction_last)
                              / electron_fraction).abs().max()))
    print(f"relative change of the electron fraction in each call: {changes}")
    assert changes[-1] < 5e-3 and changes[-1] < 0.1 * changes[1]
    ionization_rate = nonthermal.last_block_rates[0].ionization_rate[:, 0]
    occupation = StateOccupation(nlte.occupation_probability, nlte.layout,
                                 mesh.gas.number_density, mesh.gas.n_e)
    recombination_coefficient = (
        InterpolateLogT(radiative.recombination_coefficient, radiative.recombination_log10_T,
                        mesh.gas.T_gas) * occupation[:, radiative.bound_free_state]).sum(dim=1)
    n_e = mesh.gas.n_e
    balance = (n_H - n_e) * ionization_rate / (n_e ** 2 * recombination_coefficient)
    print(f"electron fraction {electron_fraction.tolist()}, balance {balance.tolist()}")
    assert float((balance - 1.0).abs().max()) < 1e-6
    # Regression values of the electron fraction
    assert bool((electron_fraction[1:] > electron_fraction[:-1]).all())
    assert tch.allclose(electron_fraction, tch.tensor([0.091, 0.453, 0.957],
                                                      device=mesh.device, dtype=tch.float64),
                        rtol=0.03)

@needs_atomic_data
def test_deposition_ionizes_more_than_lte():
    # A homologous mesh at 10 days.  The Sobolev optical depth of the
    # resonance lines is large, so an atom stays in an excited level for a
    # longer time, and the fast electrons and the radiation can ionize it
    # again
    mesh, atomic_data, (n_e_lte, ion_fraction_lte, _) = LTEStateMesh(
        [1, 2], [0.7, 0.3], 1e-13, 1.2e4, t=10.0 * cst.day2s)
    mesh.radiation.J_nu = plk.Planck(mesh.spectrum.nu, mesh.gas.T_gas)
    nlte = rp.atomic.NLTE(atomic_data, processes=[
        rp.atomic.CollisionalRates(), rp.atomic.RadiativeRates(), rp.atomic.NonthermalRates()])
    nlte.Prepare(mesh)
    # Only the second cell has deposition
    mesh.radiation.gamma_deposition_rate = [0.0, 1.0]
    nlte(mesh)
    assert nlte.last_n_failed_cells == 0
    ion_fraction = mesh.gas.ion_fraction
    print(f"He fractions: LTE {ion_fraction_lte[1, 1, :3].tolist()}, with deposition "
          f"{ion_fraction[1, 1, :3].tolist()}; n_e {float(n_e_lte[1]):.4e} and "
          f"{float(mesh.gas.n_e[1]):.4e}")
    # The cell with deposition has more electrons and much more He III.  The
    # cell without deposition stays at the LTE state, to the accuracy of the
    # radiative rates on the frequency grid
    assert float(mesh.gas.n_e[1]) > 1.01 * float(n_e_lte[1])
    assert float(ion_fraction[1, 1, 2]) > 10.0 * float(ion_fraction_lte[1, 1, 2])
    assert float((ion_fraction[0] - ion_fraction_lte[0]).abs().max()) < 1e-2
    # Regression values of the He fractions in the cell with deposition
    assert tch.allclose(ion_fraction[1, 1, :3],
                        tch.tensor([0.036, 0.669, 0.295], device=mesh.device,
                                   dtype=tch.float64), rtol=0.05)
