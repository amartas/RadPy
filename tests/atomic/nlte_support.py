import numpy as np
import torch as tch
import radpy as rp
from radpy import constants as cst
from radpy import fields
from radpy.atomic.AtomicData import AtomicData, _COLLISION_LOG10_T

def SyntheticAtomicData(elements, lines=(), device=None):
    """
    Atomic data from level lists, for the tests of the NLTE rate equations.

    Parameters
    ----------
    elements : list of list of dict
        One list of ion stages for each element, from the neutral atom.  An
        ion stage is a dict with these keys:

        - energy: excitation energy of each level [eV]
        - weight: statistical weight of each level
        - potential: ionization potential [eV]

        The element with n stages gets the atomic number n, so its next
        stage is the bare nucleus.
    lines : list of dict
        Each line is a dict with these keys:

        - element: position of the element in `elements`
        - stage: ion stage
        - lower, upper: positions of the two levels in the ion stage
        - A: Einstein A coefficient [s^-1]
        - collision_strength: constant with the temperature (optional)

    Returns
    -------
    AtomicData
    """
    device = rp.settings.ResolveDevice(device)
    dtype = rp.settings.DTYPE
    atomic_numbers = [len(stages) for stages in elements]
    if len(set(atomic_numbers)) != len(atomic_numbers):
        raise ValueError("Each element must have a different number of ion stages.")
    order = np.argsort(atomic_numbers)
    level_energy, level_weight = [], []
    ion_Z, ion_stage, ion_element, ion_potential = [], [], [], []
    ion_level_start, ion_of = [0], {}
    n_stages = max(atomic_numbers) + 1
    ion_index = np.full((max(atomic_numbers) + 1, n_stages), -1, dtype=np.int64)
    for position, element in enumerate(order):
        for stage, ion in enumerate(elements[element]):
            ion_of[(int(element), stage)] = len(ion_Z)
            ion_index[atomic_numbers[element], stage] = len(ion_Z)
            ion_Z.append(atomic_numbers[element])
            ion_stage.append(stage)
            ion_element.append(position)
            ion_potential.append(float(ion["potential"]))
            level_energy += [float(energy) for energy in ion["energy"]]
            level_weight += [float(weight) for weight in ion["weight"]]
            ion_level_start.append(len(level_energy))
    n_ions = len(ion_Z)
    # The lines of each ion are consecutive
    line_rows = sorted(lines, key=lambda line: ion_of[(line["element"], line["stage"])])
    line_lower, line_upper, line_ion, line_nu, line_A, line_cross_section = [], [], [], [], [], []
    line_collision_row, collision_strength = [], []
    ion_line_start = np.zeros(n_ions + 1, dtype=np.int64)
    for line in line_rows:
        ion = ion_of[(line["element"], line["stage"])]
        lower = ion_level_start[ion] + line["lower"]
        upper = ion_level_start[ion] + line["upper"]
        nu = (level_energy[upper] - level_energy[lower]) * cst.ev2erg / cst.h_planck
        line_lower.append(lower)
        line_upper.append(upper)
        line_ion.append(ion)
        line_nu.append(nu)
        line_A.append(float(line["A"]))
        line_cross_section.append(float(line["A"]) * cst.c_light ** 2 * level_weight[upper]
                                  / (8.0 * np.pi * nu ** 2 * level_weight[lower]))
        if line.get("collision_strength") is None:
            line_collision_row.append(-1)
        else:
            line_collision_row.append(len(collision_strength))
            collision_strength.append([float(line["collision_strength"])]
                                      * _COLLISION_LOG10_T.size)
        ion_line_start[ion + 1:] += 1

    def Tensor(values, tensor_dtype=dtype):
        return tch.tensor(values, device=device, dtype=tensor_dtype)

    n_levels = len(level_energy)
    return AtomicData(
        elements=Tensor(sorted(atomic_numbers), tch.long),
        level_energy=Tensor(level_energy), level_weight=Tensor(level_weight),
        level_bound_free_table=tch.full((n_levels,), -1, device=device, dtype=tch.long),
        line_lower_level=Tensor(line_lower, tch.long),
        line_upper_level=Tensor(line_upper, tch.long),
        line_ion=Tensor(line_ion, tch.long), line_nu=Tensor(line_nu),
        line_A=Tensor(line_A), line_cross_section=Tensor(line_cross_section),
        ion_Z=Tensor(ion_Z, tch.long), ion_stage=Tensor(ion_stage, tch.long),
        ion_element=Tensor(ion_element, tch.long), ion_potential=Tensor(ion_potential),
        ion_level_start=Tensor(ion_level_start, tch.long),
        ion_line_start=tch.as_tensor(ion_line_start, device=device),
        ion_index=tch.as_tensor(ion_index, device=device),
        bound_free_nu=tch.zeros((0,), device=device, dtype=dtype),
        bound_free_sigma=tch.zeros((0,), device=device, dtype=dtype),
        bound_free_start=tch.zeros((1,), device=device, dtype=tch.long),
        line_collision_row=Tensor(line_collision_row, tch.long),
        collision_strength=tch.tensor(collision_strength, device=device,
                                      dtype=dtype).reshape(-1, _COLLISION_LOG10_T.size),
        collision_log10_T=tch.as_tensor(_COLLISION_LOG10_T, device=device, dtype=dtype),
        level_ionization_collision_row=tch.full((n_levels,), -1, device=device,
                                                dtype=tch.long),
        ionization_collision_strength=tch.zeros((0, _COLLISION_LOG10_T.size), device=device,
                                                dtype=dtype))

def SimpleAtomicData(level_counts, lines=(), device=None):
    """
    Atomic data with the given number of levels in each ion stage of each
    element.  The levels of an ion stage have the energies 0, 1, 2, ... eV
    and the statistical weight 2, and each ionization potential is 20 eV.

    Parameters
    ----------
    level_counts : list of list of int
        Number of levels of each ion stage of each element.
    """
    elements = [[dict(energy=np.arange(n_levels, dtype=float),
                      weight=np.full(n_levels, 2.0), potential=20.0)
                 for n_levels in stages] for stages in level_counts]
    return SyntheticAtomicData(elements, lines=lines, device=device)

def UniformMesh(atomic_data, n_cells, density=1e-13, T_gas=1e4, n_e=1.0, flow="static",
                t=None, n_bins=None, nu_min=1e13, nu_max=1e16):
    """
    A mesh with the same mass fraction for each element of the atomic data
    and a uniform density and temperature.  The mass number of each element
    is equal to its atomic number.
    """
    atomic_numbers = atomic_data.elements.tolist()
    composition = rp.Composition(Z=atomic_numbers, A=atomic_numbers)
    if flow == "homologous":
        r_borders = np.linspace(0.0, 1.0e9 * t, n_cells + 1)
    else:
        r_borders = np.linspace(1e13, 5e14, n_cells + 1)
    mesh = rp.mesh.Spherical1D(r_borders, flow=flow, t=t)
    if n_bins is not None:
        mesh.AttachSpectrum(rp.SpectrumGrid(nu_min, nu_max, n_bins))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS, fields.N_E])
    mesh.gas.mass_fraction = 1.0 / len(atomic_numbers)
    mesh.gas.density = density
    mesh.gas.T_gas = T_gas
    mesh.gas.n_e = n_e
    return mesh

def StatePopulations(nlte, mesh):
    """
    (n_cells, n_states) number density of each state of the network of an
    NLTE operator from the fields of the mesh [cm^-3].
    """
    n_element = mesh.composition.ElementNumberDensity(mesh)
    return nlte.layout.EntryPopulations(n_element, mesh.gas.ion_fraction,
                                        mesh.gas.level_population)

def LTEStateMesh(atomic_numbers, mass_fractions, density, T_gas, n_cells=2, n_bins=1200,
                 nu_min=1e11, nu_max=1e17, n_lte_calls=8, t=None):
    """
    A mesh with a uniform state of the elements `atomic_numbers`, the atomic
    data of the test database, and the LTE state.  The mesh is static, or
    homologous at the time `t`.

    Returns
    -------
    mesh : Spherical1D
        Its populations are the LTE populations, and radiation.J_nu is zero.
    atomic_data : AtomicData
    lte_state : tuple
        (n_e, ion_fraction, level_population) of the LTE operator.
    """
    from tests.support import AtomicDataPath
    composition = rp.Composition(Z=atomic_numbers,
                                 A=[round(cst.standard_atomic_mass[Z] / cst.amu2g)
                                    for Z in atomic_numbers])
    if t is None:
        mesh = rp.mesh.Spherical1D(np.linspace(1e13, 5e14, n_cells + 1))
    else:
        mesh = rp.mesh.Spherical1D(np.linspace(0.0, 1.0e9 * t, n_cells + 1),
                                   flow="homologous", t=t)
    mesh.AttachSpectrum(rp.SpectrumGrid(nu_min, nu_max, n_bins))
    mesh.AttachComposition(composition)
    mesh.Require([fields.DENSITY, fields.T_GAS, fields.J_NU])
    mesh.gas.mass_fraction = np.tile(mass_fractions, (n_cells, 1))
    mesh.gas.density = density
    mesh.gas.T_gas = T_gas
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    lte = rp.atomic.LTE(atomic_data)
    # One call computes the partition functions with the electron density at
    # the start of the call
    for _ in range(n_lte_calls):
        lte(mesh)
    lte_state = (mesh.gas.n_e.clone(), mesh.gas.ion_fraction.clone(),
                 mesh.gas.level_population.clone())
    return mesh, atomic_data, lte_state

def ProcessRates(nlte, mesh, process, rows=None):
    """
    The rates that one process of an NLTE operator adds to the rate matrix at
    the state of the mesh.

    Parameters
    ----------
    rows : tch.Tensor, optional
        The process gets only these cells of the mesh.

    Returns
    -------
    rate : list of tch.Tensor
        (n_cells, N, N) rates [to, from] between the N states of each
        element of the network [s^-1].
    occupation : tch.Tensor
        (n_cells, n_states) occupation probability of each state.
    """
    from radpy.atomic.NLTE import Cells, RateBlocks
    from radpy.atomic.NLTE.Occupation import StateOccupation
    nlte.Prepare(mesh)
    layout = nlte.layout
    mesh.composition.WriteNumberDensity(mesh)
    n_element = mesh.composition.ElementNumberDensity(mesh)
    populations = StatePopulations(nlte, mesh)
    n_e = mesh.gas.n_e
    cells = Cells(layout, nlte.atomic_data, mesh, mesh.gas.T_gas,
                  n_element[:, layout.element_column].contiguous(), mesh.gas.number_density,
                  0.0)
    cells.populations_start, cells.n_e_start = populations, n_e
    if rows is not None:
        cells, populations, n_e = cells.Subset(rows), populations[rows], n_e[rows]
    cells.occupation = StateOccupation(nlte.occupation_probability, layout,
                                       cells.number_density, n_e)
    rate_blocks = RateBlocks(layout, cells.n_cells)
    process.AddRates(cells, populations, n_e, rate_blocks)
    return ([layout.Dense(rate_blocks.rate, block) for block in range(layout.n_blocks)],
            cells.occupation)
