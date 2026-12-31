from dataclasses import dataclass, fields, replace
import logging
import h5py
import numpy as np
import torch as tch
from .. import constants as cst
from .. import settings as stg
from .KarzasLatter import GauntFactorBF

_log = logging.getLogger("radpy")

# Coefficient of the hydrogenic bound-free cross section of Karzas and Latter
# (1961).  The loader uses it for a level that has no photoionization table
_HYDROGENIC_SIGMA_COEFFICIENT = (512.0 * np.pi ** 7 * cst.m_e * cst.e_charge ** 10
                                 / (3.0 * np.sqrt(3.0) * cst.c_light * cst.h_planck ** 6))
# Photon energies of a hydrogenic table in units of the threshold energy
_HYDROGENIC_X = np.concatenate(([1.0], 1.0 + np.logspace(-2.0, 5.0, 43)))
# log10(T / K) grid of the collision strengths.  The loader puts the table of
# each ion on this grid
_COLLISION_LOG10_T = np.linspace(3.0, 6.0, 50)
_Z_TO_SYMBOL = {Z: symbol.capitalize() for symbol, Z in cst.SYMBOL_TO_Z.items()}

@dataclass
class AtomicData:
    """
    Atomic structure data for the elements of one composition.

    Flat tensors hold the data of all ions.  The levels and the lines of
    each ion are consecutive, so all ions go through one batch on the
    device.

    Attributes
    ----------
    elements : tch.Tensor
        (n_elements,) atomic numbers, as composition.elements.
    level_energy : tch.Tensor
        (n_levels,) excitation energy [eV].
    level_weight : tch.Tensor
        (n_levels,) statistical weight.
    level_bound_free_table : tch.Tensor
        (n_levels,) photoionization table of the level, or -1.
    line_lower_level, line_upper_level : tch.Tensor
        (n_lines,) level index of the lower and the upper level.
    line_ion : tch.Tensor
        (n_lines,) ion of the line.
    line_nu : tch.Tensor
        (n_lines,) rest frequency [Hz].
    line_A : tch.Tensor
        (n_lines,) Einstein A coefficient [s^-1].
    line_cross_section : tch.Tensor
        (n_lines,) frequency integral of the absorption cross section
        [cm^2 Hz].
    ion_Z, ion_stage : tch.Tensor
        (n_ions,) atomic number and ion stage (0 for the neutral atom).
    ion_element : tch.Tensor
        (n_ions,) position of the element of the ion in `elements`.
    ion_potential : tch.Tensor
        (n_ions,) ionization potential [eV].
    ion_level_start, ion_line_start : tch.Tensor
        (n_ions + 1,) first level and first line of each ion.
    ion_index : tch.Tensor
        (Z_max + 1, n_stages) ion of each (Z, stage), or -1.  n_stages is one
        more than the largest number of electrons that an element in the
        data can lose.
    bound_free_nu, bound_free_sigma : tch.Tensor
        (n_points,) frequency [Hz] and cross section [cm^2] of all
        photoionization tables.
    bound_free_start : tch.Tensor
        (n_tables + 1,) first point of each table.
    line_collision_row : tch.Tensor
        (n_lines,) row of `collision_strength`, or -1 for a line without
        collision data.
    collision_strength : tch.Tensor
        (n_rows, n_T) effective collision strength.
    collision_log10_T : tch.Tensor
        (n_T,) log10(T / K) grid of `collision_strength` and of
        `ionization_collision_strength`.
    level_ionization_collision_row : tch.Tensor
        (n_levels,) row of `ionization_collision_strength`, or -1 for a level
        without data for the ionization by electron collisions.
    ionization_collision_strength : tch.Tensor
        (n_rows, n_T) effective collision strength of the ionization by
        electron collisions.
    nonthermal_ionization_u : tch.Tensor
        (n_u,) grid of the energy of a fast electron in units of the
        ionization potential, for `nonthermal_ionization_sigma` and
        `nonthermal_secondary_cdf`.  The first point is 1, the threshold.
    nonthermal_share : tch.Tensor
        (n_share,) grid of the energy of the secondary electron of an
        ionization, as a fraction of its largest value
        (E - ionization potential) / 2.  The first point is 0 and the last
        point is 1.
    ion_nonthermal_row : tch.Tensor
        (n_ions,) row of `nonthermal_ionization_sigma` and of
        `nonthermal_secondary_cdf`, or -1 for an ion without data for the
        ionization by fast electrons.
    nonthermal_ionization_sigma : tch.Tensor
        (n_rows, n_u) cross section of the ionization by a fast electron
        [cm^2].
    nonthermal_secondary_cdf : tch.Tensor
        (n_rows, n_u, n_share) cumulative distribution of the energy of the
        secondary electron on the grid `nonthermal_share`.
    nonthermal_excitation_u : tch.Tensor
        (n_u,) grid of the energy of a fast electron in units of the energy
        of the line, for `nonthermal_excitation_sigma`.  The first point is
        1, the threshold.
    line_nonthermal_row : tch.Tensor
        (n_lines,) row of `nonthermal_excitation_sigma`, or -1 for a line
        without data for the excitation by fast electrons.
    nonthermal_excitation_sigma : tch.Tensor
        (n_rows, n_u) cross section of the excitation of a line by a fast
        electron [cm^2].

    Atomic data without the tensors for the fast electrons has no ion and no
    line with such data.
    """
    elements: tch.Tensor
    level_energy: tch.Tensor
    level_weight: tch.Tensor
    level_bound_free_table: tch.Tensor
    line_lower_level: tch.Tensor
    line_upper_level: tch.Tensor
    line_ion: tch.Tensor
    line_nu: tch.Tensor
    line_A: tch.Tensor
    line_cross_section: tch.Tensor
    ion_Z: tch.Tensor
    ion_stage: tch.Tensor
    ion_element: tch.Tensor
    ion_potential: tch.Tensor
    ion_level_start: tch.Tensor
    ion_line_start: tch.Tensor
    ion_index: tch.Tensor
    bound_free_nu: tch.Tensor
    bound_free_sigma: tch.Tensor
    bound_free_start: tch.Tensor
    line_collision_row: tch.Tensor
    collision_strength: tch.Tensor
    collision_log10_T: tch.Tensor
    level_ionization_collision_row: tch.Tensor
    ionization_collision_strength: tch.Tensor
    nonthermal_ionization_u: tch.Tensor = None
    nonthermal_share: tch.Tensor = None
    ion_nonthermal_row: tch.Tensor = None
    nonthermal_ionization_sigma: tch.Tensor = None
    nonthermal_secondary_cdf: tch.Tensor = None
    nonthermal_excitation_u: tch.Tensor = None
    line_nonthermal_row: tch.Tensor = None
    nonthermal_excitation_sigma: tch.Tensor = None

    def __post_init__(self):
        device, dtype = self.device, self.level_energy.dtype

        def Default(name, shape, fill, tensor_dtype):
            if getattr(self, name) is None:
                setattr(self, name, tch.full(shape, fill, device=device, dtype=tensor_dtype))

        Default("nonthermal_ionization_u", (0,), 0.0, dtype)
        Default("nonthermal_share", (0,), 0.0, dtype)
        Default("ion_nonthermal_row", (self.n_ions,), -1, tch.long)
        Default("nonthermal_ionization_sigma", (0, self.nonthermal_ionization_u.numel()),
                0.0, dtype)
        Default("nonthermal_secondary_cdf",
                (0, self.nonthermal_ionization_u.numel(), self.nonthermal_share.numel()),
                0.0, dtype)
        Default("nonthermal_excitation_u", (0,), 0.0, dtype)
        Default("line_nonthermal_row", (self.n_lines,), -1, tch.long)
        Default("nonthermal_excitation_sigma", (0, self.nonthermal_excitation_u.numel()),
                0.0, dtype)

    @property
    def device(self):
        return self.level_energy.device

    @property
    def n_elements(self):
        return int(self.elements.numel())

    @property
    def n_levels(self):
        return int(self.level_energy.numel())

    @property
    def n_lines(self):
        return int(self.line_nu.numel())

    @property
    def n_ions(self):
        return int(self.ion_Z.numel())

    @property
    def n_stages(self):
        return int(self.ion_index.shape[1])

    @property
    def level_ion(self):
        """(n_levels,) ion of each level."""
        n_levels_of_ion = self.ion_level_start.diff()
        return tch.repeat_interleave(tch.arange(self.n_ions, device=self.device),
                                     n_levels_of_ion)

    def StageIons(self):
        """
        (n_elements, n_stages) ion of each stage of each element, or -1
        where the data has no such ion.
        """
        stage = tch.arange(self.n_stages, device=self.device)
        return self.ion_index[self.elements[:, None], stage[None, :]]

    def CumulativeIonizationEnergy(self):
        """
        (n_elements, n_stages) energy that takes a neutral atom of each
        element to each of its stages [erg].  This is the sum of the
        ionization potentials of the stages below.
        """
        stage_ions = self.StageIons()
        potential = tch.zeros(stage_ions.shape, device=self.device, dtype=stg.DTYPE)
        valid = stage_ions >= 0
        potential[valid] = self.ion_potential[stage_ions[valid]] * cst.ev2erg
        cumulative = tch.zeros_like(potential)
        cumulative[:, 1:] = tch.cumsum(potential[:, :-1], dim=-1)
        return cumulative

    def To(self, device):
        """The same atomic data on a different device."""
        return replace(self, **{field.name: getattr(self, field.name).to(device)
                                for field in fields(self)})

    def CheckDevice(self, target):
        if target.device != self.device:
            raise ValueError(f"The atomic data is on the device {self.device}, but "
                             f"the mesh is on {target.device}.")

def _RomanNumeral(number):
    out = []
    for value, symbol in ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while number >= value:
            out.append(symbol)
            number -= value
    return "".join(out)

def _HydrogenicTable(rows):
    labels = [f"{_Z_TO_SYMBOL.get(Z, 'Z' + str(Z))} {_RomanNumeral(stage + 1)}"
              for Z, stage, _, _ in rows]
    lines = ["The loader used hydrogenic cross sections for levels without "
             "photoionization data (ion: levels with hydrogenic data / all levels):"]
    lines += [f"  {label}: {n_hydrogenic} / {n_levels}"
              for label, (_, _, n_hydrogenic, n_levels) in zip(labels, rows)]
    return "\n".join(lines)

def _TableRowOfLines(table_lower, table_upper, line_lower, line_upper, n_levels):
    """
    Match the lines of one ion with the rows of a table that gives the lower
    level and the upper level of each row.

    Returns
    -------
    has_row : np.ndarray
        (n_lines,) bool.  True for a line that has a row in the table.
    row : np.ndarray
        (number of True values in has_row,) row of each of these lines.
    """
    table_key = table_lower * n_levels + table_upper
    line_key = line_lower * n_levels + line_upper
    order = np.argsort(table_key)
    sorted_key = table_key[order]
    position = np.clip(np.searchsorted(sorted_key, line_key), 0, sorted_key.size - 1)
    has_row = sorted_key[position] == line_key
    return has_row, order[position[has_row]]

def LoadAtomicData(path, composition, device=None):
    """
    Load the atomic data of the elements of a composition.

    Parameters
    ----------
    path : str
        HDF5 file of the atomic database.  The file has one group "Z/stage"
        for each ion.
    composition : Composition
        The loader reads the elements of this composition.
    device : torch device, optional
        Device of the tensors.  The default is the device of
        radpy.settings.

    Returns
    -------
    AtomicData
    """
    device = stg.ResolveDevice(device)
    dtype = stg.DTYPE
    elements = [int(Z) for Z in composition.elements]
    level_energy_parts, level_weight_parts, level_table_parts = [], [], []
    line_lower_parts, line_upper_parts, line_ion_parts = [], [], []
    line_nu_parts, line_A_parts, line_cross_section_parts = [], [], []
    bound_free_nu_parts, bound_free_sigma_parts, bound_free_start = [], [], [0]
    collision_row_parts, collision_strength_parts = [], []
    n_collision_rows = 0
    ionization_row_parts, ionization_strength_parts = [], []
    n_ionization_rows = 0
    nonthermal_ion_row, nonthermal_sigma_parts, nonthermal_cdf_parts = [], [], []
    nonthermal_line_row_parts, nonthermal_excitation_parts = [], []
    n_nonthermal_excitation_rows = 0
    hydrogenic_rows = []
    ion_Z, ion_stage, ion_potential = [], [], []
    ion_level_start, ion_line_start = [0], [0]
    n_levels_total = 0
    n_lines_total = 0
    n_bound_free_points = 0

    with h5py.File(path, "r") as file:
        # Grids of the tables for the fast electrons.  A database without the
        # group "nonthermal" has no such tables
        nonthermal = file.get("nonthermal")
        nonthermal_grids = {name: (nonthermal[name][:] if nonthermal is not None
                                   else np.zeros(0)) for name in ("u", "x", "exc_u")}
        Z_in_file = sorted(int(key) for key in file.keys() if key.isdigit())
        for Z in [Z for Z in Z_in_file if Z in elements]:
            stages = sorted(int(key) for key in file[str(Z)].keys() if key.isdigit())
            for stage in stages:
                group = file[f"{Z}/{stage}"]
                potential = float(group["ion_chi"][()])
                level_energy = group["level_E"][:]
                level_weight = group["level_g"][:]
                level_table_id = group["level_cs"][:].astype(np.int64)
                n_levels = len(level_energy)

                # Remove the levels above the ionization potential
                # (autoionizing levels)
                keep_level = level_energy < potential
                if int(keep_level.sum()) < n_levels:
                    old_to_new = np.full(n_levels, -1, dtype=np.int64)
                    old_to_new[keep_level] = np.arange(int(keep_level.sum()))
                    level_energy = level_energy[keep_level]
                    level_weight = level_weight[keep_level]
                    level_table_id = level_table_id[keep_level]
                    n_levels = int(keep_level.sum())
                else:
                    old_to_new = None

                # Photoionization tables of this ion.  Levels with the same
                # table id share one table
                photoionization = group.get("photoion_data", None)
                level_table = np.full(n_levels, -1, dtype=np.int64)
                if photoionization is not None:
                    table_of_id = {}
                    for level, table_id in enumerate(level_table_id):
                        key = f"cs_{int(table_id)}"
                        if table_id < 0 or key not in photoionization:
                            continue
                        if table_id in table_of_id:
                            level_table[level] = table_of_id[table_id]
                            continue
                        energy_eV = photoionization[key]["E"][:]
                        if energy_eV.size == 0:
                            continue
                        bound_free_nu_parts.append(tch.as_tensor(
                            energy_eV * cst.ev2erg / cst.h_planck, dtype=dtype))
                        bound_free_sigma_parts.append(tch.as_tensor(
                            photoionization[key]["sigma"][:], dtype=dtype))
                        n_bound_free_points += int(energy_eV.size)
                        bound_free_start.append(n_bound_free_points)
                        table_of_id[table_id] = len(bound_free_start) - 2
                        level_table[level] = table_of_id[table_id]

                # Hydrogenic cross sections of Karzas and Latter for the
                # levels without a table
                no_table = np.nonzero(level_table < 0)[0]
                if no_table.size:
                    binding_energy = (potential - level_energy[no_table]) * cst.ev2erg
                    nu_threshold = binding_energy / cst.h_planck
                    core_charge = stage + 1
                    n_effective = core_charge * np.sqrt(cst.Ry / binding_energy)
                    gaunt = GauntFactorBF(n_effective, _HYDROGENIC_X)
                    omega = 2.0 * np.pi * nu_threshold[:, None] * _HYDROGENIC_X[None, :]
                    sigma = (_HYDROGENIC_SIGMA_COEFFICIENT * core_charge ** 4
                             / n_effective[:, None] ** 5 * gaunt / omega ** 3)
                    nu_table = nu_threshold[:, None] * _HYDROGENIC_X[None, :]
                    bound_free_nu_parts.append(tch.as_tensor(nu_table.reshape(-1), dtype=dtype))
                    bound_free_sigma_parts.append(tch.as_tensor(sigma.reshape(-1), dtype=dtype))
                    first_table = len(bound_free_start) - 1
                    n_x = _HYDROGENIC_X.size
                    bound_free_start.extend(
                        (n_bound_free_points + n_x * np.arange(1, no_table.size + 1)).tolist())
                    n_bound_free_points += no_table.size * n_x
                    level_table[no_table] = first_table + np.arange(no_table.size)
                    hydrogenic_rows.append((Z, stage, int(no_table.size), n_levels))
                level_table_parts.append(tch.as_tensor(level_table, dtype=tch.long))

                # Lines.  A line whose lower or upper level was removed is
                # removed, and the others get the new level indices
                lower = group["line_l"][:].astype(np.int64)
                upper = group["line_u"][:].astype(np.int64)
                einstein_A = group["line_A"][:]
                if old_to_new is not None:
                    lower, upper = old_to_new[lower], old_to_new[upper]
                    keep_line = (lower >= 0) & (upper >= 0)
                    lower, upper, einstein_A = lower[keep_line], upper[keep_line], \
                        einstein_A[keep_line]
                lower = tch.as_tensor(lower, dtype=tch.long)
                upper = tch.as_tensor(upper, dtype=tch.long)
                einstein_A = tch.as_tensor(einstein_A, dtype=dtype)
                energy = tch.as_tensor(level_energy, dtype=dtype)
                weight = tch.as_tensor(level_weight, dtype=dtype)
                nu = (energy[upper] - energy[lower]) * cst.ev2erg / cst.h_planck
                valid = (nu > 0) & tch.isfinite(nu) & tch.isfinite(einstein_A)
                lower, upper, einstein_A, nu = lower[valid], upper[valid], \
                    einstein_A[valid], nu[valid]
                # Integral of the cross section: (g_u / g_l) lambda^2 A_ul / (8 pi)
                wavelength = cst.c_light / nu
                cross_section = (wavelength * wavelength * (weight[upper] / weight[lower])
                                 / (8.0 * np.pi) * einstein_A)
                valid = tch.isfinite(cross_section)
                lower, upper, einstein_A, nu, cross_section = lower[valid], upper[valid], \
                    einstein_A[valid], nu[valid], cross_section[valid]

                # Collision strengths, with the same change of the level
                # indices as the lines
                n_lines = int(lower.numel())
                collision_row = np.full(n_lines, -1, dtype=np.int64)
                if "col_lo" in group and group["col_lo"].shape[0] > 0 and n_lines > 0:
                    collision_lower = group["col_lo"][:].astype(np.int64)
                    collision_upper = group["col_up"][:].astype(np.int64)
                    collision_T = group["col_T"][:]
                    strength = group["col_Omega"][:]
                    if old_to_new is not None:
                        collision_lower = old_to_new[collision_lower]
                        collision_upper = old_to_new[collision_upper]
                        keep = (collision_lower >= 0) & (collision_upper >= 0)
                        collision_lower, collision_upper, strength = \
                            collision_lower[keep], collision_upper[keep], strength[keep]
                    if collision_lower.size:
                        found, rows = _TableRowOfLines(collision_lower, collision_upper,
                                                       lower.numpy(), upper.numpy(), n_levels)
                        if rows.size:
                            log10_T = np.log10(np.clip(collision_T, 1.0, None))
                            on_grid = np.stack(
                                [np.interp(_COLLISION_LOG10_T, log10_T, strength[row])
                                 for row in rows], axis=0)
                            collision_row[found] = n_collision_rows + np.arange(rows.size)
                            collision_strength_parts.append(tch.as_tensor(on_grid, dtype=dtype))
                            n_collision_rows += int(rows.size)
                collision_row_parts.append(tch.as_tensor(collision_row, dtype=tch.long))

                # Collision strengths of the ionization of each level, with the
                # same change of the level indices
                ionization_row = np.full(n_levels, -1, dtype=np.int64)
                if "ci_lo" in group and group["ci_lo"].shape[0] > 0:
                    ionization_level = group["ci_lo"][:].astype(np.int64)
                    strength = group["ci_Omega"][:]
                    if old_to_new is not None:
                        ionization_level = old_to_new[ionization_level]
                        keep = ionization_level >= 0
                        ionization_level, strength = ionization_level[keep], strength[keep]
                    if ionization_level.size:
                        log10_T = np.log10(np.clip(group["ci_T"][:], 1.0, None))
                        on_grid = np.stack(
                            [np.interp(_COLLISION_LOG10_T, log10_T, row) for row in strength],
                            axis=0)
                        ionization_row[ionization_level] = (n_ionization_rows
                                                            + np.arange(ionization_level.size))
                        ionization_strength_parts.append(tch.as_tensor(on_grid, dtype=dtype))
                        n_ionization_rows += int(ionization_level.size)
                ionization_row_parts.append(tch.as_tensor(ionization_row, dtype=tch.long))

                # Ionization by fast electrons: the cross section and the
                # distribution of the energy of the secondary electron
                if (nonthermal is not None and "nt_ion_sigma" in group
                        and "nt_sec_cdf" in group):
                    nonthermal_ion_row.append(len(nonthermal_sigma_parts))
                    nonthermal_sigma_parts.append(tch.as_tensor(
                        group["nt_ion_sigma"][:], dtype=dtype)[None, :])
                    nonthermal_cdf_parts.append(tch.as_tensor(
                        group["nt_sec_cdf"][:], dtype=dtype)[None, :, :])
                else:
                    nonthermal_ion_row.append(-1)

                # Excitation by fast electrons: the cross section of each line
                # of the table, with the same change of the level indices as
                # the lines
                nonthermal_line_row = np.full(n_lines, -1, dtype=np.int64)
                if (nonthermal is not None and "nt_exc_lo" in group
                        and group["nt_exc_lo"].shape[0] > 0 and n_lines > 0):
                    excitation_lower = group["nt_exc_lo"][:].astype(np.int64)
                    excitation_upper = group["nt_exc_up"][:].astype(np.int64)
                    sigma = group["nt_exc_sigma"][:]
                    if old_to_new is not None:
                        excitation_lower = old_to_new[excitation_lower]
                        excitation_upper = old_to_new[excitation_upper]
                        keep = (excitation_lower >= 0) & (excitation_upper >= 0)
                        excitation_lower, excitation_upper, sigma = \
                            excitation_lower[keep], excitation_upper[keep], sigma[keep]
                    if excitation_lower.size:
                        found, rows = _TableRowOfLines(excitation_lower, excitation_upper,
                                                       lower.numpy(), upper.numpy(), n_levels)
                        if rows.size:
                            nonthermal_line_row[found] = (n_nonthermal_excitation_rows
                                                          + np.arange(rows.size))
                            nonthermal_excitation_parts.append(
                                tch.as_tensor(sigma[rows], dtype=dtype))
                            n_nonthermal_excitation_rows += int(rows.size)
                nonthermal_line_row_parts.append(tch.as_tensor(nonthermal_line_row,
                                                               dtype=tch.long))

                level_energy_parts.append(energy)
                level_weight_parts.append(weight)
                line_lower_parts.append(lower + n_levels_total)
                line_upper_parts.append(upper + n_levels_total)
                line_ion_parts.append(tch.full((n_lines,), len(ion_Z), dtype=tch.long))
                line_nu_parts.append(nu)
                line_A_parts.append(einstein_A)
                line_cross_section_parts.append(cross_section)
                n_lines_total += n_lines
                n_levels_total += n_levels
                ion_Z.append(Z)
                ion_stage.append(stage)
                ion_potential.append(potential)
                ion_level_start.append(n_levels_total)
                ion_line_start.append(n_lines_total)

    if hydrogenic_rows:
        _log.info(_HydrogenicTable(hydrogenic_rows))

    def Concatenate(parts, part_dtype):
        if len(parts) == 0:
            return tch.empty(0, device=device, dtype=part_dtype)
        return tch.cat(parts, dim=0).to(device=device, dtype=part_dtype)

    def ConcatenateRows(parts, row_shape=(_COLLISION_LOG10_T.size,)):
        if len(parts) == 0:
            return tch.zeros((0,) + tuple(row_shape), device=device, dtype=dtype)
        return tch.cat(parts, dim=0).to(device=device, dtype=dtype)

    # The table has one more column than the largest stage, so that the
    # stage above the last ion in the data (the bare nucleus) has a column
    Z_max = max(elements)
    stage_max = max(ion_stage) if ion_stage else 0
    ion_index = -np.ones((Z_max + 1, stage_max + 2), dtype=np.int64)
    for ion, (Z, stage) in enumerate(zip(ion_Z, ion_stage)):
        ion_index[Z, stage] = ion
    element_position = {Z: position for position, Z in enumerate(elements)}
    return AtomicData(
        elements=tch.tensor(elements, device=device, dtype=tch.long),
        level_energy=Concatenate(level_energy_parts, dtype),
        level_weight=Concatenate(level_weight_parts, dtype),
        level_bound_free_table=Concatenate(level_table_parts, tch.long),
        line_lower_level=Concatenate(line_lower_parts, tch.long),
        line_upper_level=Concatenate(line_upper_parts, tch.long),
        line_ion=Concatenate(line_ion_parts, tch.long),
        line_nu=Concatenate(line_nu_parts, dtype),
        line_A=Concatenate(line_A_parts, dtype),
        line_cross_section=Concatenate(line_cross_section_parts, dtype),
        ion_Z=tch.tensor(ion_Z, device=device, dtype=tch.long),
        ion_stage=tch.tensor(ion_stage, device=device, dtype=tch.long),
        ion_element=tch.tensor([element_position[Z] for Z in ion_Z], device=device,
                               dtype=tch.long),
        ion_potential=tch.tensor(ion_potential, device=device, dtype=dtype),
        ion_level_start=tch.tensor(ion_level_start, device=device, dtype=tch.long),
        ion_line_start=tch.tensor(ion_line_start, device=device, dtype=tch.long),
        ion_index=tch.as_tensor(ion_index, device=device, dtype=tch.long),
        bound_free_nu=Concatenate(bound_free_nu_parts, dtype),
        bound_free_sigma=Concatenate(bound_free_sigma_parts, dtype),
        bound_free_start=tch.tensor(bound_free_start, device=device, dtype=tch.long),
        line_collision_row=Concatenate(collision_row_parts, tch.long),
        collision_strength=ConcatenateRows(collision_strength_parts),
        collision_log10_T=tch.as_tensor(_COLLISION_LOG10_T, device=device, dtype=dtype),
        level_ionization_collision_row=Concatenate(ionization_row_parts, tch.long),
        ionization_collision_strength=ConcatenateRows(ionization_strength_parts),
        nonthermal_ionization_u=tch.as_tensor(nonthermal_grids["u"], device=device,
                                              dtype=dtype),
        nonthermal_share=tch.as_tensor(nonthermal_grids["x"], device=device, dtype=dtype),
        ion_nonthermal_row=tch.tensor(nonthermal_ion_row, device=device, dtype=tch.long),
        nonthermal_ionization_sigma=ConcatenateRows(
            nonthermal_sigma_parts, (nonthermal_grids["u"].size,)),
        nonthermal_secondary_cdf=ConcatenateRows(
            nonthermal_cdf_parts, (nonthermal_grids["u"].size, nonthermal_grids["x"].size)),
        nonthermal_excitation_u=tch.as_tensor(nonthermal_grids["exc_u"], device=device,
                                              dtype=dtype),
        line_nonthermal_row=Concatenate(nonthermal_line_row_parts, tch.long),
        nonthermal_excitation_sigma=ConcatenateRows(
            nonthermal_excitation_parts, (nonthermal_grids["exc_u"].size,)))
