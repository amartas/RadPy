import torch as tch
from ... import constants as cst
from ...atomic import CollisionStrength as col
from ...atomic.LineTable import LineTable
from ...kokkos.Library import PointerKeeper
from ...mesh import StandardFields as fld
from ..Opacity import OpacityComponent
from . import Kernel

class BoundBound_Sobolev(OpacityComponent):
    """
    Bound-bound opacity of a homologous flow in the Sobolev approximation,
    as the expansion opacity of Eastman and Pinto (1993).

    Each line gives (1 - exp(-tau)) nu / (c t dnu) to the bin of its rest
    frequency, where tau is the Sobolev optical depth.  The fraction
    line_epsilon of a line interaction is absorption, and the remainder is
    scattering.

    The component also writes the fields that a transport operator needs to
    move radiation through each line (line resonances and downbranching):

    - the part of the opacity that comes from the lines
    - the number density of each level
    - the absorption fraction of the lines of each upper level

    The table of the lines is the coordinate of the mesh axis "lines".

    Parameters
    ----------
    atomic_data : AtomicData
    line_epsilon : float or "collisional"
        A constant fraction in [0, 1], or "collisional" for the probability
        that a collision deexcites the upper level before a photon escapes.

    Notes
    -----
    Writes:

    - opacity.alpha_abs_line
    - opacity.alpha_scat_line
    - opacity.level_number_density
    - opacity.line_epsilon

    The component defines the axes "lines" and "line_upper_levels".
    This component gives an error on a static mesh, because the Sobolev
    optical depth needs the velocity gradient of a homologous flow.
    """
    reads = (fld.LEVEL_POPULATION, fld.ION_FRACTION, fld.N_E, fld.T_GAS, fld.DENSITY,
             fld.MASS_FRACTION)
    writes = (fld.ALPHA_ABS_LINE, fld.ALPHA_SCAT_LINE, fld.LEVEL_NUMBER_DENSITY,
              fld.LINE_EPSILON)

    def __init__(self, atomic_data, line_epsilon=1.0):
        self.atomic_data = atomic_data
        if line_epsilon == "collisional":
            self.epsilon_mode, self.epsilon_constant = 2, 0.0
        elif isinstance(line_epsilon, str):
            raise ValueError(f"line_epsilon must be a number or 'collisional', but it "
                             f"is {line_epsilon!r}.")
        elif float(line_epsilon) >= 1.0:
            self.epsilon_mode, self.epsilon_constant = 0, 1.0
        else:
            self.epsilon_mode = 1
            self.epsilon_constant = min(max(float(line_epsilon), 0.0), 1.0)
        self.line_epsilon = line_epsilon
        self._line_tables = {}
        device = atomic_data.device
        # Element and ion stage of each level, for the number density of the
        # levels
        level_ion = atomic_data.level_ion
        self.level_element = atomic_data.ion_element[level_ion].contiguous()
        self.level_stage = atomic_data.ion_stage[level_ion].contiguous()
        self._gaunt_tables = col.GauntTables(device)

    def Prepare(self, mesh):
        self.atomic_data.CheckDevice(mesh)
        if mesh.flow.kind != "homologous":
            raise ValueError(
                "BoundBound_Sobolev needs a homologous mesh.  The Sobolev optical "
                f"depth has no definition for a {mesh.flow.kind} flow.")
        if mesh.spectrum is None:
            raise ValueError("BoundBound_Sobolev needs a frequency grid "
                             "(mesh.AttachSpectrum).")
        table = self.LineTable(mesh.spectrum)
        mesh.DefineAxis("lines", table.n_lines, coordinate=table)
        mesh.DefineAxis("line_upper_levels", table.n_upper, coordinate=table)
        super().Prepare(mesh)

    def BytesPerCell(self, mesh):
        n_upper = self.LineTable(mesh.spectrum).n_upper
        return 8 * (4 * mesh.spectrum.n_bins + n_upper + self.atomic_data.n_elements
                    + 3 * self.atomic_data.n_levels)

    def LineTable(self, spectrum):
        """
        The table of the lines in the range of a frequency grid (a
        LineTable).  The component makes the table one time for each grid.
        """
        table = self._line_tables.get(spectrum)
        if table is None:
            table = self._line_tables[spectrum] = LineTable(self.atomic_data, spectrum)
        return table

    def LevelNumberDensity(self, block, n_element):
        """
        (n_cells, n_levels) number density of the atoms in each level
        [cm^-3].  It is the product of:

        - the number density of the element
        - the fraction of the element in the ion stage
        - the fraction of the ion in the level
        """
        ion_fraction = block.gas.ion_fraction
        return (n_element[:, self.level_element]
                * ion_fraction[:, self.level_element, self.level_stage]
                * block.gas.level_population)

    @tch.no_grad()
    def Compute(self, block):
        data = self.atomic_data
        spectrum = block.spectrum
        table = self.LineTable(spectrum)
        device = block.device
        n_cells, n_bins = block.n_cells, spectrum.n_bins
        alpha_abs = tch.zeros((n_cells, n_bins), device=device, dtype=tch.float64)
        alpha_scat = tch.zeros((n_cells, n_bins), device=device, dtype=tch.float64)
        n_element = block.composition.ElementNumberDensity(block)
        block.opacity.level_number_density = self.LevelNumberDensity(
            block, n_element).to(tch.float32)
        if table.n_lines == 0:
            block.opacity.alpha_abs_line = 0.0
            block.opacity.alpha_scat_line = 0.0
            return alpha_abs, alpha_scat, None
        keep = PointerKeeper()
        args = Kernel.OpacitySobolevArgs()
        args.line_nu = keep(table.line_nu, tch.float64)
        args.line_cross_section = keep(table.line_cross_section, tch.float64)
        args.line_element = keep(table.line_element, tch.int16)
        args.line_stage = keep(table.line_stage, tch.int16)
        args.line_lower_level = keep(table.line_lower_level, tch.int32)
        args.line_lower_weight = keep(table.line_lower_weight, tch.float64)
        args.bin_line_start = keep(table.bin_line_start, tch.int64)
        args.n_lines = table.n_lines
        args.line_upper = keep(table.line_upper, tch.int32)
        args.upper_line_start = keep(table.upper_line_start, tch.int64)
        args.upper_lines = keep(table.upper_lines, tch.int32)
        args.n_upper = table.n_upper
        args.line_A = keep(table.line_A, tch.float64)
        args.upper_weight = keep(table.upper_weight, tch.float64)
        args.upper_level = keep(table.upper_level, tch.int32)
        args.line_collision_row = keep(table.line_collision_row, tch.int32)
        args.collision_strength = keep(data.collision_strength, tch.float64)
        args.collision_log10_T = keep(data.collision_log10_T, tch.float64)
        args.n_collision_T = int(data.collision_log10_T.numel())
        log_y, log_P_neutral, log_P_ion = self._gaunt_tables
        args.gaunt_log_y = keep(log_y, tch.float64)
        args.gaunt_log_P_neutral = keep(log_P_neutral, tch.float64)
        args.gaunt_log_P_ion = keep(log_P_ion, tch.float64)
        args.n_gaunt = int(log_y.numel())
        args.gaunt_y_low = col.GAUNT_Y[0]
        args.gaunt_y_high = col.GAUNT_Y[-1]
        args.bethe_coefficient = col.BETHE_COEFFICIENT
        args.collision_strength_floor = col.COLLISION_STRENGTH_FLOOR
        args.sqrt3_over_2pi = col.SQRT3_OVER_2PI
        args.euler_gamma = col.EULER_GAMMA
        args.gaunt_P_high_neutral = col.GAUNT_P_HIGH_NEUTRAL
        args.gaunt_P_high_ion = col.GAUNT_P_HIGH_ION
        args.collision_rate_coefficient = col.COLLISION_RATE_COEFFICIENT
        args.oscillator_per_cross_section = col.OSCILLATOR_PER_CROSS_SECTION
        args.Ry = cst.Ry
        ion_fraction = block.gas.ion_fraction
        args.n_element = keep(n_element, tch.float64)
        args.ion_fraction = keep(ion_fraction, tch.float64)
        args.level_population = keep(block.gas.level_population, tch.float64)
        args.T_gas = keep(block.gas.T_gas, tch.float64)
        args.n_e = keep(block.gas.n_e, tch.float64)
        args.dnu = keep(spectrum.dnu, tch.float64)
        args.n_cells = n_cells
        args.n_elements = int(n_element.shape[1])
        args.n_stages = int(ion_fraction.shape[2])
        args.n_levels = int(block.gas.level_population.shape[1])
        args.n_bins = n_bins
        args.h_planck = cst.h_planck
        args.kB = cst.kB
        args.c_light = cst.c_light
        args.t_expansion = float(block.t)
        args.epsilon_mode = self.epsilon_mode
        args.epsilon_constant = self.epsilon_constant
        if self.epsilon_mode == 2:
            deexcitation_probability = tch.empty((n_cells, table.n_upper),
                                                 device=device, dtype=tch.float64)
            args.deexcitation_probability = keep(deexcitation_probability, tch.float64)
        args.alpha_abs = alpha_abs.data_ptr()
        args.alpha_scat = alpha_scat.data_ptr()
        Kernel.Sobolev(args, device)
        block.opacity.alpha_abs_line = alpha_abs
        block.opacity.alpha_scat_line = alpha_scat
        if self.epsilon_mode == 2:
            block.opacity.line_epsilon = deexcitation_probability
        else:
            block.opacity.line_epsilon = self.epsilon_constant
        return alpha_abs, alpha_scat, None
