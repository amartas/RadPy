import math
import torch as tch
from .. import constants as cst
from .. import settings as stg
from ..Operator import Operator
from ..kokkos.Library import PointerKeeper
from ..mesh import StandardFields as fld
from ..mesh.Blocks import CellsPerBlock
from ..utils.root_solving import RootReport, ReportRootSolve
from . import Kernel
from .Occupation import HOLTSMARK_FIELD_COEFFICIENT, HoltsmarkTable

# The lower end of the n_e bracket [cm^-3]
N_E_FLOOR = 1e-3
# |residual| at convergence, and |residual| at a bracket end below which
# that end is the root
_RESIDUAL_TOLERANCE = 0.0
_BOUNDARY_TOLERANCE = 1e-30

class LTE(Operator):
    """
    Populations in local thermodynamic equilibrium.

    The operator finds:

    - the electron density from charge conservation (a Brent root solve in a
      Kokkos kernel)
    - the ion fractions from the Saha equation
    - the level populations from the Boltzmann distribution

    The partition functions include the occupation probability of Hummer
    and Mihalas (1988).

    The occupation probability depends on n_e, so the operator does these
    steps:

    1. It computes the partition functions with gas.n_e of the mesh at the
       start of the call.
    2. It finds the new n_e with them.
    3. It computes the final partition functions and populations with the
       new n_e.

    A cell with n_e = 0 at the start uses one electron for each atom.

    Parameters
    ----------
    atomic_data : AtomicData
    n_e_max_iter : int
        Iteration limit of the root solve.
    n_e_xtol : float
        Relative width of the bracket in ln(n_e) at convergence.
    saha_extra_stage : bool
        Permit one bare stage above the last ion of each element in the
        data.  The ionization potential of the last ion gives its population.

    Notes
    -----
    Reads:

    - gas.T_gas
    - gas.density
    - gas.mass_fraction
    - gas.n_e (as the start value)

    Writes:

    - gas.n_e
    - gas.ion_fraction
    - gas.level_population
    - gas.number_density

    The operator defines these axes:

    - "elements"
    - "ion_stages"
    - "levels"
    """
    reads = (fld.T_GAS, fld.DENSITY, fld.MASS_FRACTION)
    writes = (fld.N_E, fld.ION_FRACTION, fld.LEVEL_POPULATION, fld.NUMBER_DENSITY)

    def __init__(self, atomic_data, n_e_max_iter=80, n_e_xtol=1e-8, saha_extra_stage=False):
        self.atomic_data = atomic_data
        self.n_e_max_iter = int(n_e_max_iter)
        self.n_e_xtol = float(n_e_xtol)
        self.saha_extra_stage = bool(saha_extra_stage)
        data = atomic_data
        device = data.device
        # Level layout
        self.level_ion = data.level_ion.contiguous()
        self.level_ion_potential = (data.ion_potential[self.level_ion]
                                    * cst.ev2erg).contiguous()
        # A bound electron of the ion stage s sees the charge s + 1
        self.level_core_charge = (data.ion_stage[self.level_ion] + 1).to(stg.DTYPE)
        # Saha tables for each (element, stage)
        self.stage_ions = data.StageIons().contiguous()
        self.stage_valid = self.stage_ions >= 0
        n_elements, n_stages = self.stage_ions.shape
        stage = tch.arange(n_stages, device=device)
        # The fractions can go to the stages in the data and to the bare
        # nucleus
        allowed = self.stage_valid | (data.elements[:, None] == stage[None, :])
        if self.saha_extra_stage:
            top_stage = (self.stage_valid * stage[None, :]).amax(dim=1)
            allowed |= ((stage[None, :] == (top_stage + 1)[:, None])
                        & ((top_stage + 1) <= data.elements)[:, None])
        self.stage_allowed = allowed
        self.stage_potential = tch.full((n_elements, n_stages), float("inf"),
                                        device=device, dtype=stg.DTYPE)
        self.stage_potential[self.stage_valid] = (
            data.ion_potential[self.stage_ions[self.stage_valid]] * cst.ev2erg)
        self.holtsmark_beta, self.holtsmark_Q = HoltsmarkTable(device)
        self.last_report = None

    def Prepare(self, mesh):
        self.atomic_data.CheckDevice(mesh)
        if mesh.composition is None:
            raise ValueError("The LTE operator needs a composition "
                             "(mesh.AttachComposition).")
        mesh_elements = [int(Z) for Z in mesh.composition.elements]
        if mesh_elements != self.atomic_data.elements.tolist():
            raise ValueError(
                f"The atomic data has the elements {self.atomic_data.elements.tolist()}, "
                f"but the composition of the mesh has {mesh_elements}.")
        mesh.DefineAxis("elements", self.atomic_data.n_elements)
        mesh.DefineAxis("ion_stages", self.atomic_data.n_stages)
        mesh.DefineAxis("levels", self.atomic_data.n_levels)
        super().Prepare(mesh)

    def BytesPerCell(self):
        """Temporary memory of the operator for one cell [bytes]."""
        data = self.atomic_data
        return 8 * (2 * data.n_levels + 2 * data.n_ions
                    + 12 * data.n_elements * data.n_stages)

    def __call__(self, mesh):
        """
        Compute the populations of a mesh or of a block of a mesh.

        Returns
        -------
        None
        """
        self.Prepare(mesh)
        reports = []
        for block in mesh.Blocks(CellsPerBlock(mesh, self.BytesPerCell())):
            reports.append(self.Compute(block))
        self.last_report = reports
        ReportRootSolve("n_e", reports, self.n_e_max_iter, self.n_e_xtol)

    def PartitionFunctions(self, block, want_levels):
        """
        Partition function of each ion at gas.T_gas and gas.n_e of the block.

        Returns
        -------
        partition_function : tch.Tensor
            (n_cells, n_ions)
        level_population : tch.Tensor or None
            (n_cells, n_levels) population of each level as a fraction of
            its ion, when `want_levels` is true.
        """
        data = self.atomic_data
        device = block.device
        n_cells = block.n_cells
        keep = PointerKeeper()
        args = Kernel.AtomicPartitionArgs()
        args.level_energy = keep(data.level_energy, tch.float64)
        args.level_weight = keep(data.level_weight, tch.float64)
        args.level_ion_potential = keep(self.level_ion_potential, tch.float64)
        args.level_core_charge = keep(self.level_core_charge, tch.float64)
        args.ion_level_start = keep(data.ion_level_start, tch.int64)
        args.level_ion = keep(self.level_ion, tch.int64)
        args.T_gas = keep(block.gas.T_gas, tch.float64)
        args.number_density = keep(block.gas.number_density, tch.float64)
        args.n_e = keep(block.gas.n_e, tch.float64)
        args.holtsmark_beta = keep(self.holtsmark_beta, tch.float64)
        args.holtsmark_Q = keep(self.holtsmark_Q, tch.float64)
        args.n_holtsmark = int(self.holtsmark_beta.numel())
        args.n_cells = n_cells
        args.n_ions = data.n_ions
        args.n_levels = data.n_levels
        args.ev2erg = cst.ev2erg
        args.kB = cst.kB
        args.e_charge = cst.e_charge
        args.Ry = cst.Ry
        args.a_bohr = cst.a_bohr
        args.holtsmark_field_coefficient = HOLTSMARK_FIELD_COEFFICIENT
        args.want_levels = int(bool(want_levels))
        partition_function = tch.empty((n_cells, data.n_ions), device=device,
                                       dtype=tch.float64)
        args.partition_function = partition_function.data_ptr()
        level_population = None
        if want_levels:
            level_population = tch.empty((n_cells, data.n_levels), device=device,
                                         dtype=tch.float64)
            args.level_population = level_population.data_ptr()
        Kernel.Partition(args, device)
        return partition_function, level_population

    def SolveElectronDensity(self, block, n_element, partition_function):
        """
        ln(n_e) of charge conservation for each cell of the block at fixed
        partition functions.

        Returns
        -------
        log_n_e : tch.Tensor
            (n_cells,)
        report : RootReport
        """
        data = self.atomic_data
        device = block.device
        n_cells = block.n_cells
        n_elements, n_stages = self.stage_ions.shape
        # The bracket goes from the floor to the density of a fully ionized gas
        n_e_full = (n_element * data.elements[None, :].to(stg.DTYPE)).sum(dim=1)
        log_n_e_low = tch.full((n_cells,), math.log(N_E_FLOOR), device=device,
                               dtype=stg.DTYPE)
        log_n_e_high = tch.log(n_e_full.clamp_min(1.0))
        keep = PointerKeeper()
        args = Kernel.AtomicElectronDensityArgs()
        args.T_gas = keep(block.gas.T_gas, tch.float64)
        args.n_element = keep(n_element, tch.float64)
        args.partition_function = keep(partition_function, tch.float64)
        args.ion_of_stage = keep(self.stage_ions, tch.int64)
        args.stage_potential = keep(self.stage_potential, tch.float64)
        args.stage_allowed = keep(self.stage_allowed.to(tch.int8), tch.int8)
        args.log_n_e_low = keep(log_n_e_low, tch.float64)
        args.log_n_e_high = keep(log_n_e_high, tch.float64)
        args.n_cells = n_cells
        args.n_elements = int(n_elements)
        args.n_stages = int(n_stages)
        args.n_ions = data.n_ions
        args.h_planck = cst.h_planck
        args.m_e = cst.m_e
        args.kB = cst.kB
        args.max_iter = self.n_e_max_iter
        args.x_tolerance = self.n_e_xtol
        args.residual_tolerance = _RESIDUAL_TOLERANCE
        args.boundary_tolerance = _BOUNDARY_TOLERANCE
        log_n_e = tch.empty((n_cells,), device=device, dtype=tch.float64)
        flags = tch.empty((n_cells, 8), device=device, dtype=tch.int8)
        diagnostics = tch.empty((n_cells, 5), device=device, dtype=tch.float64)
        args.log_n_e = log_n_e.data_ptr()
        args.flags = flags.data_ptr()
        args.diagnostics = diagnostics.data_ptr()
        n_iterations = Kernel.ElectronDensity(args, device)
        return log_n_e, RootReport(flags, diagnostics, n_iterations)

    def SahaFractions(self, block, partition_function):
        """
        (n_cells, n_elements, n_stages) fraction of each element in each ion
        stage from the Saha equation at gas.T_gas and gas.n_e of the block.
        """
        device = block.device
        n_cells = block.n_cells
        n_elements, n_stages = self.stage_ions.shape
        T_gas = block.gas.T_gas[:, None, None]
        n_e = block.gas.n_e[:, None, None]
        stage_partition = tch.ones((n_cells, n_elements, n_stages), device=device,
                                   dtype=stg.DTYPE)
        stage_partition[:, self.stage_valid] = partition_function[
            :, self.stage_ions[self.stage_valid]]
        thermal_wavelength = cst.h_planck / tch.sqrt(2.0 * math.pi * cst.m_e * cst.kB * T_gas)
        # ln of the Saha factor: ln(2 / (n_e lambda^3)) - chi / kT
        log_factor = (math.log(2.0) - tch.log(n_e.clamp_min(1e-30))
                      - 3.0 * tch.log(thermal_wavelength)
                      - self.stage_potential[None, :, :] / (cst.kB * T_gas))
        factor = tch.exp(log_factor.clamp(min=-500.0, max=500.0))
        # Ratio n_(s+1) / n_s with the potential of the lower stage s
        ratio = factor[:, :, :-1] * (stage_partition[:, :, 1:] / stage_partition[:, :, :-1])
        log_cumulative = tch.cumsum(tch.log(ratio.clamp_min(1e-300)), dim=-1)
        log_fraction = tch.cat([tch.zeros_like(log_cumulative[:, :, :1]), log_cumulative],
                               dim=-1)
        log_fraction = log_fraction.masked_fill(~self.stage_allowed[None, :, :],
                                                float("-inf"))
        log_fraction = log_fraction - tch.logsumexp(log_fraction, dim=-1, keepdim=True)
        return tch.exp(log_fraction)

    def Compute(self, block):
        """Compute the populations of one block.  Returns the RootReport."""
        composition = block.composition
        composition.WriteNumberDensity(block)
        n_element = composition.ElementNumberDensity(block)
        n_e_start = block.gas.n_e
        block.gas.n_e = tch.where(n_e_start > 0.0, n_e_start, block.gas.number_density)
        partition_function, _ = self.PartitionFunctions(block, want_levels=False)
        log_n_e, report = self.SolveElectronDensity(block, n_element, partition_function)
        block.gas.n_e = tch.exp(log_n_e)
        partition_function, level_population = self.PartitionFunctions(block,
                                                                       want_levels=True)
        block.gas.level_population = level_population
        block.gas.ion_fraction = self.SahaFractions(block, partition_function)
        return report
