from concurrent.futures import ThreadPoolExecutor
import copy
import logging
import math
import torch as tch
from ... import settings as stg
from ...Operator import Operator
from ...kokkos import Library
from ...mesh import StandardFields as fld
from ...mesh.Blocks import BlockMirror, CellsPerBlock
from ...utils.root_solving import RootReport, ReportRootSolve, SecantBracket
from ..LTE import LTE, N_E_FLOOR
from ..Occupation import OccupationProbability
from .Cells import Cells
from .Layout import Layout
from .Network import RateBlocks, SolveNetwork
from .Occupation import StateOccupation
from .processes import CollisionalRates, RadiativeRates

_log = logging.getLogger("radpy")

# Step control of the Newton steps on the escape probabilities.  A cell whose
# change did not decrease below _STEP_SHRINK times its last change uses half
# of its step, to a minimum of _STEP_MIN, and keeps that step for the
# remaining passes.  A step that increases again goes past the solution where
# the full step did, so the cell would alternate between two states
_STEP_SHRINK = 0.5
_STEP_MIN = 0.125
# Smallest first step of the n_e root solve in ln(n_e), so the second point
# is different from the first point
_FIRST_STEP_MIN = 1.0e-12

# Smallest number of blocks for each device.  The number of Newton steps is
# different from cell to cell, so the devices need different times for their
# blocks.  With more blocks than devices, a device that completes its block
# takes the next one
_BLOCKS_PER_DEVICE = 4

def _FixedPointStep(residual_start):
    """
    Length of the first step of the n_e root solve from its first residual
    1 - q / n_e.  The step goes to ln(q), where q is the electron density
    that the populations of the first point supply:
    ln(q) - ln(n_e) = ln(1 - residual).
    """
    return tch.log1p(-residual_start.clamp_max(0.9)).abs().clamp(_FIRST_STEP_MIN,
                                                                 math.log(10.0))

class NLTE(Operator):
    """
    Populations in statistical equilibrium (non-LTE).

    The operator solves the rate equations of each element for the number
    density of each level, and finds the electron density from charge
    conservation.  It reads and writes the same fields as the LTE operator,
    and it reads the fields of its rate processes in addition.  The default
    processes are the collisions with thermal electrons (CollisionalRates)
    and the radiative transitions (RadiativeRates), which read the
    radiation field of the mesh.  Two more processes are available for the
    list `processes`:

    - NonthermalRates: ionization and excitation by the fast electrons of
      the radioactive decay.  It reads the deposition rate of the gamma rays
      and of the leptons.
    - DielectronicRecombination

    The unknowns are the levels of the atomic data (Layout).  The rate
    equations use these rules:

    - An ionization goes into the ground state of the next ion, and a
      recombination comes from that ground state.
    - A rate into a level includes the occupation probability of that level
      (Hummer and Mihalas 1988), as in the partition functions of the LTE
      operator.  Thus the collisions alone give the populations of the LTE
      operator.

    The solve has two nested iterations.  For each trial electron density,
    a Kokkos kernel solves the linear rate equations with one LU
    factorization in 64-bit floats for each ion stage.  A secant root solve
    in ln(n_e) finds the electron density that is equal to the charge of
    the ions.  The Sobolev escape probability of a line depends on the
    populations, so each solve of the rate equations uses the linear
    expansion of the escape probabilities and is a Newton step.  After each
    root solve, the operator repeats the Newton steps at the new electron
    density until the populations stay the same.  The operator repeats the
    two parts for the cells that do not satisfy the two tolerances.

    The populations of the mesh at the start of the call are the first
    trial populations.  An element of a cell with gas.ion_fraction = 0 for
    all stages starts from the Saha-Boltzmann populations.  An element whose
    rate equations have no solution keeps its trial populations, and the
    operator writes a warning.

    Parameters
    ----------
    atomic_data : AtomicData
    processes : list of RateProcess, optional
        The processes of the rate equations.  The default is
        [CollisionalRates(), RadiativeRates()].
    fixed_n_e : bool
        Keep gas.n_e of the mesh.  The operator then does no root solve for
        the electron density.
    n_e_max_iter : int
        Iteration limit of the root solve.
    n_e_xtol : float
        Relative width of the bracket in ln(n_e) at convergence.
    n_rounds : int
        Largest number of repetitions of the root solve and the Newton
        steps.
    n_escape_passes : int
        Largest number of Newton steps on the escape probabilities at one
        electron density.
    population_tolerance : float
        Convergence limit for the change of the populations in one Newton
        step, as a fraction of the number density of the atoms of the cell,
        and for the relative charge residual 1 - q / n_e of the root solve.
    charge_tolerance_factor : float
        A cell is complete when its relative charge residual after the
        Newton steps is less than this factor times population_tolerance.
    saha_extra_stage : bool
        Permit one bare stage above the last ion of each element in the
        data, as in the LTE operator.
    devices : list of torch devices, optional
        The devices that solve the blocks of cells at the same time.  The
        first device must be the home device of the mesh.  The default is the
        home device only.  The objects in `processes` compute the blocks of
        the home device, and each other device has copies of them.  Thus a
        diagnostic of a process, for example
        NonthermalRates.last_block_rates, has the blocks of the home device
        only.

    Notes
    -----
    Reads:

    - gas.T_gas
    - gas.density
    - gas.mass_fraction
    - the fields of the processes.  For the default processes, these are
      radiation.J_nu, and radiation.J_blue when the mesh has it.
    - gas.n_e (as the start value)
    - gas.ion_fraction (as the start value)
    - gas.level_population (as the start value)

    Writes:

    - gas.n_e
    - gas.ion_fraction
    - gas.level_population
    - gas.number_density

    The operator defines these axes:

    - "elements"
    - "ion_stages"
    - "levels"

    A homologous mesh uses the Sobolev escape probability at the time
    mesh.t.  All other meshes use the escape probability 1.
    """
    writes = (fld.N_E, fld.ION_FRACTION, fld.LEVEL_POPULATION, fld.NUMBER_DENSITY)

    def __init__(self, atomic_data, processes=None, fixed_n_e=False, n_e_max_iter=80,
                 n_e_xtol=1e-8, n_rounds=6, n_escape_passes=12, population_tolerance=1e-6,
                 charge_tolerance_factor=10.0, saha_extra_stage=False, devices=None):
        self.processes = ([CollisionalRates(), RadiativeRates()] if processes is None
                          else list(processes))
        self.fixed_n_e = bool(fixed_n_e)
        self.n_e_max_iter = int(n_e_max_iter)
        self.n_e_xtol = float(n_e_xtol)
        self.n_rounds = int(n_rounds)
        self.n_escape_passes = int(n_escape_passes)
        self.population_tolerance = float(population_tolerance)
        self.charge_tolerance_factor = float(charge_tolerance_factor)
        self.saha_extra_stage = bool(saha_extra_stage)
        self.last_report = None
        self.last_n_passes = 0
        self.last_n_failed_cells = 0
        self._has_reported_no_solution = False
        self.devices = [tch.device(device) for device in devices or [atomic_data.device]]
        if self.devices[0] != atomic_data.device:
            raise ValueError(f"The first device must be the device of the atomic data "
                             f"({atomic_data.device}), but it is {self.devices[0]}.")
        self._MakeTables(atomic_data)
        # One more operator for each additional device.  Each operator has its
        # own tables and its own processes, so the host threads share no state
        self.workers = []
        for device in self.devices[1:]:
            worker = copy.copy(self)
            worker.processes = [copy.copy(process) for process in self.processes]
            for process, home in zip(worker.processes, self.processes):
                process.home = home
            worker._MakeTables(atomic_data.To(device))
            self.workers.append(worker)
        self.streams = [None] + [tch.cuda.Stream(device=device) for device in self.devices[1:]]

    def _MakeTables(self, atomic_data):
        """Make the tables of the operator on the device of the atomic data."""
        self.atomic_data = atomic_data
        # The LTE operator supplies the tables of the ion stages and the
        # start populations
        self.lte = LTE(atomic_data, n_e_max_iter=self.n_e_max_iter, n_e_xtol=self.n_e_xtol,
                       saha_extra_stage=self.saha_extra_stage)
        self.occupation_probability = OccupationProbability(atomic_data)
        self.layout = Layout(atomic_data, self.lte.stage_ions, self.lte.stage_allowed)
        reads = [fld.T_GAS, fld.DENSITY, fld.MASS_FRACTION]
        for process in self.processes:
            reads += [spec for spec in process.reads if spec not in reads]
        self.reads = tuple(reads)
        data = atomic_data
        self.level_element = data.ion_element[data.level_ion].contiguous()
        self.element_charge = data.elements[self.layout.element_column].to(stg.DTYPE)

    def Prepare(self, mesh):
        self.atomic_data.CheckDevice(mesh)
        if mesh.composition is None:
            raise ValueError("The NLTE operator needs a composition "
                             "(mesh.AttachComposition).")
        mesh_elements = [int(Z) for Z in mesh.composition.elements]
        if mesh_elements != self.atomic_data.elements.tolist():
            raise ValueError(
                f"The atomic data has the elements {self.atomic_data.elements.tolist()}, "
                f"but the composition of the mesh has {mesh_elements}.")
        mesh.DefineAxis("elements", self.atomic_data.n_elements)
        mesh.DefineAxis("ion_stages", self.atomic_data.n_stages)
        mesh.DefineAxis("levels", self.atomic_data.n_levels)
        for process in self.processes:
            process.Prepare(self.layout, mesh)
        super().Prepare(mesh)

    def BytesPerCell(self, mesh):
        """Temporary memory of the operator for one cell [bytes]."""
        layout, data = self.layout, self.atomic_data
        own = 8 * (2 * layout.n_entries + layout.n_factor_entries + 16 * layout.n_states
                   + 6 * data.n_levels + 8 * layout.n_stages)
        return own + sum(process.BytesPerCell(layout, mesh) for process in self.processes)

    def __call__(self, mesh):
        """
        Compute the populations of a mesh or of a block of a mesh.

        Returns
        -------
        None
        """
        reports = self.ComputeBlocks(mesh)
        self.last_n_passes += sum(worker.last_n_passes for worker in self.workers)
        self.last_n_failed_cells += sum(worker.last_n_failed_cells for worker in self.workers)
        self.last_report = reports
        if not self.fixed_n_e:
            ReportRootSolve("n_e (NLTE)", reports, self.n_e_max_iter, self.n_e_xtol)
        if self.last_n_failed_cells > 0:
            # A run has one or more calls for each time step.  The log gets
            # a warning for the first call with such cells, and a debug
            # record for each call that follows it directly
            level = logging.DEBUG if self._has_reported_no_solution else logging.WARNING
            _log.log(level,
                     "NLTE: %d of %d cells have an element whose rate equations have no "
                     "solution.  These elements keep their trial populations.",
                     self.last_n_failed_cells, mesh.n_cells)
        self._has_reported_no_solution = self.last_n_failed_cells > 0

    def ComputeBlocks(self, mesh):
        """
        Compute the populations of all cells in blocks.  With two or more
        devices, one host thread for each device takes the next block that no
        device has, until all blocks are complete.

        Returns
        -------
        list of RootReport
            One report for each block, in the sequence of the cells.
        """
        n_devices = len(self.devices)
        workers = [self] + self.workers
        targets = [mesh] + [BlockMirror(mesh, device) for device in self.devices[1:]]
        for worker in workers:
            worker.last_n_passes = worker.last_n_failed_cells = 0
        # The first Prepare makes the fields of the mesh.  The first call of the
        # library selects the device of the default Kokkos instance, so the two
        # must not be in a thread of a different device
        self.Prepare(mesh)
        Library.Lib(mesh.device)
        tch.cuda.synchronize(mesh.device)

        def OnDevice(k, Function):
            with tch.cuda.stream(self.streams[k]):
                result = Function(workers[k], targets[k])
                if k > 0:
                    self.streams[k].synchronize()
            return result

        with ThreadPoolExecutor(max(1, n_devices - 1)) as pool:
            def OnAllDevices(Function):
                futures = [pool.submit(OnDevice, k, Function) for k in range(1, n_devices)]
                return [OnDevice(0, Function)] + [future.result() for future in futures]

            OnAllDevices(lambda worker, target: worker.Prepare(target))
            n_cells_per_block = min(CellsPerBlock(target, worker.BytesPerCell(target))
                                    for worker, target in zip(workers, targets))
            if n_devices > 1:
                n_cells_per_block = min(n_cells_per_block, max(1, math.ceil(
                    mesh.n_cells / (_BLOCKS_PER_DEVICE * n_devices))))
            cell_starts = range(mesh.cell_start, mesh.cell_stop, n_cells_per_block)
            reports = [None] * len(cell_starts)
            remaining = iter(range(len(cell_starts)))

            # Each device takes the next block that no device has.  The step of
            # an iterator is one operation for the host threads
            def ComputeRemaining(worker, target):
                blocks = list(target.Blocks(n_cells_per_block))
                for position in remaining:
                    reports[position] = worker.Compute(blocks[position])

            OnAllDevices(ComputeRemaining)
        return reports

    def StartState(self, block, n_element):
        """
        The first trial state of the cells of a block.

        Returns
        -------
        populations : tch.Tensor
            (n_cells, n_states) [cm^-3]
        n_e : tch.Tensor
            (n_cells,) [cm^-3]
        """
        n_e_entry = block.gas.n_e
        n_e = tch.where(n_e_entry > 0.0, n_e_entry, block.gas.number_density)
        ion_fraction = block.gas.ion_fraction
        level_population = block.gas.level_population
        needs_start = (ion_fraction.sum(dim=2) <= 0.0) & (n_element > 0.0)
        if bool(needs_start.any()):
            # The functions of the LTE operator read gas.n_e of the block
            block.gas.n_e = n_e
            partition_function, lte_level_population = self.lte.PartitionFunctions(
                block, want_levels=True)
            lte_ion_fraction = self.lte.SahaFractions(block, partition_function)
            ion_fraction = tch.where(needs_start[:, :, None], lte_ion_fraction, ion_fraction)
            level_population = tch.where(needs_start[:, self.level_element],
                                         lte_level_population, level_population)
        return self.layout.EntryPopulations(n_element, ion_fraction, level_population), n_e

    @tch.no_grad()
    def Compute(self, block):
        """Compute the populations of one block.  Returns the RootReport."""
        layout = self.layout
        composition = block.composition
        composition.WriteNumberDensity(block)
        n_element = composition.ElementNumberDensity(block)
        populations, n_e = self.StartState(block, n_element)
        is_homologous = block.flow.kind == "homologous"
        cells = Cells(layout, self.atomic_data, block, block.gas.T_gas,
                      n_element[:, layout.element_column].contiguous(),
                      block.gas.number_density, block.t if is_homologous else 0.0)
        populations, n_e, failed, report = self.Solve(cells, populations, n_e)
        block.gas.n_e = n_e
        block.gas.ion_fraction = (layout.IonDensity(populations)
                                  / n_element[:, :, None].clamp_min(1e-300))
        block.gas.level_population = layout.LevelFractions(populations)
        self.last_n_failed_cells += int(failed.any(dim=1).sum())
        return report

    def NetworkPass(self, cells, n_e, populations_trial):
        """
        One solve of the rate equations at the electron density n_e.  The
        rates use the escape probabilities of the trial populations and
        their linear expansion.  An element whose solve fails keeps its
        trial populations.

        Parameters
        ----------
        cells : Cells
        n_e : tch.Tensor
            (n_cells,)
        populations_trial : tch.Tensor
            (n_cells, n_states)

        Returns
        -------
        populations : tch.Tensor
            (n_cells, n_states)
        failed : tch.Tensor
            (n_cells, n_blocks) bool.
        """
        layout = cells.layout
        cells.occupation = StateOccupation(self.occupation_probability, layout,
                                           cells.number_density, n_e)
        rate_blocks = RateBlocks(layout, cells.n_cells)
        for process in self.processes:
            process.AddRates(cells, populations_trial, n_e, rate_blocks)
        self.last_n_passes += 1
        return SolveNetwork(layout, rate_blocks, cells.n_element, populations_trial)

    def Solve(self, cells, populations_start, n_e_start):
        """
        Populations and electron density of the cells at their gas
        temperature.

        Parameters
        ----------
        cells : Cells
        populations_start : tch.Tensor
            (n_cells, n_states) first trial populations.
        n_e_start : tch.Tensor
            (n_cells,) first trial electron density, or the electron density
            of the solve for fixed_n_e.

        Returns
        -------
        populations : tch.Tensor
            (n_cells, n_states) [cm^-3]
        n_e : tch.Tensor
            (n_cells,) [cm^-3]
        failed : tch.Tensor
            (n_cells, n_blocks) bool.  True for an element that kept its
            trial populations in the last solve of its rate equations.
        report : RootReport
            The report of the n_e root solve.
        """
        layout = cells.layout
        n_cells, device = cells.n_cells, cells.device
        # A process can compute a quantity one time from the state at the
        # start of the solve
        cells.populations_start, cells.n_e_start = populations_start, n_e_start
        tolerance = tch.full((n_cells,), self.population_tolerance, device=device,
                             dtype=stg.DTYPE)
        atom_density = cells.n_element.sum(dim=1).clamp_min(1e-300)
        all_rows = tch.arange(n_cells, device=device)
        populations, n_e = populations_start.clone(), n_e_start.clone()
        failed = tch.zeros((n_cells, layout.n_blocks), device=device, dtype=tch.bool)
        # Largest change of a population in the last Newton step of each
        # cell, as a fraction of the atoms of the cell
        change = tch.full_like(tolerance, float("inf"))
        flags = tch.zeros((n_cells, 8), device=device, dtype=tch.int8)
        diagnostics = tch.zeros((n_cells, 5), device=device, dtype=stg.DTYPE)
        n_iterations = 0

        def CellsOf(rows):
            return cells if rows.numel() == n_cells else cells.Subset(rows)

        def EscapePasses(rows):
            """
            Newton steps on the escape probabilities for the cells `rows` at
            their electron density.  A cell is complete when its populations
            change by less than its tolerance in a pass that solved all of
            its elements.  It then has the solution of the rate equations.
            """
            active = rows
            step = tch.ones_like(tolerance[active])
            change_last = tch.full_like(step, float("inf"))
            for iteration in range(self.n_escape_passes):
                current = populations[active]
                new, failed_rows = self.NetworkPass(CellsOf(active), n_e[active], current)
                difference = new - current
                moved = difference.abs().amax(dim=1) / atom_density[active]
                change[active], failed[active] = moved, failed_rows
                converged = (moved < tolerance[active]) & ~failed_rows.any(dim=1)
                if bool(converged.all()) or iteration == self.n_escape_passes - 1:
                    populations[active] = new
                    break
                populations[active[converged]] = new[converged]
                step = tch.where(moved > _STEP_SHRINK * change_last,
                                 (0.5 * step).clamp_min(_STEP_MIN), step)
                change_last = moved
                if bool(converged.any()):
                    keep = (~converged).nonzero(as_tuple=False).squeeze(1)
                    current, difference = current[keep], difference[keep]
                    step, change_last = step[keep], change_last[keep]
                    active = active[keep]
                populations[active] = current + step[:, None] * difference

        if self.fixed_n_e:
            EscapePasses(all_rows)
            return populations, n_e, failed, RootReport(flags, diagnostics, n_iterations)
        # The bracket goes from the floor to the density of a fully ionized gas
        n_e_full = (cells.n_element * self.element_charge[None, :]).sum(dim=1)
        log_n_e_low = tch.full_like(n_e, math.log(N_E_FLOOR))
        log_n_e_high = tch.log(n_e_full.clamp_min(max(1.0, 2.0 * N_E_FLOOR)))
        # The width of a bracket in ln(n_e) is the relative charge residual
        # that the bracket permits, so the tolerance of the bracket must give
        # a width that is not larger than the tolerance of the residual
        log_span = 2.0 * max(float(log_n_e_low.abs().max()), float(log_n_e_high.abs().max()),
                             1.0)
        x_tolerance = min(self.n_e_xtol, self.population_tolerance / log_span)
        rows = all_rows
        for _ in range(self.n_rounds):
            # The root solve expands the escape probabilities at the
            # populations at the start of the round.  The last evaluation of
            # each cell is at the electron density that the root solve
            # returns, so its populations are the result of the root solve
            populations_round = populations[rows]
            populations_last = populations_round.clone()
            failed_last = failed[rows].clone()

            def ChargeResidual(log_n_e, positions):
                n_e_trial = tch.exp(log_n_e)
                new, failed_rows = self.NetworkPass(CellsOf(rows[positions]), n_e_trial,
                                                    populations_round[positions])
                populations_last[positions], failed_last[positions] = new, failed_rows
                return 1.0 - layout.Charge(new) / n_e_trial

            log_n_e, _, report = SecantBracket(
                ChargeResidual, log_n_e_low[rows], log_n_e_high[rows],
                tch.log(n_e[rows].clamp_min(N_E_FLOOR)), self.n_e_max_iter, x_tolerance,
                residual_tolerance=tolerance[rows], FirstStep=_FixedPointStep)
            flags[rows], diagnostics[rows] = report.flags, report.diagnostics
            n_iterations = max(n_iterations, report.n_iterations)
            n_e[rows] = tch.exp(log_n_e).clamp_min(N_E_FLOOR)
            populations[rows], failed[rows] = populations_last, failed_last
            EscapePasses(rows)
            charge_residual = (n_e[rows] - layout.Charge(populations[rows])).abs() / n_e[rows]
            done = ((charge_residual < self.charge_tolerance_factor * tolerance[rows])
                    & (change[rows] < tolerance[rows]))
            if bool(done.all()):
                break
            rows = rows[~done]
        return populations, n_e, failed, RootReport(flags, diagnostics, n_iterations)
