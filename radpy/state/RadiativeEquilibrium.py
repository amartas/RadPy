import math
import torch as tch
from .. import constants as cst
from ..Operator import Operator
from ..kokkos.Library import PointerKeeper
from ..mesh import StandardFields as fld
from ..mesh.Blocks import CellsPerBlock
from ..utils import Planck as plk
from ..utils.root_solving import RootReport, RootIsOk, ReportRootSolve
from . import Kernel

ROOT_FINDERS = ("brent",)
# |residual| at convergence, and |residual| at a bracket end below which
# that end is the root
_RESIDUAL_TOLERANCE = 0.0
_BOUNDARY_TOLERANCE = 1e-30

class RadiativeEquilibrium(Operator):
    """
    Gas temperature of radiative equilibrium.

    For each cell, the operator finds the temperature at which the thermal
    emission of the gas is equal to the absorption of the radiation field:

        4 pi sum_b alpha_abs[b] B_b(T) = 4 pi sum_b alpha_abs[b] J_nu[b] dnu[b]

    B_b(T) is the integral of the Planck function across the bin b.  A Brent
    root solve in a Kokkos kernel finds T in [T_min, T_max].

    Parameters
    ----------
    ions_and_levels : callable, optional
        The operator that computes these quantities, for example an LTE
        operator:

        - n_e
        - the ion fractions
        - the level populations

        This operator calls it with the mesh after it sets the new
        temperature.  A gas without atomic data needs no such operator.
    T_min, T_max : float
        Range of the temperature [K].  A cell with no absorption, or with no
        root in the range, gets T_min.
    T_max_change_factor : float
        Largest ratio between the new and the old temperature of a cell.
    T_change_damp : float
        Fraction of the temperature change that the operator applies.
    root_finder : str
        "brent".
    opacity : callable, optional
        If given, the operator calls ions_and_levels and then this opacity
        operator before the root solve.  The absorption coefficient then has
        the densities of the mesh as it is now.  Without it, the solve uses
        opacity.alpha_abs as it is on the mesh.
    T_max_iter : int
        Iteration limit of the root solve.
    T_xtol : float
        Relative width of the bracket in ln(T) at convergence.
    E_abs_min : float
        A cell with an absorption rate below this value [erg s^-1 cm^-3] gets
        T_min.

    Notes
    -----
    Reads:

    - radiation.J_nu
    - opacity.alpha_abs
    - gas.T_gas

    Writes: gas.T_gas, and the fields of ions_and_levels.
    The operator does not compute the opacity at the new temperature.  Call
    the opacity operator after this operator.
    """
    reads = (fld.J_NU, fld.ALPHA_ABS, fld.T_GAS)
    writes = (fld.T_GAS,)

    def __init__(self, ions_and_levels=None, T_min=100.0, T_max=1.0e6,
                 T_max_change_factor=float("inf"), T_change_damp=1.0, root_finder="brent",
                 opacity=None, T_max_iter=80, T_xtol=1e-7, E_abs_min=1e-30):
        if root_finder not in ROOT_FINDERS:
            raise ValueError(f"root_finder must be one of {ROOT_FINDERS}, but it is "
                             f"{root_finder!r}.")
        if not 0.0 < T_min < T_max:
            raise ValueError(f"The operator needs 0 < T_min < T_max, but T_min is {T_min} "
                             f"and T_max is {T_max}.")
        self.ions_and_levels = ions_and_levels
        self.opacity = opacity
        self.T_min, self.T_max = float(T_min), float(T_max)
        self.T_max_change_factor = float(T_max_change_factor)
        self.T_change_damp = float(T_change_damp)
        self.T_max_iter = int(T_max_iter)
        self.T_xtol = float(T_xtol)
        self.E_abs_min = float(E_abs_min)
        self.last_report = None

    def Prepare(self, mesh):
        if mesh.spectrum is None:
            raise ValueError("The operator needs a frequency grid (mesh.AttachSpectrum).")
        super().Prepare(mesh)

    def AbsorptionRate(self, block):
        """(n_cells,) 4 pi sum_b alpha_abs J_nu dnu [erg s^-1 cm^-3]."""
        return 4.0 * math.pi * (block.opacity.alpha_abs * block.radiation.J_nu
                                * block.spectrum.dnu[None, :]).sum(dim=-1)

    def SolveTemperature(self, block):
        """
        ln(T) of radiative equilibrium for each cell of the block.

        Returns
        -------
        log_T : tch.Tensor
            (n_cells,)
        has_root : tch.Tensor
            (n_cells,) bool.  False for a cell without absorption and for a
            cell whose solve did not converge.
        report : RootReport
        """
        device = block.device
        n_cells = block.n_cells
        spectrum = block.spectrum
        E_absorbed = self.AbsorptionRate(block)
        keep = PointerKeeper()
        args = Kernel.StateTemperatureArgs()
        args.alpha_abs = keep(block.opacity.alpha_abs, tch.float64)
        args.nu_edges = keep(spectrum.nu_edges, tch.float64)
        args.E_absorbed = keep(E_absorbed, tch.float64)
        args.log_T_low = keep(tch.full((n_cells,), math.log(self.T_min), device=device,
                                       dtype=tch.float64), tch.float64)
        args.log_T_high = keep(tch.full((n_cells,), math.log(self.T_max), device=device,
                                        dtype=tch.float64), tch.float64)
        args.n_cells = n_cells
        args.n_bins = spectrum.n_bins
        args.h_planck = cst.h_planck
        args.kB = cst.kB
        args.planck_total_coefficient = plk.PLANCK_TOTAL_COEFFICIENT
        args.planck_series_switch = plk.PLANCK_X_SWITCH
        args.planck_normalization = plk.PLANCK_15_OVER_PI4
        args.T_min = self.T_min
        args.T_max = self.T_max
        args.max_iter = self.T_max_iter
        args.x_tolerance = self.T_xtol
        args.residual_tolerance = _RESIDUAL_TOLERANCE
        args.boundary_tolerance = _BOUNDARY_TOLERANCE
        log_T = tch.empty((n_cells,), device=device, dtype=tch.float64)
        flags = tch.empty((n_cells, 8), device=device, dtype=tch.int8)
        diagnostics = tch.empty((n_cells, 5), device=device, dtype=tch.float64)
        args.log_T = log_T.data_ptr()
        args.flags = flags.data_ptr()
        args.diagnostics = diagnostics.data_ptr()
        n_iterations = Kernel.Temperature(args, device)
        has_root = RootIsOk(flags) & (E_absorbed > self.E_abs_min)
        return log_T, has_root, RootReport(flags, diagnostics, n_iterations)

    def NewTemperature(self, T_old, log_T, has_root):
        """
        The temperature that the operator sets, from the root and the limits
        of the temperature change.
        """
        T_new = tch.exp(log_T).clamp(self.T_min, self.T_max)
        if self.T_max_change_factor < float("inf"):
            T_new = tch.clamp(T_new, min=T_old / self.T_max_change_factor,
                              max=T_old * self.T_max_change_factor)
        T_target = tch.where(has_root, T_new, tch.full_like(T_new, self.T_min))
        return T_old + (T_target - T_old) * self.T_change_damp

    def __call__(self, mesh):
        """Set the gas temperature of a mesh or of a block of a mesh."""
        self.Prepare(mesh)
        if self.opacity is not None:
            if self.ions_and_levels is not None:
                self.ions_and_levels(mesh)
            self.opacity(mesh)
        reports = []
        bytes_per_cell = 8 * 4 * mesh.spectrum.n_bins
        with tch.no_grad():
            for block in mesh.Blocks(CellsPerBlock(mesh, bytes_per_cell)):
                log_T, has_root, report = self.SolveTemperature(block)
                reports.append(report)
                block.gas.T_gas = self.NewTemperature(block.gas.T_gas, log_T, has_root)
        self.last_report = reports
        ReportRootSolve("T_gas", reports, self.T_max_iter, self.T_xtol)
        if self.ions_and_levels is not None:
            self.ions_and_levels(mesh)
