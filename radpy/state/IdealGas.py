import logging
import math
import torch as tch
from .. import constants as cst
from ..Operator import Operator
from ..mesh import StandardFields as fld
from ..mesh.Fields import FieldSpec
from ..utils import Planck as plk
from ..utils.root_solving import Brent, ReportRootSolve

_log = logging.getLogger("radpy")

# Adiabatic index of a monatomic gas, which agrees with the kinetic energy
# 1.5 kB T of each particle
ADIABATIC_INDEX = 5.0 / 3.0
# Time centering of the Fleck factor (1 is fully implicit)
FLECK_ALPHA = 1.0

E_KINETIC = FieldSpec("gas", "E_kinetic", ("cells",), units="erg",
                      description="kinetic energy of the atoms and the free electrons "
                                  "at the last temperature solve")
E_IONIZATION = FieldSpec("gas", "E_ionization", ("cells",), units="erg",
                         description="ionization energy at the last temperature solve")
VOLUME_AT_SOLVE = FieldSpec("gas", "volume_at_solve", ("cells",), units="cm^3",
                            description="cell volume at the last temperature solve")
HEAT_CAPACITY = FieldSpec("gas", "heat_capacity", ("cells",), units="erg cm^-3 K^-1",
                          description="heat capacity at constant volume")
PLANCK_MEAN_ABSORPTION = FieldSpec("gas", "planck_mean_absorption", ("cells",),
                                   units="cm^-1",
                                   description="Planck mean of the absorption coefficient "
                                               "in the range of the frequency grid")

class IdealGas(Operator):
    """
    Gas temperature from the energy balance of an ideal gas.

    The gas has the kinetic energy 1.5 kB T of each atom and free electron,
    and the ionization energy of its ions.  Between two calls, the operator
    keeps the energy of each cell in mesh fields.  One call does these steps:

    1. The start energy is the sum of these terms:
       - the energy at the last call
       - minus the work of the expansion on the kinetic part
       - the energy that the gas absorbed in the transport step
         (radiation.E_absorbed)
    2. A Brent root solve finds the temperature at which the gas energy,
       plus the thermal emission of the last step at that temperature, is
       equal to the start energy.  Each evaluation computes the ionization
       at the trial temperature with ions_and_levels.
    3. The packets of the thermal emission (ThermalEmission operator) left
       before this solve, at the old temperature.  The difference between the
       energy that the gas released and the energy of those packets goes to
       gas.E_owed, and the next thermal emission adds it.
    4. The operator computes the heat capacity and the Fleck factor
       (Fleck and Cummings 1971) for the time step that comes.

    The first call on a mesh keeps gas.T_gas and only stores the gas energy.

    Parameters
    ----------
    ions_and_levels : callable
        The operator that computes n_e and the ion fractions at gas.T_gas,
        for example an LTE operator.
    opacity : callable
        The opacity operator.  This operator calls it at the new temperature,
        because the Fleck factor needs the emissivity of the new state.
    atomic_data : AtomicData
        The source of the ionization potentials.
    T_min, T_max : float
        Range of the temperature [K].
    T_max_change_factor : float
        Largest ratio between the new and the old temperature of a cell.
    T_change_damp : float
        Fraction of the temperature change that the operator applies.
    heat_capacity_dT_fraction : float
        The heat capacity is the slope of the gas energy through the
        temperature T and the two temperatures T (1 +/- d), where d is this
        value.
    T_max_iter : int
        Iteration limit of the root solve.
    T_xtol : float
        Relative width of the bracket in ln(T) at convergence.

    Notes
    -----
    Call form: ideal_gas(mesh, dt), where dt is the length of the time step
    that comes.  Call it before the emission operators of that step.

    Reads:

    - gas.density
    - gas.mass_fraction
    - radiation.E_absorbed
    - opacity.alpha_abs
    - gas.emission_coefficient
    - gas.E_emitted

    Writes:

    - gas.T_gas
    - gas.fleck_factor
    - gas.E_owed
    - the fields of ions_and_levels
    - the fields of the opacity operator

    It also writes its own fields:

    - gas.E_kinetic
    - gas.E_ionization
    - gas.volume_at_solve
    - gas.heat_capacity
    - gas.planck_mean_absorption

    It sets gas.emission_coefficient and gas.E_emitted to zero.
    """
    reads = (fld.DENSITY, fld.MASS_FRACTION, fld.T_GAS)
    writes = (fld.T_GAS, fld.FLECK_FACTOR, fld.E_OWED, fld.E_EMITTED, fld.EMISSION_COEFFICIENT,
              E_KINETIC, E_IONIZATION, VOLUME_AT_SOLVE, HEAT_CAPACITY, PLANCK_MEAN_ABSORPTION)

    def __init__(self, ions_and_levels, opacity, atomic_data, T_min=100.0, T_max=1.0e6,
                 T_max_change_factor=float("inf"), T_change_damp=1.0,
                 heat_capacity_dT_fraction=0.05, T_max_iter=80, T_xtol=1e-7):
        if not 0.0 < T_min < T_max:
            raise ValueError(f"The operator needs 0 < T_min < T_max, but T_min is {T_min} "
                             f"and T_max is {T_max}.")
        self.ions_and_levels = ions_and_levels
        self.opacity = opacity
        self.atomic_data = atomic_data
        self.T_min, self.T_max = float(T_min), float(T_max)
        self.T_max_change_factor = float(T_max_change_factor)
        self.T_change_damp = float(T_change_damp)
        self.heat_capacity_dT_fraction = float(heat_capacity_dT_fraction)
        self.T_max_iter = int(T_max_iter)
        self.T_xtol = float(T_xtol)
        self.cumulative_ionization_energy = atomic_data.CumulativeIonizationEnergy()
        self.last_report = None
        self.last_balance = None

    def Prepare(self, mesh):
        self.atomic_data.CheckDevice(mesh)
        if mesh.spectrum is None or mesh.composition is None:
            raise ValueError("The operator needs a frequency grid and a composition "
                             "(mesh.AttachSpectrum and mesh.AttachComposition).")
        super().Prepare(mesh)

    def EnergyDensity(self, mesh):
        """
        Energy densities of the gas in its current state [erg cm^-3].

        Returns
        -------
        e_kinetic : tch.Tensor
            (n_cells,) kinetic energy of the atoms and the free electrons,
            1.5 kB T (n_atom + n_e).
        e_ionization : tch.Tensor
            (n_cells,) ionization energy.  Each ion has the sum of the
            ionization potentials of the stages between it and its neutral
            atom.
        """
        gas = mesh.gas
        e_kinetic = 1.5 * cst.kB * gas.T_gas * (gas.number_density + gas.n_e)
        n_element = mesh.composition.ElementNumberDensity(mesh)
        e_ionization = (n_element[:, :, None] * gas.ion_fraction
                        * self.cumulative_ionization_energy[None, :, :]).sum(dim=(1, 2))
        return e_kinetic, e_ionization

    def EnergyAt(self, mesh, T_gas, n_e_start):
        """
        (n_cells,) energy density of the gas with its ionization at the
        temperature T_gas.  Each evaluation starts from the same n_e, so the
        result depends only on the temperature.
        """
        mesh.gas.T_gas = T_gas
        mesh.gas.n_e = n_e_start
        self.ions_and_levels(mesh)
        e_kinetic, e_ionization = self.EnergyDensity(mesh)
        return e_kinetic + e_ionization

    def _SaveState(self, mesh):
        specs = (fld.T_GAS, fld.N_E, fld.ION_FRACTION, fld.LEVEL_POPULATION)
        return {spec: getattr(getattr(mesh, spec.group), spec.name).clone()
                for spec in specs if mesh.Has(spec)}

    def _RestoreState(self, mesh, state):
        for spec, tensor in state.items():
            setattr(getattr(mesh, spec.group), spec.name, tensor)

    def HeatCapacity(self, mesh, e_gas):
        """
        (n_cells,) heat capacity at constant volume [erg cm^-3 K^-1]: the
        least-squares slope of the gas energy density through three
        temperatures, with the ionization at each temperature.  The kinetic
        term of the atoms is the lower limit.  The mesh keeps its state.

        Parameters
        ----------
        e_gas : tch.Tensor
            (n_cells,) energy density of the gas in its current state.
        """
        state = self._SaveState(mesh)
        T_middle, n_e_start = state[fld.T_GAS], state[fld.N_E]
        fraction = self.heat_capacity_dT_fraction
        T_points = tch.stack([(T_middle * (1.0 - fraction)).clamp_min(self.T_min), T_middle,
                              (T_middle * (1.0 + fraction)).clamp_max(self.T_max)])
        e_points = tch.stack([self.EnergyAt(mesh, T_points[0], n_e_start), e_gas,
                              self.EnergyAt(mesh, T_points[2], n_e_start)])
        self._RestoreState(mesh, state)
        dT = T_points - T_points.mean(dim=0)
        slope = (dT * (e_points - e_points.mean(dim=0))).sum(dim=0) / (dT * dT).sum(dim=0)
        return tch.maximum(slope, 1.5 * cst.kB * mesh.gas.number_density)

    def FleckFactor(self, mesh, dt):
        """
        (n_cells,) Fleck factor 1 / (1 + beta c sigma_P dt) with
        beta = 4 a T^3 / C_v.  This is the fraction of an absorption that
        heats the gas, and the fraction of the thermal emission that leaves
        as packets.  The remainder is effective scattering.
        """
        gas = mesh.gas
        beta = 4.0 * cst.a_rad * gas.T_gas ** 3 / gas.heat_capacity
        return 1.0 / (1.0 + FLECK_ALPHA * beta * cst.c_light * gas.planck_mean_absorption
                      * float(dt))

    def _Store(self, mesh):
        """
        Store these properties of the state:

        - the energy
        - the heat capacity
        - the Planck mean
        """
        gas = mesh.gas
        volume = mesh.geometry.volume
        e_kinetic, e_ionization = self.EnergyDensity(mesh)
        gas.heat_capacity = self.HeatCapacity(mesh, e_kinetic + e_ionization)
        spectrum = mesh.spectrum
        planck_in_grid = plk.PlanckBinIntegral(spectrum.nu_edges, gas.T_gas).sum(dim=1)
        emission_in_grid = (mesh.opacity.emissivity * spectrum.dnu[None, :]).sum(dim=1)
        gas.planck_mean_absorption = tch.where(
            planck_in_grid > 0, emission_in_grid / planck_in_grid.clamp_min(1e-300),
            tch.zeros_like(planck_in_grid))
        gas.E_kinetic = e_kinetic * volume
        gas.E_ionization = e_ionization * volume
        gas.volume_at_solve = volume

    def _SolveTemperature(self, mesh):
        """
        Solve the energy balance of the step that the transport completed.

        Returns
        -------
        T_new : tch.Tensor
            (n_cells,) the new temperature.
        E_released : tch.Tensor
            (n_cells,) energy that the gas gives to the thermal emission of
            the step at the new temperature [erg].
        E_start : tch.Tensor
            (n_cells,) gas energy before the emission [erg].
        """
        gas = mesh.gas
        volume = mesh.geometry.volume
        # Adiabatic expansion of a monatomic gas: T V^(2/3) is constant
        adiabatic = (gas.volume_at_solve / volume) ** (ADIABATIC_INDEX - 1.0)
        E_absorbed = (mesh.radiation.E_absorbed if mesh.Has(fld.E_ABSORBED)
                      else tch.zeros_like(volume))
        E_start = gas.E_ionization + gas.E_kinetic * adiabatic + E_absorbed
        e_start = E_start / volume
        emission_density = gas.emission_coefficient / volume
        # The opacity that the gas emitted with in the last step
        alpha_abs_emission = mesh.opacity.alpha_abs.clone()
        nu_edges = mesh.spectrum.nu_edges
        state = self._SaveState(mesh)
        n_e_start = state[fld.N_E]

        def Emitted(T_gas):
            return emission_density * plk.PlanckWeightedSum(alpha_abs_emission, nu_edges, T_gas)

        def Residual(log_T):
            T_gas = tch.exp(log_T)
            return self.EnergyAt(mesh, T_gas, n_e_start) + Emitted(T_gas) - e_start

        log_T_low = tch.full_like(volume, math.log(self.T_min))
        log_T_high = tch.full_like(volume, math.log(self.T_max))
        log_T, _, report = Brent(Residual, log_T_low, log_T_high, self.T_max_iter, self.T_xtol)
        self.last_report = [report]
        ReportRootSolve("T_gas", [report], self.T_max_iter, self.T_xtol)
        E_released = Emitted(tch.exp(log_T)) * volume
        self._RestoreState(mesh, state)
        T_old = state[fld.T_GAS]
        T_new = tch.exp(log_T).clamp(self.T_min, self.T_max)
        if self.T_max_change_factor < float("inf"):
            T_new = tch.clamp(T_new, min=T_old / self.T_max_change_factor,
                              max=T_old * self.T_max_change_factor)
        return T_old + (T_new - T_old) * self.T_change_damp, E_released, E_start

    def __call__(self, mesh, dt):
        """
        Set the gas temperature from the energy balance, and the Fleck factor
        for the time step that comes.

        Parameters
        ----------
        mesh : Mesh
        dt : float
            Length of the time step that comes [s].
        """
        self.Prepare(mesh)
        gas = mesh.gas
        with tch.no_grad():
            has_stored_energy = bool((gas.volume_at_solve > 0.0).all())
            self.ions_and_levels(mesh)
            E_released = None
            if has_stored_energy:
                T_new, E_released, E_start = self._SolveTemperature(mesh)
                gas.T_gas = T_new
                self.ions_and_levels(mesh)
            self.opacity(mesh)
            self._Store(mesh)
            if has_stored_energy:
                # The gas owes the energy that it released and that the
                # packets of the last thermal emission did not carry
                gas.E_owed = gas.E_owed + E_released - gas.E_emitted
                E_gas = gas.E_kinetic + gas.E_ionization
                at_limit = (gas.T_gas <= self.T_min) | (gas.T_gas >= self.T_max)
                if bool(at_limit.any()):
                    E_change = float((E_gas + E_released - E_start)[at_limit].sum())
                    _log.warning(f"IdealGas: {int(at_limit.sum())} cells are at a "
                                 f"temperature limit.  This changed the gas energy by "
                                 f"{E_change:+.3e} erg.")
                self.last_balance = dict(
                    E_gas=float(E_gas.sum()), E_start=float(E_start.sum()),
                    E_released=float(E_released.sum()), E_owed=float(gas.E_owed.sum()))
            gas.emission_coefficient = 0.0
            gas.E_emitted = 0.0
            gas.fleck_factor = self.FleckFactor(mesh, dt)
