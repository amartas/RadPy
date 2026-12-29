import math
from ..Operator import Operator
from ..mesh import StandardFields as fld
from .Source import SourceSpec

class ThermalEmission(Operator):
    """
    Thermal emission of the gas in a time step, for runs with a gas that has
    a heat capacity (IdealGas).

    A cell emits 4 pi sum_b emissivity dnu for each unit of volume and time.
    The fraction fleck_factor of that emission leaves as packets (if we're
    doing Monte Carlo transport), and the
    remainder is effective scattering in the transport.  The energy of the
    source gas_thermal for the step is

        fleck_factor * 4 pi * sum_b(emissivity dnu) * volume * dt + E_owed

    E_owed is the energy that the gas released in earlier steps and that no
    packet carries at this time.

    The operator writes gas.emission_coefficient = fleck_factor 4 pi volume dt,
    so that the next temperature solve can compute the emission at the new
    temperature, and it adds the energy of the packets to gas.E_emitted.

    Notes
    -----
    Call form: thermal_emission(mesh, dt).

    Reads:

    - opacity.emissivity
    - gas.fleck_factor
    - gas.E_owed

    Writes:

    - source.gas_thermal_energy
    - gas.emission_coefficient
    - gas.E_emitted
    """
    reads = (fld.EMISSIVITY, fld.FLECK_FACTOR, fld.E_OWED)
    writes = (fld.EMISSION_COEFFICIENT, fld.E_EMITTED)

    def __init__(self):
        self.source = SourceSpec("gas_thermal", emission_time="uniform")

    def Prepare(self, mesh):
        mesh.DefineSource(self.source)
        super().Prepare(mesh)

    def __call__(self, mesh, dt):
        self.Prepare(mesh)
        gas = mesh.gas
        emission_coefficient = (gas.fleck_factor * 4.0 * math.pi * mesh.geometry.volume
                                * float(dt))
        emission_in_grid = (mesh.opacity.emissivity * mesh.spectrum.dnu[None, :]).sum(dim=1)
        E_cell = (emission_coefficient * emission_in_grid + gas.E_owed).clamp_min(0.0)
        gas.emission_coefficient = emission_coefficient
        gas.E_emitted = gas.E_emitted + E_cell
        mesh.source.gas_thermal_energy = mesh.source.gas_thermal_energy + E_cell
