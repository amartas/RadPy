import math
import torch as tch
from .. import constants as cst
from ..Operator import Operator
from ..mesh import StandardFields as fld
from ..utils import Planck as plk
from .Source import SourceSpec

class InitialRadiation(Operator):
    """
    The radiation field at the start of a run.

    The operator defines the source "initial", which emits all of its energy
    at the start of the next transport step.  The spectrum of each cell is
    the Planck function at a temperature.  The energy is that of a Planck
    field in the range of the frequency grid, (4 pi / c) volume sum_b B_b(T),
    or it comes from an energy density that the caller gives.

    Notes
    -----
    Call form: initial_radiation(mesh), one time before the first transport
    step.
    Reads: gas.T_gas (when the caller gives no temperature).
    Writes: source.initial_energy and source.initial_spectrum.
    """

    def Prepare(self, mesh):
        if mesh.spectrum is None:
            raise ValueError("The operator needs a frequency grid (mesh.AttachSpectrum).")
        mesh.DefineSource(SourceSpec("initial", spectrum=mesh.spectrum, emission_time="start"))
        super().Prepare(mesh)

    def __call__(self, mesh, energy_density=None, T_rad=None):
        """
        Parameters
        ----------
        mesh : Mesh
        energy_density : tch.Tensor or float, optional
            (n_cells,) energy density of the radiation [erg cm^-3].  The
            default is the energy density of the Planck field in the range
            of the frequency grid.
        T_rad : tch.Tensor or float, optional
            (n_cells,) temperature of the Planck spectrum [K].  The default
            is gas.T_gas.
        """
        self.Prepare(mesh)
        volume = mesh.geometry.volume
        if T_rad is None:
            if not mesh.Has(fld.T_GAS):
                raise ValueError("The operator needs T_rad or the field gas.T_gas.")
            T_rad = mesh.gas.T_gas
        T_rad = tch.as_tensor(T_rad, device=mesh.device, dtype=mesh.dtype).expand(mesh.n_cells)
        planck = plk.PlanckBinIntegral(mesh.spectrum.nu_edges, T_rad)
        if energy_density is None:
            energy = (4.0 * math.pi / cst.c_light) * volume * planck.sum(dim=1)
        else:
            energy = tch.as_tensor(energy_density, device=mesh.device,
                                   dtype=mesh.dtype).expand(mesh.n_cells) * volume
        mesh.source.initial_energy = energy
        mesh.source.initial_spectrum = planck
