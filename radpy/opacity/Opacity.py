import torch as tch
from .. import settings as stg
from ..Operator import Operator
from ..mesh import StandardFields as fld
from ..mesh.Blocks import CellsPerBlock
from ..utils import Planck as plk

class OpacityComponent:
    """
    Base class of the opacity of one physical process.

    A component computes its opacity for one block of cells.  TotalOpacity
    adds the components and writes the fields.

    Attributes
    ----------
    reads : tuple of FieldSpec
        The fields that the component reads.
    writes : tuple of FieldSpec
        The fields that the component writes in Compute.  These are fields
        of the component only: TotalOpacity writes the fields of the total
        opacity.
    """
    reads = ()
    writes = ()

    def Prepare(self, mesh):
        """Ask the field maker for the fields of the component."""
        owner = type(self).__name__
        mesh.Require(self.reads, owner=owner, access="read")
        mesh.Require(self.writes, owner=owner, access="write")

    def BytesPerCell(self, mesh):
        """Temporary memory of the component for one cell [bytes]."""
        return 8 * 4 * mesh.spectrum.n_bins

    def Compute(self, block):
        """
        Opacity of the process in the cells of `block`.

        Returns
        -------
        alpha_abs : tch.Tensor or None
            (n_cells, n_bins) absorption coefficient [cm^-1].  None is the
            same as zero.
        alpha_scat : tch.Tensor or None
            (n_cells, n_bins) scattering coefficient [cm^-1].
        emissivity : tch.Tensor or None
            (n_cells, n_bins) emissivity [erg s^-1 cm^-3 Hz^-1 sr^-1].  For
            None, TotalOpacity uses the Kirchhoff law with alpha_abs.
        """
        raise NotImplementedError

class TotalOpacity(Operator):
    """
    Sum of the opacity components.

    The operator writes:

    - opacity.alpha_abs
    - opacity.alpha_scat
    - opacity.emissivity

    For each component that returns no emissivity, it uses the Kirchhoff
    law: the emissivity is alpha_abs times the mean of the Planck function
    at gas.T_gas in the bin.

    Parameters
    ----------
    components : list of OpacityComponent
    """

    def __init__(self, components):
        self.components = list(components)
        reads = [fld.T_GAS]
        for component in self.components:
            reads += [spec for spec in component.reads if spec not in reads]
        self.reads = tuple(reads)
        self.writes = (fld.ALPHA_ABS, fld.ALPHA_SCAT, fld.EMISSIVITY)

    def Prepare(self, mesh):
        if mesh.spectrum is None:
            raise ValueError("The opacity needs a frequency grid (mesh.AttachSpectrum).")
        for component in self.components:
            component.Prepare(mesh)
        super().Prepare(mesh)

    def __call__(self, mesh):
        """Compute the opacity of a mesh or of a block of a mesh."""
        self.Prepare(mesh)
        n_bins = mesh.spectrum.n_bins
        bytes_per_cell = 8 * 8 * n_bins + max(
            [component.BytesPerCell(mesh) for component in self.components], default=0)
        for block in mesh.Blocks(CellsPerBlock(mesh, bytes_per_cell)):
            self.Compute(block)

    def Compute(self, block):
        spectrum = block.spectrum
        shape = (block.n_cells, spectrum.n_bins)
        zeros = lambda: tch.zeros(shape, device=block.device, dtype=stg.DTYPE)
        alpha_abs, alpha_scat, emissivity = zeros(), zeros(), zeros()
        # Absorption of the components that use the Kirchhoff law
        alpha_abs_thermal = None
        for component in self.components:
            part_abs, part_scat, part_emissivity = component.Compute(block)
            if part_abs is not None:
                alpha_abs += part_abs
                if part_emissivity is None:
                    alpha_abs_thermal = (part_abs.clone() if alpha_abs_thermal is None
                                         else alpha_abs_thermal.add_(part_abs))
            if part_scat is not None:
                alpha_scat += part_scat
            if part_emissivity is not None:
                emissivity += part_emissivity
        if alpha_abs_thermal is not None:
            planck_integral = plk.PlanckBinIntegral(spectrum.nu_edges, block.gas.T_gas)
            emissivity += alpha_abs_thermal * planck_integral / spectrum.dnu[None, :]
        block.opacity.alpha_abs = alpha_abs
        block.opacity.alpha_scat = alpha_scat
        block.opacity.emissivity = emissivity
