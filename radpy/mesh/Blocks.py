import torch as tch
from .Fields import FieldGroup

# Fraction of the free memory of the device that the temporary tensors of one
# block can use
BLOCK_MEMORY_FRACTION = 0.5

class BlockGeometry:
    """
    The geometry that a cell operator can use: the volume of each cell of
    the block.
    """

    def __init__(self, mesh, cell_start, cell_stop):
        self._mesh = mesh
        self._cell_start = cell_start
        self._cell_stop = cell_stop

    @property
    def volume(self):
        return self._mesh.geometry.volume[self._cell_start:self._cell_stop]

class Block:
    """
    View of the cells [cell_start, cell_stop) of a mesh.

    A block has the same field access as the mesh.  A read returns the rows
    of the cells of the block, and a write changes only those rows.  A cell
    operator does its work on blocks, so its temporary memory depends on the
    block size and not on the mesh size.
    """

    def __init__(self, mesh, cell_start, cell_stop):
        self.root_mesh = mesh
        self.cell_start = int(cell_start)
        self.cell_stop = int(cell_stop)
        self.n_cells = self.cell_stop - self.cell_start
        self.geometry = BlockGeometry(mesh, self.cell_start, self.cell_stop)

    @property
    def device(self):
        return self.root_mesh.device

    @property
    def dtype(self):
        return self.root_mesh.dtype

    @property
    def t(self):
        return self.root_mesh.t

    @property
    def flow(self):
        return self.root_mesh.flow

    @property
    def spectrum(self):
        return self.root_mesh.spectrum

    @property
    def composition(self):
        return self.root_mesh.composition

    @property
    def sources(self):
        return self.root_mesh.sources

    @property
    def axes(self):
        return self.root_mesh.axes

    def __getattr__(self, name):
        mesh = self.__dict__.get("root_mesh")
        if mesh is not None and name in mesh._store.group_names:
            return FieldGroup(mesh._store, name, self.cell_start, self.cell_stop)
        raise AttributeError(
            f"The block has no attribute or field group '{name}'.  A field group "
            f"exists after an operator asks for a field in it (mesh.Require).")

    def AxisSize(self, name):
        return self.n_cells if name == "cells" else self.root_mesh.AxisSize(name)

    def DefineAxis(self, name, size, coordinate=None):
        return self.root_mesh.DefineAxis(name, size, coordinate)

    def Require(self, specs, owner=None, access="write"):
        """The field maker of the mesh.  It makes fields for all cells."""
        self.root_mesh.Require(specs, owner=owner, access=access)

    def Has(self, spec):
        return self.root_mesh.Has(spec)

    def DefineSource(self, source):
        self.root_mesh.DefineSource(source)

    def SourceSpectrumGrid(self, source_name):
        return self.root_mesh.SourceSpectrumGrid(source_name)

    def Blocks(self, n_cells_per_block=None):
        """Views of this block for consecutive ranges of its cells."""
        size = self.n_cells if not n_cells_per_block else int(n_cells_per_block)
        size = max(1, size)
        for cell_start in range(self.cell_start, self.cell_stop, size):
            yield Block(self.root_mesh, cell_start, min(self.cell_stop, cell_start + size))

class MirrorGroup:
    """
    One field group of a BlockMirror.  A read copies the rows of the block to
    the device of the mirror, and a write copies the value to the mesh.
    """

    def __init__(self, group, device):
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_device", device)

    def __getattr__(self, name):
        return getattr(self._group, name).to(self._device)

    def __setattr__(self, name, value):
        if isinstance(value, tch.Tensor):
            value = value.to(self._group._store.device)
        setattr(self._group, name, value)

class BlockMirror(Block):
    """
    View of the cells of a mesh or a block for the work on a different
    device.

    The fields stay on the home device of the mesh.  Each read gives a copy
    on `device`, so code must assign a field to change it and must not write
    into the tensor of a read.  The geometry has no copy.
    """

    def __init__(self, target, device):
        super().__init__(target.root_mesh, target.cell_start, target.cell_stop)
        self._device = tch.device(device)

    @property
    def device(self):
        return self._device

    @property
    def spectrum(self):
        spectrum = self.root_mesh.spectrum
        return None if spectrum is None else spectrum.To(self._device)

    def __getattr__(self, name):
        return MirrorGroup(super().__getattr__(name), self.__dict__["_device"])

    def Blocks(self, n_cells_per_block=None):
        for block in super().Blocks(n_cells_per_block):
            yield BlockMirror(block, self._device)

def FreeMemory(device):
    """
    Bytes of memory that torch can use on `device`: the free memory of the
    device and the memory that torch holds in its cache.  None for the host.
    """
    device = tch.device(device)
    if device.type != "cuda":
        return None
    free, _ = tch.cuda.mem_get_info(device)
    return free + tch.cuda.memory_reserved(device) - tch.cuda.memory_allocated(device)

def CellsPerBlock(target, bytes_per_cell, memory_fraction=BLOCK_MEMORY_FRACTION):
    """
    The block size for a cell operator.

    This is the number of cells whose temporary tensors fit in a fraction
    of the free memory of the device.  On the host, one block holds all
    cells.

    Parameters
    ----------
    target : Mesh or Block
    bytes_per_cell : int
        Bytes of temporary memory that the operator needs for one cell.
    memory_fraction : float
        Fraction of the free memory that one block can use.
    """
    free = FreeMemory(target.device)
    if free is None or bytes_per_cell <= 0:
        return max(1, target.n_cells)
    n_cells_fit = int(memory_fraction * free) // int(bytes_per_cell)
    return max(1, min(target.n_cells, n_cells_fit))
