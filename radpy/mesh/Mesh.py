from .. import settings as stg
from . import StandardFields as fld
from .Blocks import Block
from .Fields import FieldStore, FieldGroup
from .Flow import MakeFlow

BORDER_CONDITIONS = ("open", "absorb", "reflect")

class Mesh:
    """
    Base class of all meshes.  A mesh is a database with the cell as its
    index.

    A new mesh holds only the geometry.  Operators add all other fields
    through the field maker (Require).  A mesh class supplies:

    - the geometry dataclass
    - ComputeVolume
    - MoveNodes
    - the names of its borders

    The mesh classes hold geometry only: the code that is specific to a
    transport method is in the module of that method.

    Attributes
    ----------
    geometry : dataclass
        The geometry of the cells:

        - the borders
        - the cell volumes
        - the velocity at the borders
    axes : dict
        The named axes (Axis objects) of the fields.
    borders : dict
        The condition of each named border:

        - "open"
        - "absorb"
        - "reflect"
    flow : Flow
        The velocity field.
    t : float
        The time of the mesh state [s].  This is the one clock of a run.
    device : tch.device
        The home device of all fields.
    sources : dict
        The sources that emission operators defined (DefineSource).
    """

    def __init__(self, n_cells, flow="static", t=None, r_0=0.0, device=None):
        self.device = stg.ResolveDevice(device)
        self.dtype = stg.DTYPE
        self.n_cells = int(n_cells)
        self.flow = MakeFlow(flow, r_0)
        if self.flow.moves and (t is None or t <= 0.0):
            raise ValueError(f"A mesh with a {self.flow.kind} flow needs a time t > 0, "
                             f"but t is {t}.")
        self.t = float(t) if t is not None else 0.0
        self._store = FieldStore(self.n_cells, self.device)
        self.borders = {}
        self.sources = {}
        self.spectrum = None
        self.composition = None
        self.geometry = None

    # The block interface.  A cell operator can use a mesh and a block of a
    # mesh in the same way

    @property
    def root_mesh(self):
        return self

    @property
    def cell_start(self):
        return 0

    @property
    def cell_stop(self):
        return self.n_cells

    @property
    def axes(self):
        return self._store.axes

    def __getattr__(self, name):
        store = self.__dict__.get("_store")
        if store is not None and name in store.group_names:
            return FieldGroup(store, name)
        raise AttributeError(
            f"The mesh has no attribute or field group '{name}'.  A field group "
            f"exists after an operator asks for a field in it (mesh.Require).")

    def DefineAxis(self, name, size, coordinate=None):
        """
        Define a named axis for the fields of the mesh.

        Parameters
        ----------
        name : str
        size : int
        coordinate : object, optional
            The object that describes the axis, for example a SpectrumGrid.
        """
        return self._store.DefineAxis(name, size, coordinate)

    def AxisSize(self, name):
        return self._store.axes[name].size

    def AttachSpectrum(self, spectrum):
        """
        Attach the frequency grid of the mesh.  This defines the axis
        "spectrum_bins", and mesh.spectrum then returns the grid.
        """
        self.spectrum = spectrum.To(self.device)
        self.DefineAxis("spectrum_bins", self.spectrum.n_bins, coordinate=self.spectrum)

    def AttachComposition(self, composition):
        """
        Attach the isotope table of the mesh.  This defines the axes
        "isotopes" and "elements" and makes gas.mass_fraction.
        """
        self.composition = composition
        self.DefineAxis("isotopes", composition.n_isotopes, coordinate=composition)
        self.DefineAxis("elements", composition.n_elements, coordinate=composition)
        self.Require(fld.MASS_FRACTION, owner="AttachComposition")

    def Require(self, specs, owner=None, access="write"):
        """
        The field maker.  It makes each field that does not exist as a zero
        tensor on mesh.device, and does nothing for a field that exists with
        the same axes and data type.  A field that exists with different
        axes or a different data type gives an error.

        Parameters
        ----------
        specs : FieldSpec or iterable of FieldSpec
        owner : str, optional
            Name of the module that asks for the fields.
        access : str
            "read" or "write".  mesh.Describe shows this record.
        """
        self._store.Require(specs, owner=owner, access=access)

    def Has(self, spec):
        """True when the field of the FieldSpec `spec` exists."""
        return self._store.Has(spec.group, spec.name)

    def Fields(self):
        """The list of the FieldSpec objects of all fields."""
        return list(self._store.specs.values())

    def Describe(self, show=True):
        """
        Text table of each field with:

        - its shape
        - its unit
        - the operators that read and write it

        The function prints the table unless `show` is False.
        """
        text = self._store.Describe()
        if show:
            print(text)
        return text

    def Blocks(self, n_cells_per_block=None):
        """
        Views of the mesh for consecutive ranges of cells.

        Parameters
        ----------
        n_cells_per_block : int, optional
            Largest number of cells in a block.  The default is one block
            with all cells.
        """
        size = self.n_cells if not n_cells_per_block else int(n_cells_per_block)
        size = max(1, size)
        for cell_start in range(0, self.n_cells, size):
            yield Block(self, cell_start, min(self.n_cells, cell_start + size))

    def DefineSource(self, source):
        """
        Record a source of radiation and make its fields.

        The source gets the field source.<name>_energy and, if it has a
        frequency grid, the field source.<name>_spectrum on the axis
        <name>_bins.  A transport operator reads mesh.sources to find all
        sources.

        Parameters
        ----------
        source : SourceSpec
        """
        existing = self.sources.get(source.name)
        if existing is not None and existing != source:
            raise ValueError(f"The source '{source.name}' exists with a different "
                             f"definition.")
        specs = [fld.SourceEnergy(source.name)]
        if source.spectrum is not None:
            self.DefineAxis(fld.SourceBinsAxis(source.name), source.spectrum.n_bins,
                            coordinate=source.spectrum.To(self.device))
            specs.append(fld.SourceSpectrum(source.name))
        self.Require(specs, owner=f"source {source.name}")
        self.sources[source.name] = source

    def SourceSpectrumGrid(self, source_name):
        """The frequency grid of a source on mesh.device, or None."""
        axis = self._store.axes.get(fld.SourceBinsAxis(source_name))
        return None if axis is None else axis.coordinate

    def SetBorder(self, name, condition):
        """
        Set the condition of a border of the mesh.

        Parameters
        ----------
        name : str
            A name in mesh.borders.
        condition : str
            "open": radiation leaves the mesh.  "absorb": the border removes
            the radiation.  "reflect": the border is a mirror.
        """
        if name not in self.borders:
            raise KeyError(f"This mesh has no border '{name}'.  Its borders are: "
                           f"{', '.join(self.borders)}.")
        if condition not in BORDER_CONDITIONS:
            raise ValueError(f"The border condition must be one of {BORDER_CONDITIONS}, "
                             f"but it is {condition!r}.")
        self._CheckBorder(name, condition)
        self.borders[name] = condition

    def _CheckBorder(self, name, condition):
        """A mesh class can reject a condition for one of its borders here."""

    def ComputeVolume(self):
        """(n_cells,) cell volumes [cm^3] from the node positions at this time."""
        raise NotImplementedError

    def MoveNodes(self, t_old, t_new):
        """Move the nodes of the mesh with the flow from `t_old` to `t_new`."""
        raise NotImplementedError

    def Advance(self, dt):
        """
        Move the mesh in time by `dt`.

        The function adds `dt` to mesh.t.  If the flow moves, the function
        does these steps:

        1. It moves the nodes.
        2. It computes the new volumes.
        3. It multiplies each field that has per_volume = True by the ratio
           of the old volume to the new volume.

        Thus these quantities of each cell do not change:

        - the mass
        - the number of atoms
        - the number of electrons
        """
        t_old = self.t
        t_new = t_old + float(dt)
        if self.flow.moves:
            if t_new <= 0.0:
                raise ValueError(f"The new time of the mesh must be more than zero, "
                                 f"but it is {t_new}.")
            volume_old = self.geometry.volume
            self.MoveNodes(t_old, t_new)
            volume_new = self.ComputeVolume()
            self.geometry.volume = volume_new
            volume_ratio = volume_old / volume_new
            for key, spec in self._store.specs.items():
                if spec.per_volume:
                    tensor = self._store.tensors[key]
                    shape = (self.n_cells,) + (1,) * (tensor.dim() - 1)
                    tensor.mul_(volume_ratio.to(tensor.dtype).view(shape))
        self.t = t_new
