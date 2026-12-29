from dataclasses import dataclass
import numbers
import torch as tch

@dataclass(frozen=True)
class FieldSpec:
    """
    Definition of one field of the mesh database.

    Attributes
    ----------
    group : str
        Name of the field group.  The groups in StandardFields are:

        - "gas"
        - "radiation"
        - "opacity"
        - "source"

        A module can use a new name.
    name : str
        Name of the field in the group, for example "T_gas".
    axes : tuple of str
        Names of the axes.  The first axis is always "cells".
    dtype : tch.dtype
        Data type of the tensor.
    units : str
        CGS unit.  The output files write this text.
    per_volume : bool
        True for a density.  mesh.Advance multiplies such a field by the
        ratio of the old cell volume to the new cell volume.
    description : str
    """
    group: str
    name: str
    axes: tuple
    dtype: tch.dtype = tch.float64
    units: str = ""
    per_volume: bool = False
    description: str = ""

    def __post_init__(self):
        object.__setattr__(self, "axes", tuple(self.axes))
        if not self.axes or self.axes[0] != "cells":
            raise ValueError(
                f"The first axis of the field {self.path} must be 'cells', "
                f"but the axes are {self.axes}.")

    @property
    def path(self):
        """The full name of the field, "<group>.<name>"."""
        return f"{self.group}.{self.name}"

    def HasSameLayout(self, other):
        """True when the two definitions have the same axes and data type."""
        return self.axes == other.axes and self.dtype == other.dtype

@dataclass
class Axis:
    """One named axis of the mesh database."""
    name: str
    size: int
    coordinate: object = None

class FieldStore:
    """
    The field maker and the storage of all field groups of one mesh.

    Require is the only function that makes fields.  The store also records
    which module made each field and which modules read and write it.
    """

    def __init__(self, n_cells, device):
        self.device = tch.device(device)
        self.axes = {"cells": Axis("cells", int(n_cells))}
        self.specs = {}
        self.tensors = {}
        self.makers = {}
        self.readers = {}
        self.writers = {}
        self.group_names = []

    def DefineAxis(self, name, size, coordinate=None):
        """
        Define a named axis, or define it again with the same size.

        A different size is permitted only while no field uses the axis.
        """
        size = int(size)
        if name == "cells":
            raise ValueError("The axis 'cells' is the index of the mesh and has a "
                             "fixed size.")
        if size < 0:
            raise ValueError(f"The size of the axis '{name}' must be zero or more, "
                             f"but it is {size}.")
        existing = self.axes.get(name)
        if existing is not None and existing.size != size:
            users = [spec.path for spec in self.specs.values() if name in spec.axes]
            if users:
                raise ValueError(
                    f"The axis '{name}' has the size {existing.size}, and a new "
                    f"definition gives the size {size}.  These fields use the "
                    f"axis: {', '.join(users)}.")
        if existing is not None and coordinate is None:
            coordinate = existing.coordinate
        self.axes[name] = Axis(name, size, coordinate)
        return self.axes[name]

    def Shape(self, spec):
        """Shape of the tensor of a field from the sizes of its axes."""
        missing = [axis for axis in spec.axes if axis not in self.axes]
        if missing:
            raise KeyError(
                f"The field {spec.path} uses the axes {missing}, which have no "
                f"definition.  Define each axis with mesh.DefineAxis.")
        return tuple(self.axes[axis].size for axis in spec.axes)

    def Require(self, specs, owner=None, access="write"):
        """
        Make each field that does not exist, and record `owner` as a reader
        or a writer of each field.

        Parameters
        ----------
        specs : FieldSpec or iterable of FieldSpec
        owner : str, optional
            Name of the module that asks for the fields.
        access : str
            "read" or "write".
        """
        if isinstance(specs, FieldSpec):
            specs = (specs,)
        if access not in ("read", "write"):
            raise ValueError(f"The access must be 'read' or 'write', but it is "
                             f"'{access}'.")
        owner = owner or "user"
        for spec in specs:
            key = (spec.group, spec.name)
            existing = self.specs.get(key)
            if existing is None:
                shape = self.Shape(spec)
                self.specs[key] = spec
                self.tensors[key] = tch.zeros(shape, dtype=spec.dtype, device=self.device)
                self.makers[key] = owner
                self.readers[key] = []
                self.writers[key] = []
                if spec.group not in self.group_names:
                    self.group_names.append(spec.group)
            elif not existing.HasSameLayout(spec):
                raise ValueError(
                    f"The field {spec.path} exists with the axes {existing.axes} and "
                    f"the data type {existing.dtype} from the module "
                    f"'{self.makers[key]}'.  The module '{owner}' asks for the axes "
                    f"{spec.axes} and the data type {spec.dtype}.")
            users = self.readers[key] if access == "read" else self.writers[key]
            if owner not in users:
                users.append(owner)

    def Has(self, group, name):
        return (group, name) in self.specs

    def Get(self, group, name):
        key = (group, name)
        if key not in self.tensors:
            raise AttributeError(
                f"The field {group}.{name} does not exist.  The field maker "
                f"(mesh.Require) makes a field from its FieldSpec.")
        return self.tensors[key]

    def Convert(self, spec, value, shape):
        """
        Check `value` against the definition of a field and return the
        tensor to store.

        A tensor must agree with the field in:

        - the data type
        - the device
        - the shape

        A number fills the field.  The function converts all other values
        (arrays and lists) to the data type and the device of the field and
        then checks the shape.
        """
        if isinstance(value, tch.Tensor):
            if value.dtype != spec.dtype:
                raise TypeError(f"The field {spec.path} has the data type "
                                f"{spec.dtype}, but the tensor has {value.dtype}.")
            if value.device != self.device:
                raise ValueError(f"The field {spec.path} is on the device "
                                 f"{self.device}, but the tensor is on {value.device}.")
            tensor = value
        elif isinstance(value, numbers.Number):
            return tch.full(shape, value, dtype=spec.dtype, device=self.device)
        else:
            tensor = tch.as_tensor(value, dtype=spec.dtype, device=self.device)
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"The field {spec.path} has the shape {tuple(shape)}, "
                             f"but the value has the shape {tuple(tensor.shape)}.")
        return tensor.contiguous()

    def Set(self, group, name, value):
        key = (group, name)
        if key not in self.specs:
            raise AttributeError(
                f"The field {group}.{name} does not exist.  The field maker "
                f"(mesh.Require) makes a field from its FieldSpec.")
        spec = self.specs[key]
        # The write copies the values into the tensor of the field.  A stored
        # reference to the tensor of the caller would let two fields, or a
        # field and a variable of the caller, change together
        tensor = self.tensors[key]
        if isinstance(value, numbers.Number):
            tensor.fill_(value)
        else:
            tensor.copy_(self.Convert(spec, value, tensor.shape))

    def GroupSpecs(self, group):
        return [spec for spec in self.specs.values() if spec.group == group]

    def Describe(self):
        """
        Text table of all fields with their:

        - shapes
        - units
        - users
        """
        rows = [("field", "shape", "unit", "made by", "read by", "written by")]
        for key, spec in self.specs.items():
            rows.append((spec.path, str(tuple(self.tensors[key].shape)), spec.units,
                         self.makers[key], ", ".join(self.readers[key]),
                         ", ".join(self.writers[key])))
        widths = [max(len(row[column]) for row in rows) for column in range(6)]
        lines = ["  ".join(text.ljust(width) for text, width in zip(row, widths)).rstrip()
                 for row in rows]
        lines.insert(1, "  ".join("-" * width for width in widths))
        return "\n".join(lines)

class FieldGroup:
    """
    One group of fields, for example mesh.gas.

    An attribute read returns the tensor of the field.  An attribute write
    copies the values into the tensor of the field after it checks:

    - the shape
    - the data type
    - the device

    A group of a block reads and writes only the rows of its cells.
    """

    def __init__(self, store, group, cell_start=None, cell_stop=None):
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_cell_start", cell_start)
        object.__setattr__(self, "_cell_stop", cell_stop)

    def __getattr__(self, name):
        tensor = self._store.Get(self._group, name)
        if self._cell_start is None:
            return tensor
        return tensor[self._cell_start:self._cell_stop]

    def __setattr__(self, name, value):
        if self._cell_start is None:
            self._store.Set(self._group, name, value)
            return
        store = self._store
        tensor = store.Get(self._group, name)
        spec = store.specs[(self._group, name)]
        rows = tensor[self._cell_start:self._cell_stop]
        rows.copy_(store.Convert(spec, value, rows.shape))

    def __contains__(self, name):
        return self._store.Has(self._group, name)

    def Fields(self):
        """The list of the FieldSpec objects of this group."""
        return self._store.GroupSpecs(self._group)

    def __repr__(self):
        names = ", ".join(spec.name for spec in self.Fields())
        return f"FieldGroup({self._group}: {names})"
