import dataclasses
import os
import h5py
import numpy as np
import torch as tch

class Snapshot:
    """
    Writer of mesh fields to an HDF5 file, with one row for each call.

    The writer reads these properties from the FieldSpec objects of the mesh:

    - the names
    - the shapes
    - the units

    A new field thus needs no change to this code.

    The file has:

    - t: (n_rows,) time of the mesh at each call [s].
    - geometry/<name>: (n_rows, ...) each tensor of the geometry of the mesh.
    - <group>/<name>: (n_rows, n_cells, ...) each selected field, with these
      attributes:
      - units
      - description
      - axes

    Parameters
    ----------
    path : str
        The file.  The writer replaces a file that exists.
    groups : iterable of str, optional
        The field groups to write.  The default is ("gas", "radiation").
        The writer leaves out the fields of a group that have an axis in
        LARGE_AXES: one row of such a field for each time step makes a very
        large file.
    fields : iterable of FieldSpec, optional
        Fields to write in addition to the groups, for example
        [radpy.fields.J_NU].  A field in this list can have a large axis.
    """
    LARGE_AXES = ("levels", "spectrum_bins", "lines", "line_upper_levels")

    def __init__(self, path, groups=("gas", "radiation"), fields=()):
        self.path = path
        self.groups = tuple(groups)
        self.fields = tuple(fields)
        self.n_rows = 0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with h5py.File(path, "w"):
            pass

    def _Selected(self, mesh):
        named = {spec.path for spec in self.fields}
        return [spec for spec in mesh.Fields()
                if spec.path in named or (
                    spec.group in self.groups
                    and not any(axis in self.LARGE_AXES for axis in spec.axes))]

    @staticmethod
    def _Append(file, name, row, n_rows, attributes=None):
        """Write `row` as the row n_rows of the dataset `name`."""
        row = np.asarray(row)
        if name not in file:
            # A field that an operator made after the first call has NaN (or
            # zero for integers) in the rows before
            fill = np.nan if np.issubdtype(row.dtype, np.floating) else 0
            # Each row is one chunk.  HDF5 compresses a full chunk again when
            # a part of it changes, and the automatic chunks of h5py contain
            # many rows, so each call would compress the rows before it again.
            # A row with one value or no values uses the automatic chunks
            chunks = (1,) + row.shape if row.size > 1 else True
            dataset = file.create_dataset(name, shape=(n_rows,) + row.shape,
                                          maxshape=(None,) + row.shape, dtype=row.dtype,
                                          fillvalue=fill, chunks=chunks, compression="gzip")
            for key, value in (attributes or {}).items():
                dataset.attrs[key] = value
        dataset = file[name]
        dataset.resize(n_rows + 1, axis=0)
        dataset[n_rows] = row

    def __call__(self, mesh):
        """Add one row with the state of the mesh at this time."""
        with h5py.File(self.path, "a") as file:
            self._Append(file, "t", np.float64(mesh.t), self.n_rows, dict(units="s"))
            for field in dataclasses.fields(mesh.geometry):
                value = getattr(mesh.geometry, field.name)
                if isinstance(value, tch.Tensor):
                    self._Append(file, f"geometry/{field.name}", value.detach().cpu().numpy(),
                                 self.n_rows)
            for spec in self._Selected(mesh):
                tensor = getattr(getattr(mesh, spec.group), spec.name)
                self._Append(file, spec.path.replace(".", "/"), tensor.detach().cpu().numpy(),
                             self.n_rows,
                             dict(units=spec.units, description=spec.description,
                                  axes=",".join(spec.axes)))
        self.n_rows += 1

def ReadSnapshot(path):
    """
    Read a snapshot file.

    Returns
    -------
    dict
        Each dataset of the file as a numpy array, with keys such as
        "geometry/r_borders" and "gas/T_gas".
    """
    out = {}
    with h5py.File(path, "r") as file:
        def Visit(name, item):
            if isinstance(item, h5py.Dataset):
                out[name] = item[:]
        file.visititems(Visit)
    return out
