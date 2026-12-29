from . import Spherical_1D
from ....mesh.spherical import Spherical1D

# A geometry module holds the code of the DDMC transport that is specific to
# one mesh class.  A face has the same number as in the tracking module of
# the mesh class.  The faces are in pairs: the face f of a cell and the face
# f XOR 1 of the neighbor cell behind it are the same surface.  A module
# supplies:
#   GEOMETRY             value of DdmcTables.geometry for the DDMC kernel
#   N_FACES              number of faces of a cell
#   FACE_BORDERS         name of the mesh border behind each face number
#   FaceAreaOverVolume   (n_cells, N_FACES) area of each face divided by the
#                        cell volume [cm^-1]
#   FaceWidth            (n_cells, N_FACES) length of the cell along the
#                        normal of each face [cm]
#   Neighbor             (n_cells, N_FACES) cell behind each face, or -1
#   RegionWidth          (n_cells,) length of the cell for the optical depth
#                        tests of the region and of the lump [cm]
#   ExpansionRate        (n_cells,) (1 / 3) div v of the flow [s^-1]
#   InnerSpeed           (n_cells,) speed of the cell for a speed limit of
#                        the region [cm s^-1]
#   KernelGeometry       the geometry arrays of the kernel

_geometries = {}

def Register(mesh_class, geometry):
    """Connect a mesh class to its geometry module."""
    _geometries[mesh_class] = geometry

def GeometryFor(mesh):
    """The geometry module for the class of `mesh`."""
    for mesh_class in type(mesh).__mro__:
        if mesh_class in _geometries:
            return _geometries[mesh_class]
    known = ", ".join(sorted(mesh_class.__name__ for mesh_class in _geometries))
    raise TypeError(
        f"The DDMC transport has no geometry module for the mesh class "
        f"{type(mesh).__name__}.  The mesh classes with a geometry module are: {known}.")

Register(Spherical1D, Spherical_1D)
