from . import Spherical_1D, Spherical_2D, Spherical_3D, Voronoi_3D
from ...mesh.spherical import Spherical1D, Spherical2D, Spherical3D
from ...mesh.voronoi import Voronoi3D

# A tracking module holds the code of the packet transport that is specific
# to one mesh class.  It supplies:
#   GEOMETRY          value of ImcTables.geometry for the IMC kernel
#   HAS_DIFFUSION_INTERFACE   True when the kernel variant of the mesh class
#                     has the interface to a diffusion region (optional)
#   FACE_BORDERS      name of the mesh border behind each face number
#   Locate            cell of each position, and the face that an outside
#                     position is behind
#   NearestCell       cell that is nearest to each position
#   SamplePosition    random positions in cells, uniform in volume
#   OutwardNormal     unit normal of a border face
#   KernelGeometry    the geometry arrays of the kernel

_trackers = {}

def Register(mesh_class, tracker):
    """Connect a mesh class to its tracking module."""
    _trackers[mesh_class] = tracker

def TrackerFor(mesh):
    """The tracking module for the class of `mesh`."""
    for mesh_class in type(mesh).__mro__:
        if mesh_class in _trackers:
            return _trackers[mesh_class]
    known = ", ".join(sorted(mesh_class.__name__ for mesh_class in _trackers))
    raise TypeError(
        f"The packet transport has no tracking module for the mesh class "
        f"{type(mesh).__name__}.  The mesh classes with a tracking module are: {known}.")

Register(Spherical1D, Spherical_1D)
Register(Spherical2D, Spherical_2D)
Register(Spherical3D, Spherical_3D)
Register(Voronoi3D, Voronoi_3D)
