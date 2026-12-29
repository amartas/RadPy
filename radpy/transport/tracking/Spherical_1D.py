import torch as tch
from ...utils import Sampling as smp

GEOMETRY = 0
# Face 0 is the inner sphere of a cell and face 1 is the outer sphere
FACE_BORDERS = ("r_inner", "r_outer")
# The kernel variant of this mesh class has the interface to a diffusion
# region
HAS_DIFFUSION_INTERFACE = True

def Locate(mesh, X):
    """
    Cell of each position.

    Returns
    -------
    cell : tch.Tensor
        (N,) cell index, or -1 for a position that is not in the mesh.
    face : tch.Tensor
        (N,) number of the border face that an outside position is behind.
    """
    r_borders = mesh.geometry.r_borders
    radius = tch.linalg.vector_norm(X, dim=1)
    shell = tch.bucketize(radius, r_borders) - 1
    below = shell < 0
    above = shell >= mesh.n_cells
    face = above.to(tch.long)
    if "r_inner" not in mesh.borders:
        # The center of a full sphere is in the first cell
        shell = shell.clamp_min(0)
        below = tch.zeros_like(below)
    cell = tch.where(below | above, tch.full_like(shell, -1), shell)
    return cell, face

def NearestCell(mesh, X):
    """(N,) index of the cell that is nearest to each position."""
    radius = tch.linalg.vector_norm(X, dim=1)
    return (tch.bucketize(radius, mesh.geometry.r_borders) - 1).clamp(0, mesh.n_cells - 1)

def SamplePosition(mesh, cells):
    """(N, 3) random positions, uniform in the volume of each cell of `cells`."""
    geometry = mesh.geometry
    n_samples = int(cells.numel())
    uniform = tch.rand(n_samples, device=mesh.device, dtype=mesh.dtype)
    r_inner_cubed = geometry.r_inner[cells] ** 3
    r_outer_cubed = geometry.r_outer[cells] ** 3
    radius = (r_inner_cubed + uniform * (r_outer_cubed - r_inner_cubed)) ** (1.0 / 3.0)
    return radius[:, None] * smp.IsotropicDirections(n_samples, device=mesh.device,
                                                     dtype=mesh.dtype)

def OutwardNormal(mesh, X, face):
    """(N, 3) unit normal of the border face `face` at X, out of the mesh."""
    radial = tch.nn.functional.normalize(X, dim=1)
    sign = tch.where(face == 0, -1.0, 1.0).to(X.dtype)
    return sign[:, None] * radial

def KernelGeometry(mesh, device):
    """
    The geometry arrays of the kernel on `device`.

    Returns
    -------
    arrays : tuple of tch.Tensor
        - geometry_values_0: inner radius of each cell
        - geometry_values_1: outer radius of each cell
        - geometry_values_2: shell borders
    counts : tuple of int
        - geometry_size_0: number of cells
        - geometry_size_1: 1
        - geometry_size_2: 1
    """
    geometry = mesh.geometry
    arrays = (geometry.r_inner.contiguous().to(device), geometry.r_outer.contiguous().to(device),
              geometry.r_borders.contiguous().to(device))
    return arrays, (mesh.n_cells, 1, 1)
