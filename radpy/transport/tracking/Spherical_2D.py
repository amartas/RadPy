import math
import torch as tch

GEOMETRY = 1
# Faces 0 and 1 are the inner and outer spheres of a cell.  Faces 2 and 3
# are the cones at the smaller and the larger polar angle
FACE_BORDERS = ("r_inner", "r_outer", "phi_low", "phi_high")

def NegativeCosBorders(mesh):
    """
    (n_phi + 1,) -cos(phi) of the cone borders.  This coordinate increases
    with the polar angle, so a sorted search finds the cone index.
    """
    return (-tch.cos(mesh.geometry.phi_borders)).contiguous()

def ShellAndCone(mesh, X):
    """
    Shell and cone of each position, before the limits of the mesh.

    Returns
    -------
    shell : tch.Tensor
        (N,) index of the shell.  It is -1 below the first shell border and
        n_r above the last shell border.
    cone : tch.Tensor
        (N,) index of the polar cell, with the same rule.
    negative_cos : tch.Tensor
        (N,) -cos(phi) of each position.
    negative_cos_borders : tch.Tensor
        (n_phi + 1,) -cos(phi) of the cone borders.
    """
    geometry = mesh.geometry
    radius = tch.linalg.vector_norm(X, dim=1)
    negative_cos = (-X[:, 2] / radius.clamp_min(1e-30)).clamp(-1.0, 1.0)
    negative_cos_borders = NegativeCosBorders(mesh)
    shell = tch.bucketize(radius, geometry.r_borders) - 1
    cone = tch.bucketize(negative_cos, negative_cos_borders) - 1
    return shell, cone, negative_cos, negative_cos_borders

def Locate(mesh, X):
    """
    Cell of each position.

    Returns
    -------
    cell : tch.Tensor
        (N,) flat cell index i_r * n_phi + i_phi, or -1 for a position that
        is not in the mesh.
    face : tch.Tensor
        (N,) number of the border face that an outside position is behind.
    """
    geometry = mesh.geometry
    n_r, n_phi = geometry.n_r, geometry.n_phi
    shell, cone, negative_cos, negative_cos_borders = ShellAndCone(mesh, X)
    below_r = shell < 0
    above_r = shell >= n_r
    below_phi = negative_cos < negative_cos_borders[0]
    above_phi = negative_cos > negative_cos_borders[-1]
    if "r_inner" not in mesh.borders:
        below_r = tch.zeros_like(below_r)
    face = tch.zeros_like(shell)
    face = tch.where(above_phi, tch.full_like(face, 3), face)
    face = tch.where(below_phi, tch.full_like(face, 2), face)
    face = tch.where(below_r, tch.full_like(face, 0), face)
    face = tch.where(above_r, tch.full_like(face, 1), face)
    outside = below_r | above_r | below_phi | above_phi
    cell = shell.clamp(0, n_r - 1) * n_phi + cone.clamp(0, n_phi - 1)
    return tch.where(outside, tch.full_like(cell, -1), cell), face

def NearestCell(mesh, X):
    """(N,) index of the cell that is nearest to each position."""
    geometry = mesh.geometry
    shell, cone, _, _ = ShellAndCone(mesh, X)
    return shell.clamp(0, geometry.n_r - 1) * geometry.n_phi + cone.clamp(0, geometry.n_phi - 1)

def SamplePosition(mesh, cells):
    """(N, 3) random positions, uniform in the volume of each cell of `cells`."""
    geometry = mesh.geometry
    n_samples = int(cells.numel())
    i_r = cells // geometry.n_phi
    i_phi = cells - i_r * geometry.n_phi
    uniform = tch.rand((n_samples, 3), device=mesh.device, dtype=mesh.dtype)
    r_inner_cubed = geometry.r_borders[i_r] ** 3
    r_outer_cubed = geometry.r_borders[i_r + 1] ** 3
    radius = (r_inner_cubed + uniform[:, 0] * (r_outer_cubed - r_inner_cubed)) ** (1.0 / 3.0)
    # The volume is uniform in the cosine of the polar angle
    cos_borders = tch.cos(geometry.phi_borders)
    cos_polar = cos_borders[i_phi] + uniform[:, 1] * (cos_borders[i_phi + 1]
                                                      - cos_borders[i_phi])
    sin_polar = tch.sqrt((1.0 - cos_polar * cos_polar).clamp_min(0.0))
    azimuth = 2.0 * math.pi * uniform[:, 2]
    return tch.stack((radius * sin_polar * tch.cos(azimuth),
                      radius * sin_polar * tch.sin(azimuth), radius * cos_polar), dim=1)

def OutwardNormal(mesh, X, face):
    """(N, 3) unit normal of the border face `face` at X, out of the mesh."""
    radial = tch.nn.functional.normalize(X, dim=1)
    cos_polar = radial[:, 2]
    sin_polar = tch.sqrt((1.0 - cos_polar * cos_polar).clamp_min(1e-30))
    z_axis = tch.zeros_like(X)
    z_axis[:, 2] = 1.0
    # Unit vector in the direction of the increasing polar angle
    polar = (cos_polar[:, None] * radial - z_axis) / sin_polar[:, None]
    sign = tch.where((face == 0) | (face == 2), -1.0, 1.0).to(X.dtype)
    return sign[:, None] * tch.where((face < 2)[:, None], radial, polar)

def KernelGeometry(mesh, device):
    """
    The geometry arrays of the kernel on `device`.

    Returns
    -------
    arrays : tuple of tch.Tensor
        - geometry_values_0: shell borders
        - geometry_values_1: -cos(phi) of the cone borders
        - geometry_values_2: shell borders again (the kernel does not read
          this array)
    counts : tuple of int
        - geometry_size_0: number of shells
        - geometry_size_1: number of cones
        - geometry_size_2: 1
    """
    geometry = mesh.geometry
    r_borders = geometry.r_borders.contiguous().to(device)
    arrays = (r_borders, NegativeCosBorders(mesh).to(device), r_borders)
    return arrays, (geometry.n_r, geometry.n_phi, 1)
