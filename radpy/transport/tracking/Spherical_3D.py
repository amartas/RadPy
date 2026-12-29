import math
import torch as tch
from . import Spherical_2D

GEOMETRY = 2
# Faces 0 and 1 are the inner and outer spheres of a cell.  Faces 2 and 3
# are the cones at the smaller and the larger polar angle.  Faces 4 and 5
# are the half-planes at the smaller and the larger azimuth
FACE_BORDERS = ("r_inner", "r_outer", "phi_low", "phi_high", "theta_low", "theta_high")

def Azimuth(X):
    """
    (N,) azimuth of each position [rad] in [0, 2 pi], from the +x axis in the
    direction of the +y axis.
    """
    return tch.remainder(tch.atan2(X[:, 1], X[:, 0]), 2.0 * math.pi)

def IsFullCircle(mesh):
    """True when the azimuth cells of the mesh are a full circle."""
    return "theta_low" not in mesh.borders

def _AzimuthCell(mesh, X):
    """
    Azimuth cell of each position.

    Returns
    -------
    i_theta : tch.Tensor
        (N,) index of the azimuth cell that holds the position.  For a
        position outside of the azimuth range of a wedge, it is the index of
        the azimuth cell at the nearer azimuth border.
    below, above : tch.Tensor
        (N,) bool.  The position is outside of the azimuth range of a wedge,
        and the nearer azimuth border is theta_low (below) or theta_high
        (above).
    """
    theta_borders = mesh.geometry.theta_borders
    n_theta = mesh.geometry.n_theta
    azimuth = Azimuth(X)
    i_theta = (tch.bucketize(azimuth, theta_borders) - 1).clamp(0, n_theta - 1)
    if IsFullCircle(mesh):
        not_outside = tch.zeros_like(i_theta, dtype=tch.bool)
        return i_theta, not_outside, not_outside
    outside = (azimuth < theta_borders[0]) | (azimuth > theta_borders[-1])
    # Angles from the position to the two borders through the part of the
    # circle that the wedge does not fill
    angle_to_low = tch.remainder(theta_borders[0] - azimuth, 2.0 * math.pi)
    angle_to_high = tch.remainder(azimuth - theta_borders[-1], 2.0 * math.pi)
    below = outside & (angle_to_low <= angle_to_high)
    above = outside & ~below
    i_theta = tch.where(below, tch.zeros_like(i_theta), i_theta)
    i_theta = tch.where(above, tch.full_like(i_theta, n_theta - 1), i_theta)
    return i_theta, below, above

def Locate(mesh, X):
    """
    Cell of each position.

    Returns
    -------
    cell : tch.Tensor
        (N,) flat cell index (i_r * n_phi + i_phi) * n_theta + i_theta, or -1
        for a position that is not in the mesh.
    face : tch.Tensor
        (N,) number of the border face that an outside position is behind.
    """
    geometry = mesh.geometry
    n_r, n_phi, n_theta = geometry.n_r, geometry.n_phi, geometry.n_theta
    shell, cone, negative_cos, negative_cos_borders = Spherical_2D.ShellAndCone(mesh, X)
    i_theta, below_theta, above_theta = _AzimuthCell(mesh, X)
    below_r = shell < 0
    above_r = shell >= n_r
    below_phi = negative_cos < negative_cos_borders[0]
    above_phi = negative_cos > negative_cos_borders[-1]
    if "r_inner" not in mesh.borders:
        below_r = tch.zeros_like(below_r)
    face = tch.zeros_like(shell)
    face = tch.where(above_theta, tch.full_like(face, 5), face)
    face = tch.where(below_theta, tch.full_like(face, 4), face)
    face = tch.where(above_phi, tch.full_like(face, 3), face)
    face = tch.where(below_phi, tch.full_like(face, 2), face)
    face = tch.where(below_r, tch.full_like(face, 0), face)
    face = tch.where(above_r, tch.full_like(face, 1), face)
    outside = below_r | above_r | below_phi | above_phi | below_theta | above_theta
    cell = ((shell.clamp(0, n_r - 1) * n_phi + cone.clamp(0, n_phi - 1)) * n_theta
            + i_theta)
    return tch.where(outside, tch.full_like(cell, -1), cell), face

def NearestCell(mesh, X):
    """(N,) index of the cell that is nearest to each position."""
    geometry = mesh.geometry
    shell, cone, _, _ = Spherical_2D.ShellAndCone(mesh, X)
    i_theta, _, _ = _AzimuthCell(mesh, X)
    return ((shell.clamp(0, geometry.n_r - 1) * geometry.n_phi
             + cone.clamp(0, geometry.n_phi - 1)) * geometry.n_theta + i_theta)

def SamplePosition(mesh, cells):
    """(N, 3) random positions, uniform in the volume of each cell of `cells`."""
    geometry = mesh.geometry
    n_samples = int(cells.numel())
    i_r = cells // (geometry.n_phi * geometry.n_theta)
    cell_in_shell = cells - i_r * (geometry.n_phi * geometry.n_theta)
    i_phi = cell_in_shell // geometry.n_theta
    i_theta = cell_in_shell - i_phi * geometry.n_theta
    uniform = tch.rand((n_samples, 3), device=mesh.device, dtype=mesh.dtype)
    r_inner_cubed = geometry.r_borders[i_r] ** 3
    r_outer_cubed = geometry.r_borders[i_r + 1] ** 3
    radius = (r_inner_cubed + uniform[:, 0] * (r_outer_cubed - r_inner_cubed)) ** (1.0 / 3.0)
    # The volume is uniform in the cosine of the polar angle and in the azimuth
    cos_borders = tch.cos(geometry.phi_borders)
    cos_polar = cos_borders[i_phi] + uniform[:, 1] * (cos_borders[i_phi + 1]
                                                      - cos_borders[i_phi])
    sin_polar = tch.sqrt((1.0 - cos_polar * cos_polar).clamp_min(0.0))
    theta_borders = geometry.theta_borders
    azimuth = theta_borders[i_theta] + uniform[:, 2] * (theta_borders[i_theta + 1]
                                                        - theta_borders[i_theta])
    return tch.stack((radius * sin_polar * tch.cos(azimuth),
                      radius * sin_polar * tch.sin(azimuth), radius * cos_polar), dim=1)

def OutwardNormal(mesh, X, face):
    """(N, 3) unit normal of the border face `face` at X, out of the mesh."""
    theta_borders = mesh.geometry.theta_borders
    is_low = face == 4
    border_azimuth = tch.where(is_low, theta_borders[0], theta_borders[-1])
    # The normal of a half-plane at the azimuth theta in the direction of the
    # increasing azimuth is (-sin(theta), cos(theta), 0)
    sign = tch.where(is_low, -1.0, 1.0).to(X.dtype)
    half_plane_normal = tch.stack((-sign * tch.sin(border_azimuth),
                                   sign * tch.cos(border_azimuth),
                                   tch.zeros_like(border_azimuth)), dim=1)
    return tch.where((face >= 4)[:, None], half_plane_normal,
                     Spherical_2D.OutwardNormal(mesh, X, face))

def HalfPlaneDirections(mesh):
    """
    (n_theta + 1, 2) cosine and sine of the azimuth of each half-plane
    border.  The row of a border is the horizontal unit vector in its
    half-plane.
    """
    theta_borders = mesh.geometry.theta_borders
    directions = tch.stack((tch.cos(theta_borders), tch.sin(theta_borders)), dim=1)
    if IsFullCircle(mesh):
        # The first and the last border of a full circle are the same
        # half-plane, and rounding must not make them different
        directions[-1] = directions[0]
    return directions.contiguous()

def KernelGeometry(mesh, device):
    """
    The geometry arrays of the kernel on `device`.

    Returns
    -------
    arrays : tuple of tch.Tensor
        - geometry_values_0: shell borders
        - geometry_values_1: -cos(phi) of the cone borders
        - geometry_values_2: cosine and sine of the azimuth of the
          half-plane borders
    counts : tuple of int
        - geometry_size_0: number of shells
        - geometry_size_1: number of cones
        - geometry_size_2: number of azimuth cells
    """
    geometry = mesh.geometry
    arrays = (geometry.r_borders.contiguous().to(device),
              Spherical_2D.NegativeCosBorders(mesh).to(device),
              HalfPlaneDirections(mesh).to(device))
    return arrays, (geometry.n_r, geometry.n_phi, geometry.n_theta)
