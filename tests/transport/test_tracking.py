import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy.transport.IMC import tracking

DEVICE = "cpu"

def _Hollow1D():
    return rp.mesh.Spherical1D(np.linspace(2.0, 6.0, 5), device=DEVICE)

def _Wedge2D():
    return rp.mesh.Spherical2D(np.linspace(2.0, 6.0, 5), [0.5, 1.0, 1.5, 2.0], device=DEVICE)

def _Wedge3D():
    return rp.mesh.Spherical3D(np.linspace(2.0, 6.0, 5), [0.5, 1.0, 1.5, 2.0],
                               [0.4, 1.0, 1.6, 2.5], device=DEVICE)

def _Full3D():
    return rp.mesh.Spherical3D(np.linspace(0.0, 4.0, 5), np.linspace(0.0, math.pi, 4),
                               np.linspace(0.0, 2.0 * math.pi, 6), device=DEVICE)

def _At(radius, phi=0.5 * math.pi, theta=0.0):
    """(N, 3) positions at the radii in the direction of the two angles."""
    radius = tch.as_tensor(radius, dtype=tch.float64)
    phi = tch.as_tensor(phi, dtype=tch.float64).expand_as(radius)
    theta = tch.as_tensor(theta, dtype=tch.float64).expand_as(radius)
    return tch.stack((radius * tch.sin(phi) * tch.cos(theta),
                      radius * tch.sin(phi) * tch.sin(theta), radius * tch.cos(phi)), dim=1)

def test_a_mesh_class_without_a_tracking_module_gives_a_clear_error():
    class OtherMesh(rp.mesh.Mesh):
        pass

    with pytest.raises(TypeError, match="no tracking module for the mesh class OtherMesh"):
        tracking.TrackerFor(OtherMesh(3, device=DEVICE))
    assert tracking.TrackerFor(_Hollow1D()) is tracking.Spherical_1D
    assert tracking.TrackerFor(_Wedge2D()) is tracking.Spherical_2D
    assert tracking.TrackerFor(_Wedge3D()) is tracking.Spherical_3D

def test_locate_spherical_1d():
    mesh = _Hollow1D()
    cell, face = tracking.Spherical_1D.Locate(mesh, _At([2.5, 3.5, 5.99, 1.0, 7.0]))
    assert cell.tolist() == [0, 1, 3, -1, -1]
    assert face[3:].tolist() == [0, 1]
    assert tracking.Spherical_1D.NearestCell(mesh, _At([1.0, 7.0])).tolist() == [0, 3]

def test_the_center_of_a_full_sphere_is_in_the_first_cell():
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 4.0, 5), device=DEVICE)
    cell, _ = tracking.Spherical_1D.Locate(mesh, tch.zeros((1, 3), dtype=tch.float64))
    assert cell.tolist() == [0]

def test_locate_spherical_2d():
    mesh = _Wedge2D()
    radius = [2.5, 2.5, 5.5, 1.0, 7.0, 3.5, 3.5]
    phi = [0.7, 1.7, 1.2, 1.2, 1.2, 0.2, 2.5]
    cell, face = tracking.Spherical_2D.Locate(mesh, _At(radius, tch.tensor(phi)))
    # The flat index is i_r * n_phi + i_phi
    assert cell.tolist() == [0, 2, 3 * 3 + 1, -1, -1, -1, -1]
    assert face[3:].tolist() == [0, 1, 2, 3]
    nearest = tracking.Spherical_2D.NearestCell(mesh, _At(radius, tch.tensor(phi)))
    assert nearest[3:].tolist() == [1, 3 * 3 + 1, 1 * 3 + 0, 1 * 3 + 2]

def test_locate_spherical_3d_wedge():
    mesh = _Wedge3D()
    radius = [2.5, 2.5, 5.5, 1.0, 7.0, 3.5, 3.5, 3.5, 3.5, 3.5, 3.5]
    phi = [0.7, 1.7, 1.2, 1.2, 1.2, 0.2, 2.5, 1.2, 1.2, 1.2, 1.2]
    theta = [0.5, 2.0, 1.3, 1.3, 1.3, 1.3, 1.3, 0.2, 3.0, 6.2, 4.5]
    X = _At(radius, phi, theta)
    cell, face = tracking.Spherical_3D.Locate(mesh, X)
    # The flat index is (i_r * n_phi + i_phi) * n_theta + i_theta
    assert cell[:3].tolist() == [0, (0 * 3 + 2) * 3 + 2, (3 * 3 + 1) * 3 + 1]
    assert cell[3:].tolist() == [-1] * 8
    # The azimuths 6.2 and 4.5 are outside of the wedge from 0.4 to 2.5.  The
    # nearer border around the circle is theta_low for 6.2 and theta_high
    # for 4.5
    assert face[3:].tolist() == [0, 1, 2, 3, 4, 5, 4, 5]
    nearest = tracking.Spherical_3D.NearestCell(mesh, X)
    assert tch.equal(nearest[:3], cell[:3])
    assert nearest[3:].tolist() == [4, 31, 10, 16, 12, 14, 12, 14]

def test_locate_spherical_3d_full_circle():
    mesh = _Full3D()
    two_pi = 2.0 * math.pi
    theta = [0.0, 0.1 * two_pi, 0.35 * two_pi, 0.99 * two_pi, two_pi - 1e-13]
    X = _At([1.5] * 5, [1.5] * 5, theta)
    cell, _ = tracking.Spherical_3D.Locate(mesh, X)
    in_shell_1 = (1 * 3 + 1) * 5
    assert cell.tolist() == [in_shell_1, in_shell_1, in_shell_1 + 1, in_shell_1 + 4,
                             in_shell_1 + 4]
    # A position on the two sides of the half-plane at the azimuth zero
    below_x_axis = tch.tensor([[1.5, -1e-20, 0.0], [1.5, 1e-20, 0.0]], dtype=tch.float64)
    cell, _ = tracking.Spherical_3D.Locate(mesh, below_x_axis)
    assert cell.tolist() == [in_shell_1 + 4, in_shell_1]
    # The center and the axis of a full sphere are in the mesh
    on_axis = tch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5], [0.0, 0.0, -2.5]],
                         dtype=tch.float64)
    cell, _ = tracking.Spherical_3D.Locate(mesh, on_axis)
    assert bool((cell >= 0).all())
    assert (cell // 15).tolist() == [0, 2, 2]

@pytest.mark.parametrize("make_mesh", [_Hollow1D, _Wedge2D, _Wedge3D, _Full3D])
def test_sampled_positions_are_in_their_cells(make_mesh):
    mesh = make_mesh()
    tracker = tracking.TrackerFor(mesh)
    cells = tch.arange(mesh.n_cells).repeat_interleave(2000)
    X = tracker.SamplePosition(mesh, cells)
    located, _ = tracker.Locate(mesh, X)
    assert tch.equal(located, cells)

# For positions that are uniform in volume, the mean of r^3 in a shell is the
# mean of the cubes of its two radii
def test_sampled_positions_are_uniform_in_volume():
    mesh = _Wedge2D()
    cells = tch.full((200000,), 4, dtype=tch.long)
    X = tracking.Spherical_2D.SamplePosition(mesh, cells)
    radius = tch.linalg.vector_norm(X, dim=1)
    r_low, r_high = 3.0, 4.0
    assert abs(float((radius ** 3).mean()) / (0.5 * (r_low ** 3 + r_high ** 3)) - 1.0) < 3e-3
    cos_polar = X[:, 2] / radius
    assert abs(float(cos_polar.mean()) - 0.5 * (math.cos(1.0) + math.cos(1.5))) < 2e-3
    azimuth = tch.atan2(X[:, 1], X[:, 0])
    assert abs(float(azimuth.mean())) < 2e-2

def test_sampled_positions_are_uniform_in_volume_3d():
    mesh = _Wedge3D()
    # (i_r, i_phi, i_theta) = (1, 1, 2)
    cells = tch.full((200000,), (1 * 3 + 1) * 3 + 2, dtype=tch.long)
    X = tracking.Spherical_3D.SamplePosition(mesh, cells)
    radius = tch.linalg.vector_norm(X, dim=1)
    assert abs(float((radius ** 3).mean()) / (0.5 * (3.0 ** 3 + 4.0 ** 3)) - 1.0) < 3e-3
    cos_polar = X[:, 2] / radius
    assert abs(float(cos_polar.mean()) - 0.5 * (math.cos(1.0) + math.cos(1.5))) < 2e-3
    azimuth = tracking.Spherical_3D.Azimuth(X)
    assert float(azimuth.min()) >= 1.6 and float(azimuth.max()) <= 2.5
    assert abs(float(azimuth.mean()) - 0.5 * (1.6 + 2.5)) < 2e-3
    # The variance of a uniform distribution is width^2 / 12
    assert abs(float(azimuth.var()) / ((2.5 - 1.6) ** 2 / 12.0) - 1.0) < 1e-2

def test_outward_normals():
    mesh = _Wedge2D()
    X = _At([2.0, 6.0, 4.0, 4.0], tch.tensor([1.2, 1.2, 0.5, 2.0]))
    face = tch.tensor([0, 1, 2, 3])
    normal = tracking.Spherical_2D.OutwardNormal(mesh, X, face)
    radial = tch.nn.functional.normalize(X, dim=1)
    assert tch.allclose(normal[0], -radial[0]) and tch.allclose(normal[1], radial[1])
    # The normal of a cone is perpendicular to the radius.  It points to the
    # +z axis for the cone at the smaller polar angle
    assert abs(float((normal[2:] * radial[2:]).sum(dim=1).abs().max())) < 1e-12
    assert float(normal[2, 2]) > 0.0 and float(normal[3, 2]) < 0.0
    assert tch.allclose(tch.linalg.vector_norm(normal, dim=1),
                        tch.ones(4, dtype=tch.float64))

def test_outward_normals_3d():
    mesh = _Wedge3D()
    X = _At([2.0, 6.0, 4.0, 4.0, 4.0, 4.0], [1.2, 1.2, 0.5, 2.0, 1.2, 1.2],
            [1.3, 1.3, 1.3, 1.3, 0.4, 2.5])
    face = tch.tensor([0, 1, 2, 3, 4, 5])
    normal = tracking.Spherical_3D.OutwardNormal(mesh, X, face)
    assert tch.allclose(tch.linalg.vector_norm(normal, dim=1),
                        tch.ones(6, dtype=tch.float64))
    # The sphere and cone faces have the normals of the 2D mesh
    assert tch.allclose(normal[:4], tracking.Spherical_2D.OutwardNormal(mesh, X[:4], face[:4]))
    # The normal of a half-plane is perpendicular to the z axis and to the
    # radius.  It points to the smaller azimuth for theta_low and to the
    # larger azimuth for theta_high
    radial = tch.nn.functional.normalize(X, dim=1)
    assert float(normal[4:, 2].abs().max()) == 0.0
    assert float((normal[4:] * radial[4:]).sum(dim=1).abs().max()) < 1e-12
    azimuth_unit = tch.tensor([[-math.sin(0.4), math.cos(0.4), 0.0],
                               [-math.sin(2.5), math.cos(2.5), 0.0]], dtype=tch.float64)
    assert tch.allclose(normal[4], -azimuth_unit[0]) and tch.allclose(normal[5], azimuth_unit[1])
    # A position that is not on the border gets the normal of the border
    off_border = _At([4.0, 4.0], [1.2, 1.2], [0.1, 3.0])
    normal = tracking.Spherical_3D.OutwardNormal(mesh, off_border, tch.tensor([4, 5]))
    assert tch.allclose(normal[0], -azimuth_unit[0]) and tch.allclose(normal[1], azimuth_unit[1])

def test_kernel_geometry_3d():
    mesh = _Wedge3D()
    assert not tracking.Spherical_3D.IsFullCircle(mesh)
    (shell_borders, minus_cos_phi, half_planes), counts = tracking.Spherical_3D.KernelGeometry(
        mesh, DEVICE)
    assert counts == (4, 3, 3)
    assert shell_borders.tolist() == [2.0, 3.0, 4.0, 5.0, 6.0]
    assert tch.allclose(minus_cos_phi,
                        -tch.cos(tch.tensor([0.5, 1.0, 1.5, 2.0], dtype=tch.float64)))
    theta_borders = tch.tensor([0.4, 1.0, 1.6, 2.5], dtype=tch.float64)
    assert half_planes.shape == (4, 2) and half_planes.is_contiguous()
    assert tch.allclose(half_planes[:, 0], tch.cos(theta_borders))
    assert tch.allclose(half_planes[:, 1], tch.sin(theta_borders))
    # The first and the last half-plane of a full circle are equal
    mesh = _Full3D()
    assert tracking.Spherical_3D.IsFullCircle(mesh)
    (_, _, half_planes), counts = tracking.Spherical_3D.KernelGeometry(mesh, DEVICE)
    assert counts == (4, 3, 5)
    assert half_planes[0].tolist() == [1.0, 0.0] and half_planes[-1].tolist() == [1.0, 0.0]

def test_kernel_geometry():
    mesh = _Wedge2D()
    (shell_borders, minus_cos_phi, _), counts = tracking.Spherical_2D.KernelGeometry(mesh, DEVICE)
    assert counts == (4, 3, 1)
    assert tch.allclose(minus_cos_phi,
                        -tch.cos(tch.tensor([0.5, 1.0, 1.5, 2.0], dtype=tch.float64)))
    assert shell_borders.shape == (5,)
    (r_inner, r_outer, shell_borders), counts = tracking.Spherical_1D.KernelGeometry(
        _Hollow1D(), DEVICE)
    assert counts == (4, 1, 1) and r_inner.tolist() == [2.0, 3.0, 4.0, 5.0]
    assert r_outer.tolist() == [3.0, 4.0, 5.0, 6.0] and shell_borders.shape == (5,)
