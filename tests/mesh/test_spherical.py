import math
import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import fields
from radpy.mesh import FieldSpec

DEVICE = "cpu"

def test_volume_of_spherical_shells():
    r_borders = np.array([0.0, 1.0, 2.5, 4.0])
    mesh = rp.mesh.Spherical1D(r_borders, device=DEVICE)
    expected = 4.0 / 3.0 * math.pi * (r_borders[1:] ** 3 - r_borders[:-1] ** 3)
    assert np.allclose(mesh.geometry.volume.numpy(), expected, rtol=1e-14)
    assert abs(float(mesh.geometry.volume.sum()) - 4.0 / 3.0 * math.pi * 64.0) < 1e-10
    assert mesh.geometry.r_inner.tolist() == [0.0, 1.0, 2.5]
    assert mesh.geometry.r_outer.tolist() == [1.0, 2.5, 4.0]

def test_volume_of_2d_cells():
    r_borders = np.array([1.0, 2.0, 4.0])
    phi_borders = np.linspace(0.0, math.pi, 5)
    mesh = rp.mesh.Spherical2D(r_borders, phi_borders, device=DEVICE)
    assert mesh.n_cells == 8 and mesh.shape == (2, 4)
    volume = mesh.geometry.volume.numpy().reshape(2, 4)
    shell = 4.0 / 3.0 * math.pi * (r_borders[1:] ** 3 - r_borders[:-1] ** 3)
    # The cells of a shell fill the shell, and the polar symmetry gives
    # equal volumes for the cells at phi and at pi - phi
    assert np.allclose(volume.sum(axis=1), shell, rtol=1e-13)
    assert np.allclose(volume[:, 0], volume[:, 3], rtol=1e-13)
    solid_angle = 2.0 * math.pi * (math.cos(phi_borders[1]) - math.cos(phi_borders[2]))
    assert abs(volume[0, 1] - solid_angle / 3.0 * 7.0) < 1e-12
    # The flat index has the radius as the slowest axis
    assert mesh.geometry.r_inner.tolist() == [1.0] * 4 + [2.0] * 4
    assert np.allclose(mesh.geometry.phi_low.numpy(), np.tile(phi_borders[:-1], 2))
    assert np.allclose(mesh.geometry.phi_high.numpy(), np.tile(phi_borders[1:], 2))

def test_volume_of_3d_cells():
    r_borders = np.array([1.0, 2.0, 4.0])
    phi_borders = np.linspace(0.0, math.pi, 4)
    theta_borders = np.array([0.0, 1.0, 2.5, 2.0 * math.pi])
    mesh = rp.mesh.Spherical3D(r_borders, phi_borders, theta_borders, device=DEVICE)
    assert mesh.n_cells == 18 and mesh.shape == (2, 3, 3)
    volume = mesh.geometry.volume.numpy().reshape(2, 3, 3)
    shell = 4.0 / 3.0 * math.pi * (r_borders[1:] ** 3 - r_borders[:-1] ** 3)
    assert np.allclose(volume.sum(axis=(1, 2)), shell, rtol=1e-13)
    # The azimuth cells of one polar cell are the cell of the 2D mesh, and
    # each has the fraction of its volume that is its fraction of the circle
    mesh_2d = rp.mesh.Spherical2D(r_borders, phi_borders, device=DEVICE)
    assert np.allclose(volume.sum(axis=2), mesh_2d.geometry.volume.numpy().reshape(2, 3),
                       rtol=1e-13)
    azimuth_fraction = np.diff(theta_borders) / (2.0 * math.pi)
    assert np.allclose(volume / volume.sum(axis=2, keepdims=True),
                       azimuth_fraction[None, None, :], rtol=1e-13)
    # The flat index has the radius as the slowest axis and the azimuth as
    # the fastest axis
    geometry = mesh.geometry
    assert geometry.r_inner.tolist() == [1.0] * 9 + [2.0] * 9
    assert geometry.r_outer.tolist() == [2.0] * 9 + [4.0] * 9
    assert np.allclose(geometry.phi_low.numpy(), np.tile(np.repeat(phi_borders[:-1], 3), 2))
    assert np.allclose(geometry.phi_high.numpy(), np.tile(np.repeat(phi_borders[1:], 3), 2))
    assert np.allclose(geometry.theta_low.numpy(), np.tile(theta_borders[:-1], 6))
    assert np.allclose(geometry.theta_high.numpy(), np.tile(theta_borders[1:], 6))

def test_borders_of_the_3d_mesh():
    full_circle = [0.0, math.pi, 2.0 * math.pi]
    full = rp.mesh.Spherical3D([0.0, 1.0], [0.0, 1.0, math.pi], full_circle, device=DEVICE)
    assert full.borders == {"r_outer": "open"}
    # A full circle of azimuth cells has no azimuth border
    cut = rp.mesh.Spherical3D([0.5, 1.0], [0.5, 1.0, 2.0], full_circle, device=DEVICE)
    assert cut.borders == {"r_inner": "reflect", "r_outer": "open", "phi_low": "reflect",
                           "phi_high": "reflect"}
    for theta_borders in ([0.5, 1.0, 2.0], [0.0, 1.0, 2.0], [1.0, 2.0 * math.pi]):
        wedge = rp.mesh.Spherical3D([0.0, 1.0], [0.0, math.pi], theta_borders, device=DEVICE)
        assert wedge.borders == {"r_outer": "open", "theta_low": "reflect",
                                 "theta_high": "reflect"}
    wedge.SetBorder("theta_low", "open")
    wedge.SetBorder("theta_high", "absorb")
    assert wedge.borders["theta_low"] == "open" and wedge.borders["theta_high"] == "absorb"
    with pytest.raises(KeyError, match="theta_low"):
        full.SetBorder("theta_low", "open")
    with pytest.raises(ValueError, match="r_inner"):
        cut.SetBorder("r_inner", "open")

def test_borders_and_default_conditions():
    solid = rp.mesh.Spherical1D([0.0, 1.0, 2.0], device=DEVICE)
    assert solid.borders == {"r_outer": "open"}
    hollow = rp.mesh.Spherical1D([0.5, 1.0, 2.0], device=DEVICE)
    assert hollow.borders == {"r_inner": "reflect", "r_outer": "open"}
    full = rp.mesh.Spherical2D([0.0, 1.0], [0.0, 1.0, math.pi], device=DEVICE)
    assert full.borders == {"r_outer": "open"}
    wedge = rp.mesh.Spherical2D([0.5, 1.0], [0.5, 1.0, 2.0], device=DEVICE)
    assert wedge.borders == {"r_inner": "reflect", "r_outer": "open",
                             "phi_low": "reflect", "phi_high": "reflect"}

def test_set_border():
    mesh = rp.mesh.Spherical1D([0.5, 1.0, 2.0], device=DEVICE)
    mesh.SetBorder("r_outer", "reflect")
    mesh.SetBorder("r_inner", "absorb")
    assert mesh.borders == {"r_inner": "absorb", "r_outer": "reflect"}
    with pytest.raises(ValueError, match="r_inner"):
        mesh.SetBorder("r_inner", "open")
    with pytest.raises(ValueError, match="condition"):
        mesh.SetBorder("r_outer", "periodic")
    with pytest.raises(KeyError, match="phi_low"):
        mesh.SetBorder("phi_low", "open")

def test_mesh_input_checks():
    with pytest.raises(ValueError, match="increase"):
        rp.mesh.Spherical1D([0.0, 2.0, 1.0], device=DEVICE)
    with pytest.raises(ValueError, match="t > 0"):
        rp.mesh.Spherical1D([0.0, 1.0], flow="homologous", device=DEVICE)
    with pytest.raises(ValueError, match="flow"):
        rp.mesh.Spherical1D([0.0, 1.0], flow="rotation", device=DEVICE)
    with pytest.raises(ValueError, match="pi"):
        rp.mesh.Spherical2D([0.0, 1.0], [0.0, 4.0], device=DEVICE)
    with pytest.raises(ValueError, match="phi_borders must be in the range"):
        rp.mesh.Spherical3D([0.0, 1.0], [0.0, 4.0], [0.0, 1.0], device=DEVICE)
    with pytest.raises(ValueError, match="theta_borders must be in the range"):
        rp.mesh.Spherical3D([0.0, 1.0], [0.0, 1.0], [0.0, 7.0], device=DEVICE)
    with pytest.raises(ValueError, match="theta_borders must be in the range"):
        rp.mesh.Spherical3D([0.0, 1.0], [0.0, 1.0], [-math.pi, math.pi], device=DEVICE)
    with pytest.raises(ValueError, match="theta_borders must increase"):
        rp.mesh.Spherical3D([0.0, 1.0], [0.0, 1.0], [0.0, 2.0, 1.0], device=DEVICE)

def test_static_mesh_advance_changes_only_the_time():
    mesh = rp.mesh.Spherical1D([0.0, 1.0, 2.0], device=DEVICE)
    mesh.Require(fields.DENSITY)
    mesh.gas.density = 3.0
    volume = mesh.geometry.volume.clone()
    assert mesh.t == 0.0
    mesh.Advance(5.0)
    assert mesh.t == 5.0
    assert tch.equal(mesh.geometry.volume, volume)
    assert mesh.gas.density.tolist() == [3.0, 3.0]
    assert float(mesh.geometry.velocity_borders.abs().max()) == 0.0

def test_homologous_motion():
    t_start = 2.0e5
    velocity = np.linspace(0.0, 1.0e9, 6)
    mesh = rp.mesh.Spherical1D(velocity * t_start, flow="homologous", t=t_start,
                               device=DEVICE)
    assert np.allclose(mesh.geometry.velocity_borders.numpy(), velocity, rtol=1e-14)
    volume_start = mesh.geometry.volume.clone()
    mesh.Advance(0.5 * t_start)
    assert mesh.t == 1.5 * t_start
    assert np.allclose(mesh.geometry.r_borders.numpy(), velocity * 1.5 * t_start,
                       rtol=1e-14)
    assert np.allclose(mesh.geometry.velocity_borders.numpy(), velocity, rtol=1e-14)
    assert tch.allclose(mesh.geometry.volume, volume_start * 1.5 ** 3, rtol=1e-13)

# A radial flow moves only the shell borders of the 3D mesh
def test_homologous_motion_of_the_3d_mesh():
    t_start = 2.0e5
    velocity = np.linspace(0.0, 1.0e9, 4)
    phi_borders = np.linspace(0.3, 2.0, 3)
    theta_borders = np.linspace(0.0, 2.0 * math.pi, 5)
    mesh = rp.mesh.Spherical3D(velocity * t_start, phi_borders, theta_borders,
                               flow="homologous", t=t_start, device=DEVICE)
    mesh.Require(fields.DENSITY)
    mesh.gas.density = np.linspace(1.0, 2.0, mesh.n_cells)
    volume_start = mesh.geometry.volume.clone()
    mass = (mesh.gas.density * volume_start).clone()
    mesh.Advance(t_start)
    geometry = mesh.geometry
    assert np.allclose(geometry.r_borders.numpy(), velocity * 2.0 * t_start, rtol=1e-14)
    assert np.allclose(geometry.velocity_borders.numpy(), velocity, rtol=1e-14)
    assert np.array_equal(geometry.phi_borders.numpy(), phi_borders)
    assert np.array_equal(geometry.theta_borders.numpy(), theta_borders)
    assert tch.allclose(geometry.volume, volume_start * 8.0, rtol=1e-13)
    assert tch.allclose(mesh.gas.density * geometry.volume, mass, rtol=1e-13)

def test_homologous_motion_about_r_0():
    t_start, r_0 = 1.0e5, 2.0e13
    r_borders = r_0 + np.linspace(0.0, 1.0e9, 5) * t_start
    mesh = rp.mesh.Spherical1D(r_borders, flow="homologous", t=t_start, r_0=r_0,
                               device=DEVICE)
    mesh.Advance(t_start)
    assert np.allclose(mesh.geometry.r_borders.numpy(),
                       r_0 + np.linspace(0.0, 1.0e9, 5) * 2.0 * t_start, rtol=1e-14)
    assert abs(float(mesh.geometry.r_borders[0]) - r_0) < 1e-3
    position = tch.tensor([[0.0, 0.0, r_0 + 3.0e13]], dtype=tch.float64)
    assert abs(float(mesh.flow.VelocityAt(position, mesh.t)[0, 2]) - 3.0e13 / mesh.t) < 1e-3

# mesh.Advance multiplies each field with per_volume = True by the ratio of
# the old volume to the new volume, and changes no other field
def test_per_volume_rule():
    t_start = 1.0e5
    mesh = rp.mesh.Spherical2D(np.linspace(0.0, 1.0e14, 4), np.linspace(0.0, math.pi, 3),
                               flow="homologous", t=t_start, device=DEVICE)
    mesh.DefineAxis("levels", 3)
    my_density = FieldSpec("gas", "level_density", ("cells", "levels"), per_volume=True)
    mesh.Require([fields.DENSITY, fields.N_E, fields.T_GAS, my_density])
    mesh.gas.density = np.linspace(1.0, 2.0, mesh.n_cells)
    mesh.gas.n_e = 5.0
    mesh.gas.T_gas = 1.0e4
    mesh.gas.level_density = np.ones((mesh.n_cells, 3))
    mass = (mesh.gas.density * mesh.geometry.volume).clone()
    mesh.Advance(t_start)
    assert tch.allclose(mesh.gas.density * mesh.geometry.volume, mass, rtol=1e-13)
    assert tch.allclose(mesh.gas.n_e, tch.full((mesh.n_cells,), 5.0 / 8.0,
                                               dtype=tch.float64), rtol=1e-13)
    assert tch.allclose(mesh.gas.level_density,
                        tch.full((mesh.n_cells, 3), 1.0 / 8.0, dtype=tch.float64),
                        rtol=1e-13)
    assert mesh.gas.T_gas.tolist() == [1.0e4] * mesh.n_cells
