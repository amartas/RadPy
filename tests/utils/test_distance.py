import math
import torch as tch
from radpy.utils import Sampling as smp
from radpy.utils.mesh import DistanceToSphere, DistanceToCone, DistanceToHalfPlane

N_RAYS = 20000
RADIUS = 3.0
F64 = tch.float64

def _Inside(n_rays, radius):
    return (smp.IsotropicDirections(n_rays, device="cpu")
            * radius * tch.rand(n_rays, 1, dtype=F64) ** (1.0 / 3.0))

def test_sphere_radial_rays():
    X = tch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 5.0], [0.0, 0.0, 5.0]], dtype=F64)
    D = tch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=F64)
    distance = DistanceToSphere(X, D, tch.tensor(RADIUS, dtype=F64))
    assert abs(float(distance[0]) - 2.0) < 1e-13
    assert abs(float(distance[1]) - 2.0) < 1e-13
    assert math.isinf(float(distance[2]))

# A ray from a point in the sphere always hits the sphere, and the end point
# is on the sphere
def test_sphere_rays_from_inside_end_on_the_sphere():
    X = _Inside(N_RAYS, RADIUS)
    D = smp.IsotropicDirections(N_RAYS, device="cpu")
    distance = DistanceToSphere(X, D, tch.full((N_RAYS,), RADIUS, dtype=F64))
    assert bool(tch.isfinite(distance).all()) and bool((distance > 0).all())
    end_radius = tch.linalg.vector_norm(X + distance[:, None] * D, dim=1)
    assert float((end_radius - RADIUS).abs().max()) < 1e-12

# A ray that starts on the sphere does not find the sphere at zero distance
def test_sphere_start_on_the_surface():
    D_radial = smp.IsotropicDirections(N_RAYS, device="cpu")
    X = RADIUS * D_radial
    D = smp.IsotropicDirections(N_RAYS, device="cpu")
    distance = DistanceToSphere(X, D, tch.full((N_RAYS,), RADIUS, dtype=F64))
    outward = (D * D_radial).sum(dim=1) > 0.1
    inward = (D * D_radial).sum(dim=1) < -0.1
    assert bool(tch.isinf(distance[outward]).all())
    chord = -2.0 * RADIUS * (D * D_radial).sum(dim=1)
    assert tch.allclose(distance[inward], chord[inward], rtol=1e-9)

def test_sphere_miss():
    X = tch.tensor([[10.0, 0.0, 0.0]], dtype=F64)
    D = tch.tensor([[0.0, 1.0, 0.0]], dtype=F64)
    assert math.isinf(float(DistanceToSphere(X, D, tch.tensor(RADIUS, dtype=F64))))

# The end point of a ray that hits the cone has the polar cosine of the cone
def test_cone_end_points_are_on_the_cone():
    for cos_polar_value in (0.8, 0.3, -0.5, -0.95):
        X = _Inside(N_RAYS, RADIUS)
        D = smp.IsotropicDirections(N_RAYS, device="cpu")
        cos_polar = tch.full((N_RAYS,), cos_polar_value, dtype=F64)
        distance = DistanceToCone(X, D, cos_polar)
        hit = tch.isfinite(distance)
        assert float(hit.double().mean()) > 0.05
        end = X[hit] + distance[hit, None] * D[hit]
        end_cos = end[:, 2] / tch.linalg.vector_norm(end, dim=1)
        near_apex = tch.linalg.vector_norm(end, dim=1) < 1e-6
        assert float((end_cos - cos_polar_value).abs()[~near_apex].max()) < 1e-7

# A ray changes the side of the cone only at the distance that the function
# gives
def test_cone_distance_is_the_first_crossing():
    cos_polar_value = 0.4
    X = _Inside(N_RAYS, RADIUS)
    D = smp.IsotropicDirections(N_RAYS, device="cpu")
    cos_polar = tch.full((N_RAYS,), cos_polar_value, dtype=F64)
    distance = DistanceToCone(X, D, cos_polar)

    def Side(position):
        return position[:, 2] / tch.linalg.vector_norm(position, dim=1) > cos_polar_value

    start_side = Side(X)
    hit = tch.isfinite(distance)
    finite_distance = tch.where(hit, distance, tch.zeros_like(distance))
    before = X + 0.999 * finite_distance[:, None] * D
    after = X + 1.001 * finite_distance[:, None] * D
    assert bool((Side(before)[hit] == start_side[hit]).all())
    assert bool((Side(after)[hit] != start_side[hit]).all())
    far = X + 1.0e6 * D
    assert bool((Side(far)[~hit] == start_side[~hit]).all())

def test_cone_plane_and_axis_limits():
    X = tch.tensor([[0.3, 0.2, 1.0], [0.3, 0.2, 1.0]], dtype=F64)
    D = tch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=F64)
    plane = DistanceToCone(X, D, tch.zeros(2, dtype=F64))
    assert abs(float(plane[0]) - 1.0) < 1e-13 and math.isinf(float(plane[1]))
    axis = DistanceToCone(X, D, tch.ones(2, dtype=F64))
    assert bool(tch.isinf(axis).all())

def test_half_plane_simple_rays():
    X = tch.tensor([[1.0, -1.0, 0.3], [-1.0, -1.0, 0.3], [1.0, -1.0, 0.3]], dtype=F64)
    D = tch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=F64)
    # The half-plane at the azimuth zero is y = 0 with x > 0
    distance = DistanceToHalfPlane(X, D, tch.zeros(3, dtype=F64))
    assert abs(float(distance[0]) - 1.0) < 1e-13
    assert math.isinf(float(distance[1])) and math.isinf(float(distance[2]))
    # The half-plane at the azimuth pi is the other half of the same plane
    distance = DistanceToHalfPlane(X, D, tch.full((3,), math.pi, dtype=F64))
    assert abs(float(distance[1]) - 1.0) < 1e-13
    assert math.isinf(float(distance[0])) and math.isinf(float(distance[2]))

# The end point of a ray that hits the half-plane has the azimuth of the
# half-plane
def test_half_plane_end_points_are_on_the_half_plane():
    for azimuth_value in (0.0, 0.7, 2.0, 3.5, 6.0):
        X = _Inside(N_RAYS, RADIUS)
        D = smp.IsotropicDirections(N_RAYS, device="cpu")
        distance = DistanceToHalfPlane(X, D, tch.full((N_RAYS,), azimuth_value, dtype=F64))
        hit = tch.isfinite(distance)
        assert 0.2 < float(hit.double().mean()) < 0.8
        end = X[hit] + distance[hit, None] * D[hit]
        horizontal = tch.tensor([math.cos(azimuth_value), math.sin(azimuth_value)], dtype=F64)
        normal = tch.tensor([-math.sin(azimuth_value), math.cos(azimuth_value)], dtype=F64)
        # The rounding error of the end point increases with the distance
        assert float(((end[:, :2] @ normal).abs() / (RADIUS + distance[hit])).max()) < 1e-13
        assert float((end[:, :2] @ horizontal).min()) >= 0.0

# A ray that starts between two half-planes stays between them until the
# smaller of the two distances, and then it is not between them
def test_half_plane_distance_is_the_first_crossing():
    azimuth_low, azimuth_high = 0.5, 2.0
    n_rays = N_RAYS
    radius = RADIUS * tch.rand(n_rays, dtype=F64) ** (1.0 / 3.0)
    cos_polar = 2.0 * tch.rand(n_rays, dtype=F64) - 1.0
    sin_polar = tch.sqrt(1.0 - cos_polar * cos_polar)
    azimuth = azimuth_low + (azimuth_high - azimuth_low) * tch.rand(n_rays, dtype=F64)
    X = tch.stack((radius * sin_polar * tch.cos(azimuth), radius * sin_polar * tch.sin(azimuth),
                   radius * cos_polar), dim=1)
    D = smp.IsotropicDirections(n_rays, device="cpu")
    distance = tch.minimum(
        DistanceToHalfPlane(X, D, tch.full((n_rays,), azimuth_low, dtype=F64)),
        DistanceToHalfPlane(X, D, tch.full((n_rays,), azimuth_high, dtype=F64)))

    def Between(position):
        position_azimuth = tch.remainder(tch.atan2(position[:, 1], position[:, 0]),
                                         2.0 * math.pi)
        return (position_azimuth > azimuth_low) & (position_azimuth < azimuth_high)

    hit = tch.isfinite(distance)
    assert 0.5 < float(hit.double().mean()) < 1.0
    finite_distance = tch.where(hit, distance, tch.zeros_like(distance))
    assert bool(Between(X + 0.999 * finite_distance[:, None] * D)[hit].all())
    assert not bool(Between(X + 1.001 * finite_distance[:, None] * D)[hit].any())
    assert bool(Between(X + 1.0e6 * D)[~hit].all())

# A ray that starts on the half-plane does not find it at zero distance
def test_half_plane_start_on_the_surface():
    azimuth_value = 1.1
    distance_from_axis = 0.1 + RADIUS * tch.rand(N_RAYS, dtype=F64)
    X = tch.stack((distance_from_axis * math.cos(azimuth_value),
                   distance_from_axis * math.sin(azimuth_value),
                   tch.rand(N_RAYS, dtype=F64)), dim=1)
    D = smp.IsotropicDirections(N_RAYS, device="cpu")
    distance = DistanceToHalfPlane(X, D, tch.full((N_RAYS,), azimuth_value, dtype=F64))
    # The rounding error of the start position is a distance along the ray
    # that increases as the ray comes near to the direction of the plane
    D_normal = D[:, 1] * math.cos(azimuth_value) - D[:, 0] * math.sin(azimuth_value)
    assert bool(tch.isinf(distance[D_normal.abs() > 0.1]).all())
    assert bool((tch.isinf(distance) | (distance < 1e-9)).all())
