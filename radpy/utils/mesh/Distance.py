import torch as tch

# A cone this near to |cos| = 1 is the polar axis.  A ray crosses the axis
# with a probability of zero
COS_POLAR_AXIS = 1.0 - 1e-12
# A cone with |cos| below this value is the plane z = 0
COS_POLAR_PLANE = 1e-12
# The quadratic coefficient below which the cone equation is linear
CONE_LINEAR_LIMIT = 1e-14

def DistanceToSphere(X, D, radius):
    """
    Distance along a ray to a sphere about the origin.

    The function accepts only an intersection that is farther than a small
    tolerance, so a ray that starts on the sphere does not find the sphere
    again at zero distance.

    Parameters
    ----------
    X : tch.Tensor
        (N, 3) start positions [cm].
    D : tch.Tensor
        (N, 3) unit directions.
    radius : tch.Tensor
        (N,) sphere radii [cm], or a scalar tensor.

    Returns
    -------
    tch.Tensor
        (N,) distance to the nearest intersection in the forward direction
        [cm], or +inf when the ray does not hit the sphere.
    """
    eps = tch.finfo(X.dtype).eps
    infinity = tch.full_like(X[:, 0], float("inf"))
    X_dot_D = (D * X).sum(dim=1)
    X_squared = (X * X).sum(dim=1)
    radius_squared = radius * radius
    discriminant = X_dot_D * X_dot_D - (X_squared - radius_squared)
    tolerance = 64.0 * eps * (X_dot_D * X_dot_D + X_squared + radius_squared)
    is_real = discriminant >= -tolerance
    root = tch.sqrt(discriminant.clamp_min(0.0))
    near = -X_dot_D - root
    far = -X_dot_D + root
    length_scale = tch.maximum(tch.sqrt(X_squared.clamp_min(0.0)), radius.abs())
    min_distance = 256.0 * eps * length_scale.clamp_min(1.0)
    distance = tch.minimum(tch.where(near > min_distance, near, infinity),
                           tch.where(far > min_distance, far, infinity))
    return tch.where(is_real, distance, infinity)

def DistanceToCone(X, D, cos_polar):
    """
    Distance along a ray to the cone of polar cosine `cos_polar` about the
    z axis, with its apex at the origin.

    Only the half of the double cone on the side of `cos_polar` is a valid
    surface.

    Parameters
    ----------
    X : tch.Tensor
        (N, 3) start positions [cm].
    D : tch.Tensor
        (N, 3) unit directions.
    cos_polar : tch.Tensor
        (N,) cosine of the polar angle of the cone.

    Returns
    -------
    tch.Tensor
        (N,) distance to the nearest intersection in the forward direction
        [cm], or +inf when the ray does not hit the cone.
    """
    eps = tch.finfo(X.dtype).eps
    infinity = tch.full_like(cos_polar, float("inf"))
    X_dot_D = (X * D).sum(dim=1)
    X_squared = (X * X).sum(dim=1)
    cos_squared = cos_polar * cos_polar
    # The cone is z^2 = cos^2 |X|^2, a quadratic equation in the distance
    quadratic = D[:, 2] * D[:, 2] - cos_squared
    half_linear = X[:, 2] * D[:, 2] - cos_squared * X_dot_D
    constant = X[:, 2] * X[:, 2] - cos_squared * X_squared
    # This form of the discriminant has less cancellation than
    # half_linear^2 - quadratic * constant
    X_cross_D = tch.linalg.cross(X, D)
    cross_squared = (X_cross_D * X_cross_D).sum(dim=1)
    z_perpendicular = X[:, 2] - D[:, 2] * X_dot_D
    discriminant = z_perpendicular * z_perpendicular + quadratic * cross_squared
    tolerance = 64.0 * eps * (z_perpendicular * z_perpendicular
                              + (quadratic * cross_squared).abs())
    is_real = discriminant >= -tolerance
    root = cos_polar.abs() * tch.sqrt(discriminant.clamp_min(0.0))
    min_distance = 256.0 * eps * tch.sqrt(X_squared.clamp_min(0.0)).clamp_min(1.0)
    sign = tch.where(half_linear >= 0.0, 1.0, -1.0)
    stable_sum = -(half_linear + sign * root)
    is_linear = quadratic.abs() < CONE_LINEAR_LIMIT
    quadratic_safe = tch.where(is_linear, tch.ones_like(quadratic), quadratic)
    stable_sum_safe = tch.where(stable_sum.abs() > 1e-300, stable_sum,
                                tch.full_like(stable_sum, 1e-300))
    first = tch.where(is_linear, infinity, stable_sum / quadratic_safe)
    second = constant / stable_sum_safe
    first_ok = (is_real & (first > min_distance)
                & ((X[:, 2] + first * D[:, 2]) * cos_polar >= 0.0))
    second_ok = (is_real & (second > min_distance)
                 & ((X[:, 2] + second * D[:, 2]) * cos_polar >= 0.0))
    distance = tch.minimum(tch.where(first_ok, first, infinity),
                           tch.where(second_ok, second, infinity))
    D_z_safe = tch.where(D[:, 2].abs() > 1e-300, D[:, 2],
                         tch.full_like(cos_polar, 1e-300))
    plane_distance = -X[:, 2] / D_z_safe
    distance = tch.where(cos_polar.abs() < COS_POLAR_PLANE,
                         tch.where(plane_distance > min_distance,
                                   plane_distance, infinity),
                         distance)
    return tch.where(cos_squared >= COS_POLAR_AXIS * COS_POLAR_AXIS, infinity,
                     distance)

def DistanceToHalfPlane(X, D, azimuth):
    """
    Distance along a ray to the half-plane of the azimuth `azimuth`.  The
    half-plane starts at the z axis.

    The plane of the half-plane has a second half at the azimuth + pi, which
    is not a valid surface.

    Parameters
    ----------
    X : tch.Tensor
        (N, 3) start positions [cm].
    D : tch.Tensor
        (N, 3) unit directions.
    azimuth : tch.Tensor
        (N,) azimuth of the half-plane [rad], from the +x axis in the
        direction of the +y axis.

    Returns
    -------
    tch.Tensor
        (N,) distance to the intersection in the forward direction [cm], or
        +inf when the ray does not hit the half-plane.
    """
    eps = tch.finfo(X.dtype).eps
    infinity = tch.full_like(azimuth, float("inf"))
    cos_azimuth = tch.cos(azimuth)
    sin_azimuth = tch.sin(azimuth)
    # Components along the normal of the plane, (-sin, cos, 0)
    D_normal = D[:, 1] * cos_azimuth - D[:, 0] * sin_azimuth
    X_normal = X[:, 1] * cos_azimuth - X[:, 0] * sin_azimuth
    D_normal_safe = tch.where(D_normal.abs() > 1e-300, D_normal,
                              tch.full_like(D_normal, 1e-300))
    distance = -X_normal / D_normal_safe
    axis_distance = tch.sqrt(X[:, 0] * X[:, 0] + X[:, 1] * X[:, 1])
    min_distance = 256.0 * eps * axis_distance.clamp_min(1.0)
    on_half = ((X[:, 0] + distance * D[:, 0]) * cos_azimuth
               + (X[:, 1] + distance * D[:, 1]) * sin_azimuth) >= 0.0
    is_valid = (D_normal.abs() > 1e-300) & (distance > min_distance) & on_half
    return tch.where(is_valid, distance, infinity)
