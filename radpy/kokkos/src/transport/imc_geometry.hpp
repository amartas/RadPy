#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>
#include "search.hpp"
#include "frame.hpp"
#include "radpy_imc.h"

// Functions of the mesh classes for the IMC kernel:
// - the distance to the nearest face
// - the neighbor of a cell
// - the normal of a face
//
// The face numbers of the spherical meshes are:
// - 0: inner sphere
// - 1: outer sphere
// - 2: cone at the smaller polar angle
// - 3: cone at the larger polar angle
// - 4: half-plane at the smaller azimuth
// - 5: half-plane at the larger azimuth
//
// A cell of a Voronoi mesh can have any number of faces.  Only the walls of
// the box have face numbers:
// - 0 and 1: walls at the smaller and the larger x
// - 2 and 3: walls at the smaller and the larger y
// - 4 and 5: walls at the smaller and the larger z

namespace radpy {

constexpr double kEpsilon64 = 2.220446049250313e-16;
constexpr double kInfinity = Kokkos::Experimental::infinity_v<double>;
// A cone this near to |cos| = 1 is the axis.  A packet crosses the axis with
// the probability zero
constexpr double kConeAxisCos = 1.0 - 1e-12;
// A cone with |cos| below this value is the plane z = 0
constexpr double kConePlaneCos = 1e-12;
// The quadratic for the cone has only its linear root when
// |Dz^2 - cos^2| is below this value (a ray along the cone)
constexpr double kConeLinearLimit = 1e-14;

// Distance along the ray (X, D) to the sphere of the given radius about the
// origin, or infinity when the ray does not hit the sphere
KOKKOS_INLINE_FUNCTION double distance_to_sphere(double Xx, double Xy, double Xz, double Dx,
                                                 double Dy, double Dz, double radius) {
    const double X_dot_D = dot3(Dx, Dy, Dz, Xx, Xy, Xz);
    const double X_squared = dot3(Xx, Xy, Xz, Xx, Xy, Xz);
    const double radius_squared = radius * radius;
    const double discriminant = X_dot_D * X_dot_D - (X_squared - radius_squared);
    const double tolerance = 64.0 * kEpsilon64
                             * (X_dot_D * X_dot_D + X_squared + radius_squared);
    const bool is_real = discriminant >= -tolerance;
    const double root = Kokkos::sqrt(discriminant > 0.0 ? discriminant : 0.0);
    const double distance_near = -X_dot_D - root;
    const double distance_far = -X_dot_D + root;
    const double X_radius = Kokkos::sqrt(X_squared > 0.0 ? X_squared : 0.0);
    const double length_scale = Kokkos::fmax(X_radius, Kokkos::fabs(radius));
    // A distance below this value is the surface that the packet is on
    const double distance_min = 256.0 * kEpsilon64 * Kokkos::fmax(length_scale, 1.0);
    const double near_positive = distance_near > distance_min ? distance_near : kInfinity;
    const double far_positive = distance_far > distance_min ? distance_far : kInfinity;
    const double distance = Kokkos::fmin(near_positive, far_positive);
    const bool is_valid = is_real && (distance < kInfinity);
    return is_valid ? distance : kInfinity;
}

// Distance along the ray (X, D) to the half cone z = cos_polar * r, or
// infinity when the ray does not hit it
KOKKOS_INLINE_FUNCTION double distance_to_cone(double Xx, double Xy, double Xz, double Dx,
                                               double Dy, double Dz, double cos_polar) {
    const double X_dot_D = dot3(Xx, Xy, Xz, Dx, Dy, Dz);
    const double X_squared = dot3(Xx, Xy, Xz, Xx, Xy, Xz);
    const double cos_squared = cos_polar * cos_polar;
    // Coefficients of a s^2 + 2 b s + c = 0 for the distance s
    const double coefficient_a = Dz * Dz - cos_squared;
    const double coefficient_b = Xz * Dz - cos_squared * X_dot_D;
    const double coefficient_c = Xz * Xz - cos_squared * X_squared;
    const double cross_x = Xy * Dz - Xz * Dy;
    const double cross_y = Xz * Dx - Xx * Dz;
    const double cross_z = Xx * Dy - Xy * Dx;
    const double cross_squared = cross_x * cross_x + cross_y * cross_y + cross_z * cross_z;
    // The discriminant b^2 - a c divided by cos^2, in a form without the
    // cancellation of the direct expression
    const double z_perpendicular = Xz - Dz * X_dot_D;
    const double discriminant = z_perpendicular * z_perpendicular + coefficient_a * cross_squared;
    const double tolerance = 64.0 * kEpsilon64
                             * (z_perpendicular * z_perpendicular
                                + Kokkos::fabs(coefficient_a * cross_squared));
    const bool is_real = discriminant >= -tolerance;
    const double root = Kokkos::fabs(cos_polar)
                        * Kokkos::sqrt(discriminant > 0.0 ? discriminant : 0.0);
    const double X_radius = Kokkos::sqrt(X_squared > 0.0 ? X_squared : 0.0);
    const double distance_min = 256.0 * kEpsilon64 * Kokkos::fmax(X_radius, 1.0);
    const double sign_coefficient_b = coefficient_b >= 0.0 ? 1.0 : -1.0;
    const double root_term = -(coefficient_b + sign_coefficient_b * root);
    const bool is_linear = Kokkos::fabs(coefficient_a) < kConeLinearLimit;
    const double coefficient_a_safe = is_linear ? 1.0 : coefficient_a;
    const double root_term_safe = Kokkos::fabs(root_term) > 1e-300 ? root_term : 1e-300;
    const double distance_1 = is_linear ? kInfinity : root_term / coefficient_a_safe;
    const double distance_2 = coefficient_c / root_term_safe;
    // A root is on this half of the double cone when z has the sign of cos_polar
    const bool ok_1 = is_real && (distance_1 > distance_min)
                      && ((Xz + distance_1 * Dz) * cos_polar >= 0.0);
    const bool ok_2 = is_real && (distance_2 > distance_min)
                      && ((Xz + distance_2 * Dz) * cos_polar >= 0.0);
    double distance = Kokkos::fmin(ok_1 ? distance_1 : kInfinity, ok_2 ? distance_2 : kInfinity);
    const double Dz_safe = Kokkos::fabs(Dz) > 1e-300 ? Dz : 1e-300;
    const double distance_plane = -Xz / Dz_safe;
    const double plane_positive = distance_plane > distance_min ? distance_plane : kInfinity;
    distance = Kokkos::fabs(cos_polar) < kConePlaneCos ? plane_positive : distance;
    return cos_squared >= kConeAxisCos * kConeAxisCos ? kInfinity : distance;
}

// Distance along the ray (X, D) to the half-plane of one azimuth, or infinity
// when the ray does not hit it.  The half-plane starts at the z axis and
// holds the horizontal unit vector (cos_azimuth, sin_azimuth)
KOKKOS_INLINE_FUNCTION double distance_to_half_plane(double Xx, double Xy, double Dx, double Dy,
                                                     double cos_azimuth, double sin_azimuth) {
    // Components of D and X along the normal of the plane, (-sin, cos, 0)
    const double D_normal = Dy * cos_azimuth - Dx * sin_azimuth;
    const double X_normal = Xy * cos_azimuth - Xx * sin_azimuth;
    const double D_normal_safe = Kokkos::fabs(D_normal) > 1e-300 ? D_normal : 1e-300;
    const double distance = -X_normal / D_normal_safe;
    const double axis_distance = Kokkos::sqrt(Xx * Xx + Xy * Xy);
    // A distance below this value is the surface that the packet is on
    const double distance_min = 256.0 * kEpsilon64 * Kokkos::fmax(axis_distance, 1.0);
    // The plane has a second half at the azimuth + pi, which is not this face
    const bool on_half = ((Xx + distance * Dx) * cos_azimuth
                          + (Xy + distance * Dy) * sin_azimuth) >= 0.0;
    const bool is_valid = (Kokkos::fabs(D_normal) > 1e-300) && (distance > distance_min)
                          && on_half;
    return is_valid ? distance : kInfinity;
}

KOKKOS_INLINE_FUNCTION void take_nearer(double candidate, int32_t candidate_face,
                                        double &distance, int32_t &face) {
    if (candidate < distance) {
        distance = candidate;
        face = candidate_face;
    }
}

// Spherical 1D mesh

KOKKOS_INLINE_FUNCTION void spherical_1d_distance(const ImcTables &tables, double Xx, double Xy,
                                                  double Xz, double Dx, double Dy, double Dz,
                                                  int64_t cell, double &distance,
                                                  int32_t &face) {
    const double distance_outer = distance_to_sphere(Xx, Xy, Xz, Dx, Dy, Dz,
                                                     tables.geometry_values_1[cell]);
    const double distance_inner = distance_to_sphere(Xx, Xy, Xz, Dx, Dy, Dz,
                                                     tables.geometry_values_0[cell]);
    const bool hits_outer = distance_outer <= distance_inner;
    distance = hits_outer ? distance_outer : distance_inner;
    face = hits_outer ? 1 : 0;
}

// The cell on the other side of the face, or -1 when the face is a border
KOKKOS_INLINE_FUNCTION int32_t spherical_1d_neighbor(const ImcTables &tables, int32_t cell,
                                                     int32_t face) {
    const int32_t neighbor = (face == 1) ? cell + 1 : cell - 1;
    return neighbor >= tables.geometry_size_0 ? -1 : neighbor;
}

// Length of a cell along the normal of its two faces: the radial width of
// the shell
KOKKOS_INLINE_FUNCTION double spherical_1d_width(const ImcTables &tables, int64_t cell) {
    return tables.geometry_values_1[cell] - tables.geometry_values_0[cell];
}

// Spherical 2D mesh.  The flat cell index is i_r * n_phi + i_phi

KOKKOS_INLINE_FUNCTION void spherical_2d_distance(const ImcTables &tables, double Xx, double Xy,
                                                  double Xz, double Dx, double Dy, double Dz,
                                                  int64_t cell, double &distance,
                                                  int32_t &face) {
    const int64_t n_phi = tables.geometry_size_1;
    const int64_t i_r = cell / n_phi;
    const int64_t i_phi = cell - i_r * n_phi;
    const double cos_low = -tables.geometry_values_1[i_phi];
    const double cos_high = -tables.geometry_values_1[i_phi + 1];
    const double distance_inner = distance_to_sphere(Xx, Xy, Xz, Dx, Dy, Dz,
                                                     tables.geometry_values_0[i_r]);
    const double distance_outer = distance_to_sphere(Xx, Xy, Xz, Dx, Dy, Dz,
                                                     tables.geometry_values_0[i_r + 1]);
    const double distance_low = distance_to_cone(Xx, Xy, Xz, Dx, Dy, Dz, cos_low);
    const double distance_high = distance_to_cone(Xx, Xy, Xz, Dx, Dy, Dz, cos_high);
    distance = distance_inner;
    face = 0;
    take_nearer(distance_outer, 1, distance, face);
    take_nearer(distance_low, 2, distance, face);
    take_nearer(distance_high, 3, distance, face);
}

KOKKOS_INLINE_FUNCTION int32_t spherical_2d_neighbor(const ImcTables &tables, int32_t cell,
                                                     int32_t face) {
    const int64_t n_r = tables.geometry_size_0;
    const int64_t n_phi = tables.geometry_size_1;
    const int64_t i_r = cell / n_phi;
    const int64_t i_phi = cell - i_r * n_phi;
    const bool is_radial = face < 2;
    const int64_t step_r = face == 1 ? 1 : -1;
    const int64_t step_phi = face == 3 ? 1 : -1;
    int64_t neighbor = is_radial ? cell + step_r * n_phi : cell + step_phi;
    const int64_t i_r_next = i_r + (is_radial ? step_r : 0);
    const int64_t i_phi_next = i_phi + (is_radial ? 0 : step_phi);
    if (i_r_next < 0 || i_r_next >= n_r || i_phi_next < 0 || i_phi_next >= n_phi) neighbor = -1;
    return (int32_t)neighbor;
}

// Spherical 3D mesh.  The flat cell index is
// (i_r * n_phi + i_phi) * n_theta + i_theta

KOKKOS_INLINE_FUNCTION void spherical_3d_axis_indices(const ImcTables &tables, int64_t cell,
                                                      int64_t &i_r, int64_t &i_phi,
                                                      int64_t &i_theta) {
    const int64_t n_phi = tables.geometry_size_1;
    const int64_t n_theta = tables.geometry_size_2;
    i_r = cell / (n_phi * n_theta);
    const int64_t cell_in_shell = cell - i_r * (n_phi * n_theta);
    i_phi = cell_in_shell / n_theta;
    i_theta = cell_in_shell - i_phi * n_theta;
}

// True when the azimuth cells are a full circle.  The azimuth faces of a
// wedge at the two ends of its azimuth range are borders of the mesh
KOKKOS_INLINE_FUNCTION bool azimuth_is_full_circle(const ImcTables &tables) {
    return tables.border_condition[4] == TRANSPORT_BORDER_NONE;
}

KOKKOS_INLINE_FUNCTION void spherical_3d_distance(const ImcTables &tables, double Xx, double Xy,
                                                  double Xz, double Dx, double Dy, double Dz,
                                                  int64_t cell, double &distance,
                                                  int32_t &face) {
    int64_t i_r, i_phi, i_theta;
    spherical_3d_axis_indices(tables, cell, i_r, i_phi, i_theta);
    const double cos_low = -tables.geometry_values_1[i_phi];
    const double cos_high = -tables.geometry_values_1[i_phi + 1];
    const double *half_plane_low = tables.geometry_values_2 + 2 * i_theta;
    const double *half_plane_high = half_plane_low + 2;
    const double distance_inner = distance_to_sphere(Xx, Xy, Xz, Dx, Dy, Dz,
                                                     tables.geometry_values_0[i_r]);
    const double distance_outer = distance_to_sphere(Xx, Xy, Xz, Dx, Dy, Dz,
                                                     tables.geometry_values_0[i_r + 1]);
    const double distance_cone_low = distance_to_cone(Xx, Xy, Xz, Dx, Dy, Dz, cos_low);
    const double distance_cone_high = distance_to_cone(Xx, Xy, Xz, Dx, Dy, Dz, cos_high);
    double distance_half_plane_low = distance_to_half_plane(Xx, Xy, Dx, Dy, half_plane_low[0],
                                                            half_plane_low[1]);
    double distance_half_plane_high = distance_to_half_plane(Xx, Xy, Dx, Dy, half_plane_high[0],
                                                             half_plane_high[1]);
    // The two azimuth faces of one cell that is the full circle are the same
    // half-plane, and a packet that crosses it stays in the cell
    const bool is_one_cell_circle = (tables.geometry_size_2 == 1)
                                    && azimuth_is_full_circle(tables);
    distance_half_plane_low = is_one_cell_circle ? kInfinity : distance_half_plane_low;
    distance_half_plane_high = is_one_cell_circle ? kInfinity : distance_half_plane_high;
    distance = distance_inner;
    face = 0;
    take_nearer(distance_outer, 1, distance, face);
    take_nearer(distance_cone_low, 2, distance, face);
    take_nearer(distance_cone_high, 3, distance, face);
    take_nearer(distance_half_plane_low, 4, distance, face);
    take_nearer(distance_half_plane_high, 5, distance, face);
}

KOKKOS_INLINE_FUNCTION int32_t spherical_3d_neighbor(const ImcTables &tables, int32_t cell,
                                                     int32_t face) {
    const int64_t n_r = tables.geometry_size_0;
    const int64_t n_phi = tables.geometry_size_1;
    const int64_t n_theta = tables.geometry_size_2;
    int64_t i_r, i_phi, i_theta;
    spherical_3d_axis_indices(tables, cell, i_r, i_phi, i_theta);
    // The odd face number of each axis is the face at the larger coordinate
    const int64_t step = (face % 2 == 1) ? 1 : -1;
    const bool is_radial = face < 2;
    const bool is_polar = (face >= 2) && (face < 4);
    const int64_t i_r_next = i_r + (is_radial ? step : 0);
    const int64_t i_phi_next = i_phi + (is_polar ? step : 0);
    int64_t i_theta_next = i_theta + ((is_radial || is_polar) ? 0 : step);
    if (azimuth_is_full_circle(tables))
        i_theta_next = i_theta_next < 0 ? n_theta - 1
                                        : (i_theta_next >= n_theta ? 0 : i_theta_next);
    const bool is_in_mesh = (i_r_next >= 0) && (i_r_next < n_r) && (i_phi_next >= 0)
                            && (i_phi_next < n_phi) && (i_theta_next >= 0)
                            && (i_theta_next < n_theta);
    const int64_t neighbor = (i_r_next * n_phi + i_phi_next) * n_theta + i_theta_next;
    return is_in_mesh ? (int32_t)neighbor : -1;
}

// Unit normal of a face at the position X.  The normal of a sphere face is
// the radial unit vector.  The normal of a cone face points out of the cell
// (to the smaller polar angle for the face 2 and to the larger for the face
// 3).  The normal of a half-plane face also points out of the cell (to the
// smaller azimuth for the face 4 and to the larger for the face 5)
KOKKOS_INLINE_FUNCTION void spherical_normal(double Xx, double Xy, double Xz, int32_t face,
                                             double &nx, double &ny, double &nz) {
    double radius = Kokkos::sqrt(dot3(Xx, Xy, Xz, Xx, Xy, Xz));
    radius = radius > 1e-30 ? radius : 1e-30;
    const double cos_polar = Xz / radius;
    const double sin_squared = 1.0 - cos_polar * cos_polar;
    const double sin_polar = Kokkos::sqrt(sin_squared > 1e-30 ? sin_squared : 1e-30);
    // Unit vector of the polar angle: (cos * X / r - z) / sin
    const double sign_over_sin = (face == 3 ? 1.0 : -1.0) / sin_polar;
    const double polar_x = sign_over_sin * cos_polar * Xx / radius;
    const double polar_y = sign_over_sin * cos_polar * Xy / radius;
    const double polar_z = sign_over_sin * (cos_polar * Xz / radius - 1.0);
    // Unit vector of the azimuth: (-y, x, 0) / (distance from the z axis)
    double axis_distance = Kokkos::sqrt(Xx * Xx + Xy * Xy);
    axis_distance = axis_distance > 1e-30 ? axis_distance : 1e-30;
    const double sign_over_axis_distance = (face == 5 ? 1.0 : -1.0) / axis_distance;
    const double azimuth_x = -sign_over_axis_distance * Xy;
    const double azimuth_y = sign_over_axis_distance * Xx;
    const bool is_radial = face < 2;
    const bool is_polar = (face >= 2) && (face < 4);
    nx = is_radial ? Xx / radius : (is_polar ? polar_x : azimuth_x);
    ny = is_radial ? Xy / radius : (is_polar ? polar_y : azimuth_y);
    nz = is_radial ? Xz / radius : (is_polar ? polar_z : 0.0);
}

// Voronoi 3D mesh

// The face through which the ray (X, D) leaves the cell, and the cell behind
// that face.  For a wall of the box, neighbor is -1 and face is the number
// of the wall.  For each other face, face has no meaning and is zero.
//
// A Voronoi cell is convex.  The ray thus leaves it through the nearest plane
// that the ray goes to from the inner side.  Rounding can put a packet a
// small distance behind a face of its cell.  The distance to that face is
// then zero, and the packet goes to the neighbor cell.  This cannot repeat
// without end: the normal of a face is the vector between the centers of the
// two cells, so each crossing goes to a cell center that is farther along D
KOKKOS_INLINE_FUNCTION void voronoi_3d_exit(const ImcTables &tables, double Xx, double Xy,
                                            double Xz, double Dx, double Dy, double Dz,
                                            int64_t cell, double &distance, int32_t &face,
                                            int32_t &neighbor) {
    const int64_t face_start = (int64_t)tables.geometry_values_1[cell];
    const int64_t face_stop = (int64_t)tables.geometry_values_1[cell + 1];
    int64_t exit_face = face_start;
    distance = kInfinity;
    for (int64_t cell_face = face_start; cell_face < face_stop; ++cell_face) {
        const double *plane = tables.geometry_values_0 + 4 * cell_face;
        const double D_dot_normal = dot3(Dx, Dy, Dz, plane[0], plane[1], plane[2]);
        if (D_dot_normal > 0.0) {
            const double gap = plane[3] - dot3(Xx, Xy, Xz, plane[0], plane[1], plane[2]);
            const double distance_plane = gap > 0.0 ? gap / D_dot_normal : 0.0;
            if (distance_plane < distance) {
                distance = distance_plane;
                exit_face = cell_face;
            }
        }
    }
    const int64_t behind = (int64_t)tables.geometry_values_2[exit_face];
    neighbor = behind >= 0 ? (int32_t)behind : -1;
    face = behind >= 0 ? 0 : (int32_t)(-1 - behind);
}

// Unit normal of a border face at the position X, out of the mesh
template <int32_t GEOMETRY>
KOKKOS_INLINE_FUNCTION void border_normal(double Xx, double Xy, double Xz, int32_t face,
                                          double &nx, double &ny, double &nz) {
    if constexpr (GEOMETRY == IMC_GEOMETRY_VORONOI_3D) {
        const int32_t axis = face / 2;
        const double sign = (face % 2 == 1) ? 1.0 : -1.0;
        nx = axis == 0 ? sign : 0.0;
        ny = axis == 1 ? sign : 0.0;
        nz = axis == 2 ? sign : 0.0;
    } else {
        spherical_normal(Xx, Xy, Xz, face, nx, ny, nz);
        // The radial unit vector at the inner sphere points into the mesh
        const double sign = face == 0 ? -1.0 : 1.0;
        nx = sign * nx;
        ny = sign * ny;
        nz = sign * nz;
    }
}

} // namespace radpy
