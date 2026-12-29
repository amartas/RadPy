#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>
#include "frame.hpp"
#include "radpy_ddmc.h"

// Functions of the mesh classes for the transforms of the DDMC kernel:
// - a random position in a cell
// - a random position on a face of a cell, with the normal of the face
//
// A packet in the diffusion region has no position.  It gets one when it
// leaves the region and at the census.  A new mesh class adds its code to
// each function of this file

namespace radpy {

// A random position in a cell is not nearer to a border of the cell than
// this fraction of the cell volume, so that rounding cannot put the position
// into a neighbor cell
constexpr double kCellPositionMargin = 1e-7;
// Distance of a position on a face from the face, into the cell, as a
// fraction of the radius
constexpr double kFacePositionStep = 1e-9;

// Unit vector with an isotropic distribution from two uniform random numbers
KOKKOS_INLINE_FUNCTION void isotropic_unit_vector(double u_cos, double u_azimuth, double &x,
                                                  double &y, double &z) {
    const double cos_polar = 2.0 * u_cos - 1.0;
    const double sin_squared = 1.0 - cos_polar * cos_polar;
    const double sin_polar = Kokkos::sqrt(sin_squared > 0.0 ? sin_squared : 0.0);
    const double azimuth = kTwoPi * u_azimuth;
    x = sin_polar * Kokkos::cos(azimuth);
    y = sin_polar * Kokkos::sin(azimuth);
    z = cos_polar;
}

// Random position in the cell `cell`, uniform in volume, from three uniform
// random numbers
KOKKOS_INLINE_FUNCTION void ddmc_cell_position(const DdmcTables &tables, int64_t cell,
                                               double u_0, double u_1, double u_2, double &Xx,
                                               double &Xy, double &Xz) {
    // DDMC_GEOMETRY_SPHERICAL_1D: the volume between two spheres is in
    // proportion to the difference of the cubes of their radii
    const double r_inner = tables.geometry_values_0[cell];
    const double r_outer = tables.geometry_values_1[cell];
    const double r_inner_cubed = r_inner * r_inner * r_inner;
    const double r_outer_cubed = r_outer * r_outer * r_outer;
    const double volume_fraction = kCellPositionMargin + u_0 * (1.0 - 2.0 * kCellPositionMargin);
    const double radius = Kokkos::cbrt(r_inner_cubed
                                       + volume_fraction * (r_outer_cubed - r_inner_cubed));
    double radial_x, radial_y, radial_z;
    isotropic_unit_vector(u_1, u_2, radial_x, radial_y, radial_z);
    Xx = radius * radial_x;
    Xy = radius * radial_y;
    Xz = radius * radial_z;
}

// Random position on the face `face` of the cell `cell`, uniform in area,
// from three uniform random numbers, and the unit normal of the face that
// points out of the cell.  With into_cell, the position is a small step from
// the face in the cell
KOKKOS_INLINE_FUNCTION void ddmc_face_position(const DdmcTables &tables, int64_t cell,
                                               int32_t face, bool into_cell, double u_0,
                                               double u_1, double u_2, double &Xx, double &Xy,
                                               double &Xz, double &normal_x, double &normal_y,
                                               double &normal_z) {
    // DDMC_GEOMETRY_SPHERICAL_1D: face 0 is the inner sphere, whose normal
    // out of the cell points to the center.  The radius of the position needs
    // no random number, so u_0 has no function
    const double r_face = face == 0 ? tables.geometry_values_0[cell]
                                    : tables.geometry_values_1[cell];
    const double outward_sign = face == 0 ? -1.0 : 1.0;
    const double step = into_cell ? kFacePositionStep * (r_face > 1.0 ? r_face : 1.0) : 0.0;
    const double radius = r_face - outward_sign * step;
    double radial_x, radial_y, radial_z;
    isotropic_unit_vector(u_1, u_2, radial_x, radial_y, radial_z);
    Xx = radius * radial_x;
    Xy = radius * radial_y;
    Xz = radius * radial_z;
    normal_x = outward_sign * radial_x;
    normal_y = outward_sign * radial_y;
    normal_z = outward_sign * radial_z;
}

} // namespace radpy
