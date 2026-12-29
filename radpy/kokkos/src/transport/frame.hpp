#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>

// The frame transforms of the packet kernels: the velocity of the flow, the
// Doppler factor, and the Lorentz transform of a frequency and a direction

namespace radpy {

constexpr double kTwoPi = 6.283185307179586;

template <class Float>
KOKKOS_INLINE_FUNCTION Float dot3(Float ax, Float ay, Float az, Float bx, Float by, Float bz) {
    return ax * bx + ay * by + az * bz;
}

// Lower limit of a 64-bit divisor.  The 32-bit type has no number this small
template <class Float>
KOKKOS_INLINE_FUNCTION constexpr Float tiny_divisor() {
    if constexpr (sizeof(Float) == 8) return Float(1e-300);
    else return Float(0);
}

// Velocity of the flow at the position X.  Without the homologous flag, the
// velocity is zero (a static mesh, or a run with relativity = False).  A
// homologous flow expands about the radius r_0 since the time t_expansion
KOKKOS_INLINE_FUNCTION void flow_velocity(int32_t homologous, int32_t r_0_is_zero,
                                          double t_expansion, double r_0, double Xx, double Xy,
                                          double Xz, double &vx, double &vy, double &vz) {
    if (!homologous) {
        vx = Xx - Xx;
        vy = vx;
        vz = vx;
        return;
    }
    if (r_0_is_zero) {
        vx = Xx / t_expansion;
        vy = Xy / t_expansion;
        vz = Xz / t_expansion;
        return;
    }
    double radius = Kokkos::sqrt(dot3(Xx, Xy, Xz, Xx, Xy, Xz));
    radius = radius > 1e-30 ? radius : 1e-30;
    const double factor = (radius - r_0) / (radius * t_expansion);
    vx = Xx * factor;
    vy = Xy * factor;
    vz = Xz * factor;
}

// Ratio of the comoving frequency to the lab frequency, gamma (1 - v.D / c)
template <class Float>
KOKKOS_INLINE_FUNCTION Float doppler_factor(Float Dx, Float Dy, Float Dz, Float vx, Float vy,
                                            Float vz, Float c_light) {
    const Float v_dot_D = dot3(vx, vy, vz, Dx, Dy, Dz) / c_light;
    const Float beta_squared = dot3(vx, vy, vz, vx, vy, vz) / (c_light * c_light);
    Float one_minus_beta_squared = Float(1) - beta_squared;
    one_minus_beta_squared = one_minus_beta_squared > Float(1e-30) ? one_minus_beta_squared
                                                              : Float(1e-30);
    const Float lorentz = Float(1) / Kokkos::sqrt(one_minus_beta_squared);
    return lorentz * (Float(1) - v_dot_D);
}

// Lorentz transform of a frequency and a direction into the frame that moves
// with the velocity v, with the aberration of the direction
template <class Float>
KOKKOS_INLINE_FUNCTION void boost(Float nu, Float Dx, Float Dy, Float Dz, Float vx, Float vy,
                                  Float vz, Float c_light, Float &nu_out, Float &Dx_out,
                                  Float &Dy_out, Float &Dz_out) {
    const Float beta_x = vx / c_light;
    const Float beta_y = vy / c_light;
    const Float beta_z = vz / c_light;
    Float beta_squared = dot3(beta_x, beta_y, beta_z, beta_x, beta_y, beta_z);
    beta_squared = beta_squared > Float(1e-30) ? beta_squared : Float(1e-30);
    Float one_minus_beta_squared = Float(1) - beta_squared;
    one_minus_beta_squared = one_minus_beta_squared < Float(1) - Float(1e-30)
                                 ? one_minus_beta_squared
                                 : Float(1) - Float(1e-30);
    const Float lorentz = Float(1) / Kokkos::sqrt(one_minus_beta_squared);
    const Float v_dot_D = dot3(Dx, Dy, Dz, vx, vy, vz) / c_light;
    nu_out = nu * lorentz * (Float(1) - v_dot_D);
    const Float beta = Kokkos::sqrt(beta_squared);
    const Float D_dot_beta_unit = v_dot_D / beta;
    const Float factor = (lorentz - Float(1)) * D_dot_beta_unit / beta - lorentz;
    const Float denominator = lorentz * (Float(1) - v_dot_D);
    Dx_out = (Dx + factor * beta_x) / denominator;
    Dy_out = (Dy + factor * beta_y) / denominator;
    Dz_out = (Dz + factor * beta_z) / denominator;
    Float norm = Kokkos::sqrt(dot3(Dx_out, Dy_out, Dz_out, Dx_out, Dy_out, Dz_out));
    norm = norm > tiny_divisor<Float>() ? norm : tiny_divisor<Float>();
    Dx_out = Dx_out / norm;
    Dy_out = Dy_out / norm;
    Dz_out = Dz_out / norm;
}

// Unit vector at the angle with the cosine cos_scatter from the unit vector D,
// and at the azimuth `azimuth` about D.  It is the direction after a
// scattering of the direction D, and the direction at a given angle from a
// face normal D
template <class Float>
KOKKOS_INLINE_FUNCTION void rotate_direction(Float Dx, Float Dy, Float Dz, Float cos_scatter,
                                             Float azimuth, Float &Dx_out, Float &Dy_out,
                                             Float &Dz_out) {
    const Float sin_squared = Float(1) - cos_scatter * cos_scatter;
    const Float sin_scatter = Kokkos::sqrt(sin_squared > Float(0) ? sin_squared : Float(0));
    const Float cos_azimuth = Kokkos::cos(azimuth);
    const Float sin_azimuth = Kokkos::sin(azimuth);
    // The reference axis is the coordinate axis with the smallest component
    // of D, so the cross product is not small
    const Float abs_x = Kokkos::fabs(Dx);
    const Float abs_y = Kokkos::fabs(Dy);
    const Float abs_z = Kokkos::fabs(Dz);
    const bool use_x = (abs_x <= abs_y) && (abs_x <= abs_z);
    const bool use_y = (abs_y < abs_x) && (abs_y <= abs_z);
    const Float axis_x = use_x ? Float(1) : Float(0);
    const Float axis_y = use_y ? Float(1) : Float(0);
    const Float axis_z = (!use_x && !use_y) ? Float(1) : Float(0);
    Float e1_x = Dy * axis_z - Dz * axis_y;
    Float e1_y = Dz * axis_x - Dx * axis_z;
    Float e1_z = Dx * axis_y - Dy * axis_x;
    Float e1_norm = Kokkos::sqrt(dot3(e1_x, e1_y, e1_z, e1_x, e1_y, e1_z));
    e1_norm = e1_norm > Float(1e-30) ? e1_norm : Float(1e-30);
    e1_x = e1_x / e1_norm;
    e1_y = e1_y / e1_norm;
    e1_z = e1_z / e1_norm;
    const Float e2_x = Dy * e1_z - Dz * e1_y;
    const Float e2_y = Dz * e1_x - Dx * e1_z;
    const Float e2_z = Dx * e1_y - Dy * e1_x;
    const Float perpendicular_x = e1_x * cos_azimuth + sin_azimuth * e2_x;
    const Float perpendicular_y = e1_y * cos_azimuth + sin_azimuth * e2_y;
    const Float perpendicular_z = e1_z * cos_azimuth + sin_azimuth * e2_z;
    Dx_out = Dx * cos_scatter + sin_scatter * perpendicular_x;
    Dy_out = Dy * cos_scatter + sin_scatter * perpendicular_y;
    Dz_out = Dz * cos_scatter + sin_scatter * perpendicular_z;
}

} // namespace radpy
