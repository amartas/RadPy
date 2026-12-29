#pragma once
#include <Kokkos_Core.hpp>

// The boundary condition between a cell that a diffusion method moves and a
// cell that a transport method moves

namespace radpy {

// Coefficient of the diffusion boundary condition for one (cell, bin) pair of
// the diffusion region (Densmore et al. 2007).  A packet that arrives at the
// region with the direction cosine mu about the face normal enters with the
// probability coefficient * (1 + 1.5 mu), and a packet in the pair leaks
// across the face with the opacity (1 / 2) (face area / volume) * coefficient.
//
// width is the length of the cell along the face normal.  The albedo is the
// fraction of an interaction that heats the gas, fleck_factor * alpha_abs /
// (alpha_abs + alpha_scat).  For an albedo of zero, the coefficient is
// 2 / (1.5 tau + 3 lambda) with the optical depth tau of the cell and the
// extrapolation distance lambda.  The general form goes to this value when
// the albedo goes to zero.
//
// The Python function DensmoreCoefficient has the same formula
KOKKOS_INLINE_FUNCTION double densmore_coefficient(double width, double alpha_abs,
                                                   double alpha_scat, double fleck_factor,
                                                   double extrapolation_distance) {
    const double alpha_total = alpha_abs + alpha_scat;
    const double tau = alpha_total * width;
    const double albedo = fleck_factor * alpha_abs / (alpha_total > 1e-300 ? alpha_total : 1e-300);
    const double divisor_no_albedo = 1.5 * tau + 3.0 * extrapolation_distance;
    const double coefficient_no_albedo = 2.0 / (divisor_no_albedo > 1e-30 ? divisor_no_albedo
                                                                         : 1e-30);
    const double root = Kokkos::sqrt(albedo > 0.0 ? 3.0 * albedo : 0.0);
    const double divisor_eps = 1.0 + extrapolation_distance * root;
    const double eps = (4.0 / 3.0) * root / (divisor_eps > 1e-30 ? divisor_eps : 1e-30);
    const double tau_squared = tau * tau;
    const double beta_squared = 3.0 * albedo * tau_squared
                                + 2.25 * albedo * albedo * tau_squared * tau_squared;
    const double beta = 1.5 * albedo * tau_squared
                        + Kokkos::sqrt(beta_squared > 0.0 ? beta_squared : 0.0);
    const double divisor_general = beta - 0.75 * eps * tau;
    const double coefficient_general = 0.5 * eps * beta
                                       / (divisor_general > 1e-30 ? divisor_general : 1e-30);
    return albedo > 1e-12 ? coefficient_general : coefficient_no_albedo;
}

} // namespace radpy
