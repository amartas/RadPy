#pragma once
#include <cstdint>
#include <limits>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "philox.hpp"
#include "imc_geometry.hpp"
#include "imc_lines.hpp"
#include "radpy_imc.h"

namespace radpy {

// Work type of the scattering arithmetic.  32 bits are sufficient for the
// frame transforms of a scattering, and consumer GPUs are much faster in 32
// bits.  These quantities always use 64 bits:
// - the positions
// - the energies
// - the tallies
#ifdef RADPY_IMC_WF64
using WorkFloat = double;
#else
using WorkFloat = float;
#endif

constexpr double kTwoPi = 6.283185307179586;
// Below this E / m_e c^2, the exact Klein-Nishina formula loses its leading
// terms to rounding, and a Taylor series replaces it
constexpr double kKleinNishinaSeriesLimit = 1.0e-2;
// Number of random number streams of one packet in one substep.  The
// downbranching adds one stream for the line that scatters a packet and one
// for the line that emits it
constexpr uint32_t kRandomStreams = 9;
constexpr uint32_t kRandomStreamsDownbranching = 11;
// Lower limit of the random number of an optical depth sample, -ln(u).  The
// random number generator can give zero, and the logarithm of zero is an
// infinite optical depth: the packet then has no more interactions.  The
// limit is the smallest normal number of the work type, because a smaller
// 64-bit number becomes zero in the 32-bit work type
constexpr WorkFloat kOpticalDepthRandomMin = std::numeric_limits<WorkFloat>::min();

// The event that ends the path of a packet in a substep
enum PathEvent : int32_t {
    EVENT_INTERACTION = 0,
    EVENT_FACE = 1,
    EVENT_STEP_END = 2,
    EVENT_BIN_EDGE = 3,
    EVENT_LINE_RESONANCE = 4
};

// Lower limit of a 64-bit divisor.  The 32-bit type has no number this small
template <class Float>
KOKKOS_INLINE_FUNCTION constexpr Float tiny_divisor() {
    if constexpr (sizeof(Float) == 8) return Float(1e-300);
    else return Float(0);
}

// Velocity of the flow at the position X.  Without the homologous flag, the
// velocity is zero (a static mesh, or a run with relativity = False)
KOKKOS_INLINE_FUNCTION void flow_velocity(const ImcTables &tables, double Xx, double Xy, double Xz,
                                          double &vx, double &vy, double &vz) {
    if (!tables.homologous) {
        vx = Xx - Xx;
        vy = vx;
        vz = vx;
        return;
    }
    if (tables.r_0_is_zero) {
        vx = Xx / tables.t_expansion;
        vy = Xy / tables.t_expansion;
        vz = Xz / tables.t_expansion;
        return;
    }
    double radius = Kokkos::sqrt(dot3(Xx, Xy, Xz, Xx, Xy, Xz));
    radius = radius > 1e-30 ? radius : 1e-30;
    const double factor = (radius - tables.r_0) / (radius * tables.t_expansion);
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

// Klein-Nishina total cross section divided by the Thomson cross section at
// the photon energy E = E_over_m_e * m_e c^2
KOKKOS_INLINE_FUNCTION double klein_nishina_ratio(double E_over_m_e) {
    const double E_over_m_e_clamped = E_over_m_e > kKleinNishinaSeriesLimit
                                          ? E_over_m_e
                                          : kKleinNishinaSeriesLimit;
    const double log_term = Kokkos::log1p(2.0 * E_over_m_e_clamped);
    const double one_plus_2_E_over_m_e = 1.0 + 2.0 * E_over_m_e_clamped;
    const double exact =
        0.75 * ((1.0 + E_over_m_e_clamped)
                    / (E_over_m_e_clamped * E_over_m_e_clamped * E_over_m_e_clamped)
                    * (2.0 * E_over_m_e_clamped * (1.0 + E_over_m_e_clamped)
                           / one_plus_2_E_over_m_e
                       - log_term)
                + log_term / (2.0 * E_over_m_e_clamped)
                - (1.0 + 3.0 * E_over_m_e_clamped)
                      / (one_plus_2_E_over_m_e * one_plus_2_E_over_m_e));
    const double series = 1.0 + E_over_m_e * (-2.0 + E_over_m_e * (5.2 + E_over_m_e
                                 * (-13.3 + E_over_m_e * (1144.0 / 35.0))));
    return E_over_m_e < kKleinNishinaSeriesLimit ? series : exact;
}

// Direction after a scattering of the direction D by the angle with the
// cosine cos_scatter and by the azimuth about D
template <class Float>
KOKKOS_INLINE_FUNCTION void scatter_direction(Float Dx, Float Dy, Float Dz, Float cos_scatter,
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

// Rate of change of the comoving frequency along the path, d nu_cmf / ds,
// for a packet with the lab frequency nu at X with the direction D
KOKKOS_INLINE_FUNCTION double comoving_drift_rate(const ImcTables &tables, double Xx, double Xy,
                                                  double Xz, double Dx, double Dy, double Dz,
                                                  double vx, double vy, double vz, double nu,
                                                  double nu_cmf, double doppler) {
    const double c_light = tables.c_light;
    if (tables.homologous && tables.r_0_is_zero) {
        // Analytic derivative for v = X / t
        const double v_dot_D = dot3(vx, vy, vz, Dx, Dy, Dz) / c_light;
        const double one_minus = 1.0 - v_dot_D > 1e-30 ? 1.0 - v_dot_D : 1e-30;
        const double lorentz = doppler / one_minus;
        return (nu / (c_light * tables.t_expansion))
               * (lorentz * lorentz * lorentz * v_dot_D * one_minus - lorentz);
    }
    // Finite difference along the path for all other flows
    double X_norm = Kokkos::sqrt(dot3(Xx, Xy, Xz, Xx, Xy, Xz));
    X_norm = X_norm > 1.0 ? X_norm : 1.0;
    const double ds = X_norm * 1e-7;
    double vx_ahead, vy_ahead, vz_ahead;
    flow_velocity(tables, Xx + ds * Dx, Xy + ds * Dy, Xz + ds * Dz, vx_ahead, vy_ahead, vz_ahead);
    const double doppler_ahead = doppler_factor<double>(Dx, Dy, Dz, vx_ahead, vy_ahead,
                                                        vz_ahead, c_light);
    return (nu * doppler_ahead - nu_cmf) / ds;
}

// Lab frequency of a packet that crossed the edge of its comoving bin.  The
// comoving frequency goes a small distance into the next bin (1e-3 of the
// relative width of that bin, and not less than 3e-7), so that the 32-bit
// frequency of the packet is in the next bin
KOKKOS_INLINE_FUNCTION double frequency_past_bin_edge(const double *nu_edges, int64_t n_bins,
                                                      int64_t bin, bool goes_up,
                                                      WorkFloat doppler) {
    const double nu_edge = nu_edges[goes_up ? bin + 1 : bin];
    int64_t far_edge = goes_up ? bin + 2 : bin - 1;
    far_edge = far_edge < 0 ? 0 : (far_edge > n_bins ? n_bins : far_edge);
    const double nu_edge_far = nu_edges[far_edge];
    const double nu_edge_safe = nu_edge > 1e-300 ? nu_edge : 1e-300;
    const double relative_width = Kokkos::fabs(nu_edge_far - nu_edge) / nu_edge_safe;
    const double relative_step = Kokkos::fmax(1e-3 * relative_width, 3e-7);
    const double doppler_safe = (double)(doppler > WorkFloat(1e-30) ? doppler
                                                                    : WorkFloat(1e-30));
    return (nu_edge * (1.0 + (goes_up ? relative_step : -relative_step))) / doppler_safe;
}

// One substep of one packet.  The packet moves to the nearest of these
// events, and then does that event:
// - its next interaction
// - the next cell face
// - the end of the time step
// - the edge of its comoving frequency bin
// - the next line resonance
//
// GAMMA adds the gamma-ray opacity and Compton scattering.  DOWNBRANCHING
// lets a packet that scatters on a line leave in a different line of the
// same upper level.  LINE_RESONANCE adds the lines of the resonance tables,
// with which a packet interacts at the position where its comoving frequency
// is the rest frequency of the line.  GEOMETRY is the mesh class
// (IMC_GEOMETRY_*), which selects the distance and neighbor functions
template <bool GAMMA, bool DOWNBRANCHING, bool LINE_RESONANCE, int32_t GEOMETRY>
struct Substep {
    ImcTables tables;
    ImcPackets packets;
    int64_t n_packets;
    uint64_t seed;
    // Random numbers from the caller, with the index k * n_packets + i for
    // the stream k of the packet i, or NULL for the Philox generator
    const double *supplied_random;

    KOKKOS_INLINE_FUNCTION void operator()(const int64_t i) const {
        const double c_light = tables.c_light;
        const int64_t n_bins = tables.n_bins;
        const double *nu_edges = tables.nu_edges;

        double Xx = packets.X[3 * i + 0];
        double Xy = packets.X[3 * i + 1];
        double Xz = packets.X[3 * i + 2];
        double Dx = packets.D[3 * i + 0];
        double Dy = packets.D[3 * i + 1];
        double Dz = packets.D[3 * i + 2];
        double nu = (double)packets.nu[i];
        double E = packets.E[i];
        int32_t idx = packets.idx[i];
        const double tau_remaining = (double)packets.tau_remaining[i];
        double t_remaining = (double)packets.t_remaining[i];
        double t_escape = (double)packets.t_escape[i];
        const bool is_gamma = packets.gamma[i] != 0;

        const bool in_mesh = idx >= 0;
        const int64_t cell = in_mesh ? (int64_t)idx : 0;
        const bool not_escaped = t_escape != t_escape;
        const bool active = in_mesh && (t_remaining > tables.t_eps) && not_escaped;

        // Comoving frequency and its bin at the start of the path
        double vx, vy, vz;
        flow_velocity(tables, Xx, Xy, Xz, vx, vy, vz);
        const double doppler = doppler_factor<double>(Dx, Dy, Dz, vx, vy, vz, c_light);
        const double nu_cmf = nu * doppler;
        int64_t bin = count_below(nu_edges, 0, n_bins + 1, nu_cmf) - 1;
        bin = bin < -1 ? -1 : bin;
        bin = bin > n_bins ? n_bins : bin;
        const int64_t bin_clamped = bin < 0 ? 0 : (bin > n_bins - 1 ? n_bins - 1 : bin);
        const int64_t cell_bin = cell * n_bins + bin_clamped;
        const double alpha_abs_optical = tables.alpha_abs[cell_bin];
        const double alpha_scat_optical = tables.alpha_scat[cell_bin];

        double alpha_abs, alpha_scat;
        if constexpr (GAMMA) {
            // Photoelectric absorption ~ E^-3.5 and Compton scattering with
            // the Klein-Nishina cross section
            double E_MeV = nu_cmf * tables.nu_to_MeV;
            E_MeV = E_MeV > 1e-12 ? E_MeV : 1e-12;
            const double E_over_m_e = E_MeV / tables.m_e_MeV;
            const double kn_ratio = klein_nishina_ratio(E_over_m_e);
            const double compton = tables.gamma_compton[cell];
            const double photoelectric = tables.gamma_photoelectric[cell];
            const double alpha_abs_gamma = photoelectric * Kokkos::exp(-3.5 * Kokkos::log(E_MeV));
            const double alpha_scat_gamma = compton * kn_ratio;
            alpha_abs = is_gamma ? alpha_abs_gamma : alpha_abs_optical;
            alpha_scat = is_gamma ? alpha_scat_gamma : alpha_scat_optical;
        } else {
            alpha_abs = alpha_abs_optical;
            alpha_scat = alpha_scat_optical;
        }
        alpha_abs = in_mesh ? alpha_abs : 0.0;
        alpha_scat = in_mesh ? alpha_scat : 0.0;

        // Implicit Monte Carlo (Fleck and Cummings 1971): the fraction
        // fleck_factor of an absorption heats the gas along the path, and the
        // remainder is an effective scattering (absorption with emission in
        // the same time step)
        const double fleck_factor = is_gamma ? 0.0 : tables.fleck_factor[cell];
        const double alpha_deposit = fleck_factor * alpha_abs;
        const double alpha_effective_scat = alpha_abs - alpha_deposit;
        const double alpha_interaction_cmf = alpha_effective_scat + alpha_scat;
        const double alpha_interaction_lab = alpha_interaction_cmf * doppler;

        double distance_interaction = tau_remaining / (alpha_interaction_lab > 1e-300
                                                           ? alpha_interaction_lab : 1e-300);
        distance_interaction = alpha_interaction_lab > 0.0 ? distance_interaction : kInfinity;

        double distance_face;
        int32_t face;
        int32_t neighbor;
        if constexpr (GEOMETRY == IMC_GEOMETRY_SPHERICAL_3D) {
            spherical_3d_distance(tables, Xx, Xy, Xz, Dx, Dy, Dz, cell, distance_face, face);
            neighbor = spherical_3d_neighbor(tables, (int32_t)cell, face);
        } else if constexpr (GEOMETRY == IMC_GEOMETRY_SPHERICAL_2D) {
            spherical_2d_distance(tables, Xx, Xy, Xz, Dx, Dy, Dz, cell, distance_face, face);
            neighbor = spherical_2d_neighbor(tables, (int32_t)cell, face);
        } else {
            spherical_1d_distance(tables, Xx, Xy, Xz, Dx, Dy, Dz, cell, distance_face, face);
            neighbor = spherical_1d_neighbor(tables, (int32_t)cell, face);
        }

        const double distance_step_end = c_light * t_remaining;

        // Distance to the edge of the comoving bin.  The opacity of a gamma
        // ray does not use the bins
        const double dnu_ds = comoving_drift_rate(tables, Xx, Xy, Xz, Dx, Dy, Dz, vx, vy, vz, nu,
                                                  nu_cmf, doppler);
        const double nu_edge_low = nu_edges[bin_clamped];
        const double nu_edge_high = nu_edges[bin_clamped + 1 < n_bins ? bin_clamped + 1 : n_bins];
        const double nu_edge_target = dnu_ds < 0.0 ? nu_edge_low : nu_edge_high;
        const double dnu_ds_safe = Kokkos::fabs(dnu_ds) > 1e-300 ? dnu_ds : 1.0;
        double distance_bin_edge = (nu_edge_target - nu_cmf) / dnu_ds_safe;
        const bool bin_in_grid = (bin >= 0) && (bin < n_bins);
        const bool bin_edge_ok = bin_in_grid && active && (Kokkos::fabs(dnu_ds) > 1e-300)
                                 && (!is_gamma);
        distance_bin_edge = bin_edge_ok ? distance_bin_edge : kInfinity;

        // Distance to the next line resonance in the direction of the
        // frequency drift: the position where the comoving frequency of the
        // packet is the rest frequency of the line.  A packet does not
        // interact again with the resonance that it crossed last or that
        // emitted it.  Rounding can put the comoving frequency of such a
        // packet on the side of the rest frequency from which the line is
        // the next resonance again, so the search goes to the resonance
        // after it
        int32_t resonance_before = -1;
        int32_t resonance_next = -2;
        int64_t row_first = 0;
        int64_t n_row = 0;
        int64_t row_position = 0;
        double distance_resonance = kInfinity;
        if constexpr (LINE_RESONANCE) {
            resonance_before = packets.resonance_line[i];
            row_first = tables.resonance_row_start[cell];
            n_row = tables.resonance_row_start[cell + 1] - row_first;
            const bool drifts_down = dnu_ds < 0.0;
            const int64_t n_below = count_below(tables.resonance_nu, row_first, n_row, nu_cmf);
            int64_t position = drifts_down ? n_below - 1 : n_below;
            bool found = active && (!is_gamma) && (Kokkos::fabs(dnu_ds) > 1e-300)
                         && (position >= 0) && (position < n_row);
            const bool is_resonance_before =
                found && (resonance_before >= 0)
                && (tables.resonance_line[row_first + position] == resonance_before);
            position = is_resonance_before ? position + (drifts_down ? -1 : 1) : position;
            found = found && (position >= 0) && (position < n_row);
            row_position = found ? position : 0;
            resonance_next = found ? tables.resonance_line[row_first + row_position] : -2;
            const double nu_resonance = found ? tables.resonance_nu[row_first + row_position]
                                              : 0.0;
            distance_resonance = (nu_resonance - nu_cmf) / dnu_ds_safe;
            distance_resonance = (found && (distance_resonance >= 0.0)) ? distance_resonance
                                                                        : kInfinity;
        }

        // The nearest event ends the path
        const double candidate_interaction = active ? distance_interaction : kInfinity;
        const double candidate_face = (active && (distance_face < kInfinity)) ? distance_face
                                                                             : kInfinity;
        const double candidate_step_end = active ? distance_step_end : kInfinity;
        const double candidate_bin_edge = (active && (distance_bin_edge < kInfinity))
                                              ? distance_bin_edge : kInfinity;
        double distance_nearest = candidate_interaction;
        int32_t event = EVENT_INTERACTION;
        if (candidate_face < distance_nearest) {
            distance_nearest = candidate_face;
            event = EVENT_FACE;
        }
        if (candidate_step_end < distance_nearest) {
            distance_nearest = candidate_step_end;
            event = EVENT_STEP_END;
        }
        if (candidate_bin_edge < distance_nearest) {
            distance_nearest = candidate_bin_edge;
            event = EVENT_BIN_EDGE;
        }
        if constexpr (LINE_RESONANCE) {
            const double candidate_resonance = (active && (distance_resonance < kInfinity))
                                                   ? distance_resonance : kInfinity;
            if (candidate_resonance < distance_nearest) {
                distance_nearest = candidate_resonance;
                event = EVENT_LINE_RESONANCE;
            }
        }
        const double distance_step = active ? distance_nearest : 0.0;

        // The energy of the packet decreases along the path as
        // exp(-alpha_deposit s).  The path integral of the energy is
        // E * path_effective
        const double alpha_deposit_lab = alpha_deposit * doppler;
        const double tau_deposit_path = alpha_deposit_lab * distance_step;
        const double one_minus_exp_path = (double)(-Kokkos::expm1((WorkFloat)(-tau_deposit_path)));
        const double path_effective = tau_deposit_path > 1e-6
                                          ? one_minus_exp_path / (alpha_deposit_lab > 1e-300
                                                                      ? alpha_deposit_lab : 1e-300)
                                          : distance_step;

        // Path length estimator of J_nu in the comoving frame.  The energy
        // and the path each give one Doppler factor
        const double doppler_squared = doppler * doppler;
        if (tables.J_nu_tally != nullptr) {
            const bool tally_ok = active && (!is_gamma) && in_mesh && (bin >= 0) && (bin < n_bins)
                                  && (path_effective > 0.0) && (E > 0.0);
            if (tally_ok)
                Kokkos::atomic_add(&tables.J_nu_tally[cell_bin],
                                   E * path_effective * doppler_squared);
        }

        // Absorption along the path
        {
            double tau_deposit = alpha_deposit * doppler * distance_step;
            tau_deposit = tau_deposit > 0.0 ? tau_deposit : 0.0;
            const double E_deposit = E * (double)(-Kokkos::expm1((WorkFloat)(-tau_deposit)));
            if (tables.E_absorbed_tally != nullptr && E_deposit != 0.0)
                Kokkos::atomic_add(&tables.E_absorbed_tally[cell], E_deposit * doppler);
            E = E - E_deposit;
        }

        // Move
        Xx = Xx + distance_step * Dx;
        Xy = Xy + distance_step * Dy;
        Xz = Xz + distance_step * Dz;
        t_remaining = t_remaining - distance_step / c_light;
        double tau_after_path = tau_remaining - alpha_interaction_lab * distance_step;
        tau_after_path = tau_after_path > 0.0 ? tau_after_path : 0.0;

        const bool crosses_face = active && (event == EVENT_FACE);
        bool interacts = active && (event == EVENT_INTERACTION);

        // Line resonance.  In the Sobolev approximation, the resonance is
        // one point on the path, and the packet interacts there with the
        // probability 1 - exp(-tau).  The optical depth uses the frequency
        // drift along this path, tau = chi / |d nu_cmf / ds|.
        //
        // The fraction epsilon of an interaction is absorption, and the
        // fraction fleck_factor of an absorption heats the gas.  As on a
        // path, the packet gives that energy to the gas and does not end:
        // it loses the fraction epsilon * fleck_factor * (1 - exp(-tau)) of
        // its energy.  The packet, which now has less energy, interacts with
        // the optical depth tau_interaction, for which the energy of the
        // scatterings and of the emissions is the same as without the
        // energy loss:
        //     1 - exp(-tau_interaction) = (1 - w) p / (1 - w p),
        // with w = epsilon * fleck_factor and p = 1 - exp(-tau)
        bool interacts_at_resonance = false;
        bool passes_resonance = false;
        double resonance_epsilon = 0.0;
        double resonance_deposit_fraction = 0.0;
        if constexpr (LINE_RESONANCE) {
            const bool at_resonance = active && (event == EVENT_LINE_RESONANCE);
            const double chi = at_resonance
                                   ? (double)tables.resonance_chi[row_first + row_position]
                                   : 0.0;
            resonance_epsilon = at_resonance
                                    ? (double)tables.resonance_epsilon[row_first + row_position]
                                    : 0.0;
            const double drift_rate = Kokkos::fabs(dnu_ds);
            const double drift_rate_safe = drift_rate > 1e-300 ? drift_rate : 1e-300;
            // Estimator of J_blue, the mean intensity in the comoving frame
            // at the blue edge of the line: the radiation that arrives at
            // the resonance, before the line changes it (the J of the
            // Sobolev escape probability method, Castor 1970 at
            // https://academic.oup.com/mnras/article/149/2/111/2601543).  This
            // is the path length estimator of J_nu for a frequency interval at
            // the rest frequency of the line.  The packet has a comoving
            // frequency in the interval d nu along the path
            // d nu / |d nu_cmf / ds|, thus the tally for a unit of frequency
            // is E * Doppler^2 / |d nu_cmf / ds|.  At the resonance, the
            // Doppler factor is the rest frequency of the line divided by
            // the lab frequency of the packet
            if (tables.J_blue_tally != nullptr && at_resonance && (E > 0.0)) {
                const double doppler_resonance = tables.resonance_nu[row_first + row_position]
                                                 / nu;
                Kokkos::atomic_add(&tables.J_blue_tally[row_first + row_position],
                                   E * doppler_resonance * doppler_resonance / drift_rate_safe);
            }
            double tau_resonance = chi / drift_rate_safe;
            tau_resonance = Kokkos::fmin(at_resonance ? tau_resonance : 0.0, 700.0);
            resonance_deposit_fraction = resonance_epsilon * fleck_factor;
            const double interaction_probability =
                (double)(-Kokkos::expm1((WorkFloat)(-tau_resonance)));
            double E_deposit = E * resonance_deposit_fraction * interaction_probability;
            E_deposit = (at_resonance && (E_deposit > 0.0)) ? E_deposit : 0.0;
            if (tables.E_absorbed_tally != nullptr && E_deposit != 0.0)
                Kokkos::atomic_add(&tables.E_absorbed_tally[cell], E_deposit * doppler);
            E = E - E_deposit;
            const double tau_interaction =
                resonance_deposit_fraction > 0.0
                    ? Kokkos::log1p((1.0 - resonance_deposit_fraction)
                                    * Kokkos::expm1(tau_resonance))
                    : tau_resonance;
            const double tau_after_resonance = tau_after_path - tau_interaction;
            interacts_at_resonance = at_resonance && (tau_after_resonance <= 0.0);
            passes_resonance = at_resonance && (tau_after_resonance > 0.0);
            tau_after_path = passes_resonance ? tau_after_resonance : tau_after_path;
            interacts = interacts || interacts_at_resonance;
        }

        // Face crossing.  A small step along D puts the packet on the far
        // side of the face
        const int32_t cell_before = idx;
        idx = crosses_face ? neighbor : idx;
        if (crosses_face) {
            const double radius = Kokkos::sqrt(dot3(Xx, Xy, Xz, Xx, Xy, Xz));
            const double step_past_face = Kokkos::fmax(1e-9 * Kokkos::fabs(distance_nearest),
                                                       1e-12 * radius);
            Xx = Xx + step_past_face * Dx;
            Xy = Xy + step_past_face * Dy;
            Xz = Xz + step_past_face * Dz;
        }

        // A face without a neighbor cell is a border of the mesh
        if (crosses_face && neighbor < 0) {
            const int32_t condition = tables.border_condition[face];
            if (condition == IMC_BORDER_OPEN) {
                // The propagate loop replaces the zero with the observer time
                idx = -2;
                t_escape = 0.0;
            } else if (condition == IMC_BORDER_ABSORB) {
                idx = -1;
                t_remaining = 0.0;
                Kokkos::atomic_add(&tables.E_border_tally[face], E);
            } else {
                double radius = Kokkos::sqrt(dot3(Xx, Xy, Xz, Xx, Xy, Xz));
                radius = radius > 1e-30 ? radius : 1e-30;
                double normal_x, normal_y, normal_z;
                spherical_normal(Xx, Xy, Xz, face, normal_x, normal_y, normal_z);
                const double D_dot_normal = dot3(Dx, Dy, Dz, normal_x, normal_y, normal_z);
                // The normal of the inner sphere points into the cell.  A
                // packet that already moves into the cell keeps its direction:
                // this occurs when the step after a reflection was too small
                // to put the packet back into its cell
                const double D_dot_outward = (face == 0) ? -D_dot_normal : D_dot_normal;
                if (condition == IMC_BORDER_REFLECT && D_dot_outward > 0.0) {
                    Dx = Dx - 2.0 * D_dot_normal * normal_x;
                    Dy = Dy - 2.0 * D_dot_normal * normal_y;
                    Dz = Dz - 2.0 * D_dot_normal * normal_z;
                }
                idx = cell_before;
                const double step_into_cell = 1e-9 * radius;
                Xx = Xx + step_into_cell * Dx;
                Xy = Xy + step_into_cell * Dy;
                Xz = Xz + step_into_cell * Dz;
            }
        }

        // Scattering and emission.  The kernel computes the result of an
        // interaction for each packet and uses it only when the packet
        // interacts, so the code has few branches
        const int64_t cell_now = idx >= 0 ? (int64_t)idx : 0;
        double v_now_x, v_now_y, v_now_z;
        flow_velocity(tables, Xx, Xy, Xz, v_now_x, v_now_y, v_now_z);
        const WorkFloat c_light_work = (WorkFloat)c_light;
        const WorkFloat doppler_in_work = doppler_factor<WorkFloat>(
            (WorkFloat)Dx, (WorkFloat)Dy, (WorkFloat)Dz, (WorkFloat)v_now_x, (WorkFloat)v_now_y,
            (WorkFloat)v_now_z, c_light_work);
        const WorkFloat nu_cmf_in_work = (WorkFloat)nu * doppler_in_work;
        const double doppler_in = doppler_factor<double>(Dx, Dy, Dz, v_now_x, v_now_y, v_now_z,
                                                         c_light);
        const double nu_cmf_in = nu * doppler_in;

        // Random numbers.  The sequence of the streams is fixed
        double u_scatter, u_iso_cos, u_iso_azimuth, u_kn_cos, u_kn_azimuth, u_thermalize,
            u_emission_bin, u_in_bin, u_tau;
        double u_line = 0.0;
        double u_branch = 0.0;
        if (supplied_random != nullptr) {
            u_scatter = supplied_random[0 * n_packets + i];
            u_iso_cos = supplied_random[1 * n_packets + i];
            u_iso_azimuth = supplied_random[2 * n_packets + i];
            u_kn_cos = supplied_random[3 * n_packets + i];
            u_kn_azimuth = supplied_random[4 * n_packets + i];
            u_thermalize = supplied_random[5 * n_packets + i];
            u_emission_bin = supplied_random[6 * n_packets + i];
            u_in_bin = supplied_random[7 * n_packets + i];
            u_tau = supplied_random[8 * n_packets + i];
            if constexpr (DOWNBRANCHING) {
                u_line = supplied_random[9 * n_packets + i];
                u_branch = supplied_random[10 * n_packets + i];
            }
        } else {
            const uint32_t offset = (uint32_t)i * (DOWNBRANCHING ? kRandomStreamsDownbranching
                                                                 : kRandomStreams);
            u_scatter = philox_uniform(seed, offset + 0u);
            u_iso_cos = philox_uniform(seed, offset + 1u);
            u_iso_azimuth = philox_uniform(seed, offset + 2u);
            u_kn_cos = philox_uniform(seed, offset + 3u);
            u_kn_azimuth = philox_uniform(seed, offset + 4u);
            u_thermalize = philox_uniform(seed, offset + 5u);
            u_emission_bin = philox_uniform(seed, offset + 6u);
            u_in_bin = philox_uniform(seed, offset + 7u);
            u_tau = philox_uniform(seed, offset + 8u);
            if constexpr (DOWNBRANCHING) {
                u_line = philox_uniform(seed, offset + 9u);
                u_branch = philox_uniform(seed, offset + 10u);
            }
        }

        // An interaction is a scattering with the probability
        // alpha_scat / (alpha_scat + alpha_effective_scat).  If not, the gas
        // absorbs the packet and emits it again with a new frequency
        const double alpha_scat_sum = alpha_scat + alpha_effective_scat;
        double scatter_probability = alpha_scat / (alpha_scat_sum > 1e-300 ? alpha_scat_sum
                                                                          : 1e-300);
        if constexpr (LINE_RESONANCE) {
            // At a resonance, the packet already gave the fraction
            // epsilon * fleck_factor of the interaction to the gas.  The
            // remainder is a scattering with the fraction 1 - epsilon and an
            // absorption with emission in the same time step if not
            const double fraction_left = 1.0 - resonance_deposit_fraction;
            const double resonance_scatter_probability =
                (1.0 - resonance_epsilon) / (fraction_left > 1e-300 ? fraction_left : 1e-300);
            scatter_probability = interacts_at_resonance ? resonance_scatter_probability
                                                         : scatter_probability;
        }
        const bool scatters = u_scatter < scatter_probability;
        const bool emits_again = !scatters;

        // Downbranching (Lucy 1999, A&A 345, 211).  A packet that scatters
        // on a line excites the upper level of that line.  The level emits
        // the packet in one of its lines: the branch j has the probability
        // A_j nu_j beta_j / sum_k (A_k nu_k beta_k), where beta is the
        // escape probability of the line.  A packet that leaves in the same
        // line keeps its comoving frequency.  A packet that leaves in a
        // different line gets the rest frequency of that line
        double nu_cmf_kept = (double)nu_cmf_in_work;
        bool emits_in_other_line = false;
        int64_t line_emitting = -1;
        if constexpr (DOWNBRANCHING) {
            const float *level_density = tables.level_density + cell * tables.n_levels;
            const double c_t = c_light * tables.t_expansion;
            const float c_t_f32 = (float)c_t;
            bool has_line = false;
            int64_t line_scattering = 0;
            // A scattering in a bin is a scattering on a line with the
            // probability that is the part of the scattering coefficient
            // from the lines of the bin.  The resonances are not in this
            // part: a packet interacts with them at their position
            bool scatters_in_bin = interacts && scatters && (!is_gamma);
            if constexpr (LINE_RESONANCE)
                scatters_in_bin = scatters_in_bin && (!interacts_at_resonance);
            if (scatters_in_bin) {
                const float bin_line_weight = segment_weight(tables.scatter_selection, cell,
                                                             bin_clamped);
                const double dnu_bin = nu_edges[bin_clamped + 1] - nu_edges[bin_clamped];
                const double alpha_scat_lines = (double)bin_line_weight / (c_t * dnu_bin);
                double other_fraction = 1.0 - alpha_scat_lines
                                                  / (alpha_scat_optical > 1e-300
                                                         ? alpha_scat_optical : 1e-300);
                other_fraction = other_fraction < 0.0 ? 0.0 : (other_fraction > 1.0
                                                                   ? 1.0 : other_fraction);
                if (u_line >= other_fraction) {
                    double u_in_lines = (u_line - other_fraction)
                                        / (1.0 - other_fraction > 1e-300 ? 1.0 - other_fraction
                                                                         : 1e-300);
                    u_in_lines = u_in_lines < 0.0 ? 0.0 : (u_in_lines > 1.0 ? 1.0 : u_in_lines);
                    // The line of the bin, with the scattering part of its
                    // expansion opacity as the weight
                    ResonanceOfCell is_resonance{tables.resonance_line, row_first, n_row,
                                                 u_in_lines > 0.5};
                    const int64_t line_selected = select_item(
                        tables.scatter_selection, cell, bin_clamped, bin_line_weight, u_in_lines,
                        [&](int64_t line) {
                            if (LINE_RESONANCE && is_resonance(line)) return 0.0f;
                            float one_minus_exp;
                            line_depth(level_density[tables.line_lower_level[line]],
                                       level_density[tables.line_upper_level[line]],
                                       tables.line_weight_ratio[line], tables.line_kappa[line],
                                       c_t_f32, one_minus_exp);
                            return (one_minus_exp * tables.line_nu_f32[line])
                                   * tables.line_scatter_fraction[cell * tables.n_upper
                                                                  + tables.line_upper[line]];
                        });
                    has_line = line_selected >= 0;
                    line_scattering = has_line ? line_selected : 0;
                }
            }
            if constexpr (LINE_RESONANCE) {
                if (interacts_at_resonance && scatters && (!is_gamma)) {
                    line_scattering = (int64_t)resonance_next;
                    has_line = true;
                }
            }
            if (has_line) {
                const int64_t upper = tables.line_upper[line_scattering];
                const float upper_weight = segment_weight(tables.emission_selection, cell, upper);
                const int64_t branch = select_item(
                    tables.emission_selection, cell, upper, upper_weight, u_branch,
                    [&](int64_t position) {
                        float one_minus_exp;
                        const float tau = line_depth(
                            level_density[tables.branch_lower_level[position]],
                            level_density[tables.branch_upper_level[position]],
                            tables.branch_weight_ratio[position], tables.branch_kappa[position],
                            c_t_f32, one_minus_exp);
                        return tables.branch_A_nu[position]
                               * line_escape_probability(tau, one_minus_exp);
                    });
                line_emitting = branch >= 0 ? (int64_t)tables.branch_line[branch] : -1;
            }
            emits_in_other_line = (line_emitting >= 0) && (line_emitting != line_scattering);
            nu_cmf_kept = emits_in_other_line ? tables.line_nu[line_emitting]
                                              : (double)nu_cmf_in_work;
        }

        const WorkFloat E_in_MeV = nu_cmf_in_work * (WorkFloat)tables.nu_to_MeV;
        const WorkFloat E_in_over_m_e = (E_in_MeV > WorkFloat(1e-12) ? E_in_MeV : WorkFloat(1e-12))
                                        / (WorkFloat)tables.m_e_MeV;

        // Isotropic direction in the comoving frame
        const WorkFloat iso_cos = WorkFloat(2) * (WorkFloat)u_iso_cos - WorkFloat(1);
        const WorkFloat iso_sin_squared = WorkFloat(1) - iso_cos * iso_cos;
        const WorkFloat iso_sin = Kokkos::sqrt(iso_sin_squared > WorkFloat(0) ? iso_sin_squared
                                                                              : WorkFloat(0));
        const WorkFloat iso_azimuth = (WorkFloat)kTwoPi * (WorkFloat)u_iso_azimuth;
        const WorkFloat D_iso_x = iso_sin * Kokkos::cos(iso_azimuth);
        const WorkFloat D_iso_y = iso_sin * Kokkos::sin(iso_azimuth);
        const WorkFloat D_iso_z = iso_cos;

        bool compton_thermalizes = false;
        bool compton_survives = false;
        WorkFloat D_cmf_x = D_iso_x, D_cmf_y = D_iso_y, D_cmf_z = D_iso_z;
        WorkFloat compton_energy_ratio = WorkFloat(1);
        if constexpr (GAMMA) {
            // Compton scattering.  The scattering cosine comes from the
            // inverse Klein-Nishina distribution table.  The photon keeps the
            // fraction compton_energy_ratio of its energy.  The packet stays
            // a gamma ray with that probability.  If not, the electron takes
            // the packet and the gas emits it as an optical packet
            const bool gamma_scatters = scatters && is_gamma;
            const double log_x_first = tables.kn_log_x[0];
            const double log_x_last = tables.kn_log_x[tables.n_kn_x - 1];
            const WorkFloat log_x_work = Kokkos::log(E_in_over_m_e > WorkFloat(1e-30)
                                                         ? E_in_over_m_e : WorkFloat(1e-30));
            double log_x = (double)log_x_work;
            log_x = Kokkos::fmin(Kokkos::fmax(log_x, log_x_first), log_x_last);
            int64_t row = count_below(tables.kn_log_x, 0, tables.n_kn_x, log_x);
            row = row < 1 ? 1 : (row > tables.n_kn_x - 1 ? tables.n_kn_x - 1 : row);
            const double log_x_low = tables.kn_log_x[row - 1];
            const double log_x_high = tables.kn_log_x[row];
            const double row_weight = (log_x - log_x_low)
                                      / (log_x_high - log_x_low > 1e-30 ? log_x_high - log_x_low
                                                                        : 1e-30);
            const double column_position = (u_kn_cos < 0.0 ? 0.0 : (u_kn_cos > 1.0 ? 1.0
                                                                                   : u_kn_cos))
                                           * (double)(tables.n_kn_u - 1);
            int64_t column = (int64_t)Kokkos::floor(column_position);
            column = column < 0 ? 0 : (column > tables.n_kn_u - 2 ? tables.n_kn_u - 2 : column);
            const double column_weight = column_position - (double)column;
            const int64_t entry_low = (row - 1) * tables.n_kn_u + column;
            const int64_t entry_high = row * tables.n_kn_u + column;
            const double cos_low_0 = tables.kn_cos_table[entry_low];
            const double cos_low_1 = tables.kn_cos_table[entry_low + 1];
            const double cos_high_0 = tables.kn_cos_table[entry_high];
            const double cos_high_1 = tables.kn_cos_table[entry_high + 1];
            const double cos_low = cos_low_0 + (cos_low_1 - cos_low_0) * column_weight;
            const double cos_high = cos_high_0 + (cos_high_1 - cos_high_0) * column_weight;
            const double cos_compton = cos_low + (cos_high - cos_low) * row_weight;
            WorkFloat D_compton_x, D_compton_y, D_compton_z;
            scatter_direction<WorkFloat>((WorkFloat)Dx, (WorkFloat)Dy, (WorkFloat)Dz,
                                         (WorkFloat)cos_compton,
                                         (WorkFloat)(kTwoPi * u_kn_azimuth), D_compton_x,
                                         D_compton_y, D_compton_z);
            compton_energy_ratio = WorkFloat(1)
                                   / (WorkFloat(1)
                                      + E_in_over_m_e * (WorkFloat(1) - (WorkFloat)cos_compton));
            compton_thermalizes = gamma_scatters && (u_thermalize > (double)compton_energy_ratio);
            compton_survives = gamma_scatters && (!compton_thermalizes);
            D_cmf_x = compton_survives ? D_compton_x : D_iso_x;
            D_cmf_y = compton_survives ? D_compton_y : D_iso_y;
            D_cmf_z = compton_survives ? D_compton_z : D_iso_z;
        }

        // Frequency of an emission, from the emissivity distribution of the cell
        const double emission_target = u_emission_bin * tables.emission_total[cell_now];
        int64_t emission_bin = count_below(tables.emission_cumulative, cell_now * n_bins, n_bins,
                                           emission_target);
        emission_bin = emission_bin < 0 ? 0 : (emission_bin > n_bins - 1 ? n_bins - 1
                                                                         : emission_bin);
        const double nu_bin_low = nu_edges[emission_bin];
        const double nu_bin_high = nu_edges[emission_bin + 1];
        const WorkFloat nu_emission = (WorkFloat)(nu_bin_low
                                                  + u_in_bin * (nu_bin_high - nu_bin_low));

        // New comoving frequency: a 64-bit copy of a 32-bit value, or the
        // 64-bit rest frequency of the line that emits the packet
        const bool takes_emission = emits_again || compton_thermalizes;
        double nu_cmf_out_work;
        if constexpr (GAMMA) {
            nu_cmf_out_work = compton_survives
                                  ? (double)(nu_cmf_in_work * compton_energy_ratio)
                                  : (takes_emission ? (double)nu_emission : nu_cmf_kept);
        } else {
            nu_cmf_out_work = takes_emission ? (double)nu_emission : nu_cmf_kept;
        }

        // Direction in the lab frame.  The transform to the lab frame is the
        // boost with the opposite velocity
        WorkFloat nu_lab_unused, D_lab_x_work, D_lab_y_work, D_lab_z_work;
        boost<WorkFloat>((WorkFloat)nu_cmf_out_work, D_cmf_x, D_cmf_y, D_cmf_z,
                         (WorkFloat)(-v_now_x), (WorkFloat)(-v_now_y), (WorkFloat)(-v_now_z),
                         c_light_work, nu_lab_unused, D_lab_x_work, D_lab_y_work, D_lab_z_work);
        double D_out_x = (double)D_lab_x_work;
        double D_out_y = (double)D_lab_y_work;
        double D_out_z = (double)D_lab_z_work;
        double D_out_norm = Kokkos::sqrt(dot3(D_out_x, D_out_y, D_out_z, D_out_x, D_out_y,
                                              D_out_z));
        D_out_norm = D_out_norm > 1e-300 ? D_out_norm : 1e-300;
        D_out_x = D_out_x / D_out_norm;
        D_out_y = D_out_y / D_out_norm;
        D_out_z = D_out_z / D_out_norm;
        double doppler_out = doppler_factor<double>(D_out_x, D_out_y, D_out_z, v_now_x, v_now_y,
                                                    v_now_z, c_light);
        doppler_out = doppler_out > 1e-30 ? doppler_out : 1e-30;
        // A coherent scattering keeps the 64-bit comoving frequency, so the
        // 32-bit work type adds no frequency noise
        const double nu_cmf_out = (nu_cmf_out_work == (double)nu_cmf_in_work) ? nu_cmf_in
                                                                              : nu_cmf_out_work;
        const double nu_lab_out = nu_cmf_out / doppler_out;
        // The comoving energy does not change in an interaction
        const double E_out = E * (doppler_in / doppler_out);

        E = interacts ? E_out : E;
        nu = interacts ? nu_lab_out : nu;
        Dx = interacts ? D_out_x : Dx;
        Dy = interacts ? D_out_y : Dy;
        Dz = interacts ? D_out_z : Dz;

        // The resonance that the packet does not interact with again is one
        // of these resonances:
        // - the resonance that it crossed
        // - the resonance that scattered it into the same line
        // - the line that emitted it
        if constexpr (LINE_RESONANCE) {
            int32_t resonance_after_interaction = (interacts_at_resonance && scatters)
                                                      ? resonance_next : -1;
            if constexpr (DOWNBRANCHING) {
                resonance_after_interaction = (scatters && emits_in_other_line)
                                                  ? (int32_t)line_emitting
                                                  : resonance_after_interaction;
            }
            packets.resonance_line[i] = interacts ? resonance_after_interaction
                                                  : (passes_resonance ? resonance_next
                                                                      : resonance_before);
        }

        const bool crosses_bin_edge = active && (event == EVENT_BIN_EDGE);
        if (crosses_bin_edge)
            nu = frequency_past_bin_edge(nu_edges, n_bins, bin_clamped, dnu_ds >= 0.0,
                                         doppler_in_work);

        if constexpr (GAMMA) {
            // A gamma-ray packet that the gas absorbed, or that lost its
            // energy to an electron, continues as an optical packet
            const bool becomes_optical = interacts && is_gamma
                                         && (emits_again || compton_thermalizes);
            if (tables.E_gamma_tally != nullptr && becomes_optical)
                Kokkos::atomic_add(&tables.E_gamma_tally[cell_now], E);
            packets.gamma[i] = (is_gamma && !becomes_optical) ? (int8_t)1 : (int8_t)0;
        }

        const WorkFloat u_tau_work = (WorkFloat)u_tau;
        const double tau_new = (double)(-Kokkos::log(u_tau_work > kOpticalDepthRandomMin
                                                         ? u_tau_work : kOpticalDepthRandomMin));
        const double tau_out = interacts ? tau_new : tau_after_path;

        packets.X[3 * i + 0] = Xx;
        packets.X[3 * i + 1] = Xy;
        packets.X[3 * i + 2] = Xz;
        packets.D[3 * i + 0] = Dx;
        packets.D[3 * i + 1] = Dy;
        packets.D[3 * i + 2] = Dz;
        packets.nu[i] = (float)nu;
        packets.E[i] = E;
        packets.idx[i] = idx;
        packets.tau_remaining[i] = (float)tau_out;
        packets.t_remaining[i] = (float)t_remaining;
        packets.t_escape[i] = (float)t_escape;
    }
};

template <bool GAMMA, bool DOWNBRANCHING, bool LINE_RESONANCE, int32_t GEOMETRY>
void launch_substep(const ExecSpace &exec, const ImcTables &tables, const ImcPackets &packets,
                    int64_t n_packets, uint64_t seed, const double *supplied_random) {
    Substep<GAMMA, DOWNBRANCHING, LINE_RESONANCE, GEOMETRY> substep{
        tables, packets, n_packets, seed, supplied_random};
    Kokkos::parallel_for("radpy_imc_substep", RangePolicy(exec, 0, n_packets), substep);
}

} // namespace radpy
