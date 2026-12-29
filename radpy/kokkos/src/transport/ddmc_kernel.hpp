#pragma once
#include <cstdint>
#include <limits>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "philox.hpp"
#include "search.hpp"
#include "frame.hpp"
#include "ddmc_geometry.hpp"
#include "radpy_ddmc.h"

// Discrete Diffusion Monte Carlo (Densmore et al. 2007) with frequency
// groups and a lump of the opaque groups of each cell (Wollaeger and
// van Rossum 2014).  The kernel has three parts:
// - the entry transform, which takes a packet to the comoving frame
// - the substep, which moves a packet to its next event
// - the exit transforms, which give a packet a position and a direction

namespace radpy {

// Number of the values in a row of DdmcTables.rates after the leak rates
constexpr int32_t kDdmcRatesAfterLeaks = 4;
// Lower limit of a rate [cm^-1] as a divisor
constexpr float kDdmcRateMin = 1e-30f;
// A lump packet that leaks gets a frequency in its new bin that is not
// nearer to an edge of the bin than this fraction of the bin width
constexpr double kDdmcBinMargin = 1e-5;
// Philox key of the exit transforms of a pass, as an offset from the key of
// its first substep.  A pass has fewer substeps than this number
constexpr uint64_t kDdmcExitSeedOffset = uint64_t(1) << 40;

template <class Integer>
KOKKOS_INLINE_FUNCTION Integer clamp_index(Integer value, Integer low, Integer high) {
    return value < low ? low : (value > high ? high : value);
}

// Bin of a comoving frequency in 32 bits, which is the data type of the
// packet frequency.  A frequency outside of the grid gets the nearest bin
KOKKOS_INLINE_FUNCTION int64_t ddmc_bin(const double *nu_edges, int64_t n_bins, float nu) {
    return clamp_index<int64_t>(count_below(nu_edges, 0, n_bins + 1, (double)nu) - 1, 0,
                                n_bins - 1);
}

// Column of a row of a cumulative table for a uniform random number
KOKKOS_INLINE_FUNCTION int64_t sample_cumulative_row(const double *cumulative, int64_t row_first,
                                                     int64_t n_columns, double uniform) {
    const double target = uniform * cumulative[row_first + n_columns - 1];
    return clamp_index<int64_t>(count_below(cumulative, row_first, n_columns, target), 0,
                                n_columns - 1);
}

// True for a packet that the substep moves: it is in the mesh, has time in
// the step, and has no exit kind
KOKKOS_INLINE_FUNCTION bool ddmc_is_live(float t_remaining, int32_t idx, float t_escape,
                                         int8_t exit_kind, float t_eps) {
    return (t_remaining > t_eps) && (idx >= 0) && (t_escape != t_escape)
           && (exit_kind == DDMC_EXIT_NONE);
}

// Entry into the diffusion region.  The frequency and the energy go to the
// comoving frame with the velocity of the flow at the packet position.  The
// position and the direction have no function in the region.  A packet in
// the region does not remember a line resonance
struct DdmcEntry {
    DdmcTables tables;
    TransportPackets packets;

    KOKKOS_INLINE_FUNCTION void operator()(const int64_t i) const {
        double vx, vy, vz;
        flow_velocity(tables.homologous, tables.r_0_is_zero, tables.t_expansion, tables.r_0,
                      packets.X[3 * i + 0], packets.X[3 * i + 1], packets.X[3 * i + 2], vx, vy,
                      vz);
        const double doppler = doppler_factor<double>(packets.D[3 * i + 0], packets.D[3 * i + 1],
                                                      packets.D[3 * i + 2], vx, vy, vz,
                                                      tables.c_light);
        packets.nu[i] = (float)((double)packets.nu[i] * doppler);
        packets.E[i] = packets.E[i] * doppler;
        if (packets.resonance_line != nullptr) packets.resonance_line[i] = -1;
    }
};

// One substep of one packet.  The packet waits for the time to its next
// event or for the end of the time step.  An event is one of these:
// - a leak across a face of the cell
// - a Doppler shift across the lower edge of the frequency bin
// - an effective scattering (absorption with emission in the same time step)
//
// The absorption that heats the gas is not an event: the energy of the
// packet decreases along its path.  A packet that an event puts into a
// (cell, bin) pair that is not in the diffusion region gets an exit kind and
// leaves the pass.
//
// The rate arithmetic uses 32 bits.  The energies and the tallies use 64 bits
struct DdmcSubstep {
    DdmcTables tables;
    TransportPackets packets;
    DdmcExits exits;
    int64_t n_packets;
    uint64_t seed;
    // Random numbers from the caller, with the index k * n_packets + i for
    // the stream k of the packet i, or NULL for the Philox generator
    const double *supplied_random;

    KOKKOS_INLINE_FUNCTION void operator()(const int64_t i) const {
        const int64_t n_bins = tables.n_bins;
        const int64_t n_faces = (int64_t)tables.n_faces;
        const double c_light = tables.c_light;
        const double *nu_edges = tables.nu_edges;

        // Random numbers.  The sequence of the streams is fixed
        float u_time, u_event, u_scatter_lump, u_scatter_pair, u_doppler_edge, u_in_bin,
            u_leak_bin;
        if (supplied_random != nullptr) {
            u_time = (float)supplied_random[0 * n_packets + i];
            u_event = (float)supplied_random[1 * n_packets + i];
            u_scatter_lump = (float)supplied_random[2 * n_packets + i];
            u_scatter_pair = (float)supplied_random[3 * n_packets + i];
            u_doppler_edge = (float)supplied_random[4 * n_packets + i];
            u_in_bin = (float)supplied_random[5 * n_packets + i];
            u_leak_bin = (float)supplied_random[6 * n_packets + i];
        } else {
            const uint32_t offset = (uint32_t)i * (uint32_t)DDMC_N_SUBSTEP_STREAMS;
            u_time = (float)philox_uniform(seed, offset + 0u);
            u_event = (float)philox_uniform(seed, offset + 1u);
            u_scatter_lump = (float)philox_uniform(seed, offset + 2u);
            u_scatter_pair = (float)philox_uniform(seed, offset + 3u);
            u_doppler_edge = (float)philox_uniform(seed, offset + 4u);
            u_in_bin = (float)philox_uniform(seed, offset + 5u);
            u_leak_bin = (float)philox_uniform(seed, offset + 6u);
        }

        float nu = packets.nu[i];
        double E = packets.E[i];
        int32_t idx = packets.idx[i];
        float t_remaining = packets.t_remaining[i];
        int8_t exit_kind = exits.exit_kind[i];
        int8_t exit_face = exits.exit_face[i];

        const bool is_live = ddmc_is_live(t_remaining, idx, packets.t_escape[i], exit_kind,
                                          (float)tables.t_eps);
        const int64_t cell = idx > 0 ? (int64_t)idx : 0;
        const int64_t bin = ddmc_bin(nu_edges, n_bins, nu);
        const int64_t pair = cell * n_bins + bin;
        const bool in_lump = tables.in_lump[pair] != 0;
        const bool in_region = tables.in_region[pair] != 0;
        // A live packet in a pair that is not in the region is a stray.  It
        // leaves the pass, because the pass has no rates for it
        if (is_live && !in_region) exit_kind = (int8_t)DDMC_EXIT_STRAY;
        const bool active = is_live && in_region;

        const float *rates = tables.rates + pair * (n_faces + kDdmcRatesAfterLeaks);
        float rate_leak_total = 0.0f;
        for (int64_t face = 0; face < n_faces; ++face) rate_leak_total += rates[face];
        const float rate_doppler = rates[n_faces + 0];
        const float rate_scatter = rates[n_faces + 1];
        const float alpha = rates[n_faces + 2];
        const float alpha_deposit = rates[n_faces + 3];
        const float rate_total = rate_leak_total + rate_scatter + rate_doppler;
        const float rate_total_safe = rate_total > kDdmcRateMin ? rate_total : kDdmcRateMin;

        // Time to the next event.  The substep ends at the event or at the
        // end of the time of the packet
        const float u_time_safe = u_time > 1e-30f ? u_time : 1e-30f;
        const float dt_event = (-Kokkos::log(u_time_safe)) / ((float)c_light * rate_total_safe);
        const bool has_event = active && (dt_event < t_remaining);
        float dt_substep = dt_event < t_remaining ? dt_event : t_remaining;
        dt_substep = active ? dt_substep : 0.0f;

        // The energy of the packet decreases along the path as
        // exp(-alpha_deposit s).  The path integral of the energy is
        // E * path_effective, which is the path length estimator of J_nu in
        // the comoving frame.  A lump packet has no bin, so it adds to the
        // tally of the lump of its cell
        const double path = c_light * (double)dt_substep;
        const double alpha_deposit_f64 = (double)alpha_deposit;
        const double tau_deposit = alpha_deposit_f64 * path;
        const double one_minus_exp = -Kokkos::expm1(-tau_deposit);
        const double path_effective = tau_deposit > 1e-6
                                          ? one_minus_exp / (alpha_deposit_f64 > 1e-300
                                                                 ? alpha_deposit_f64 : 1e-300)
                                          : path;
        const bool tallies_ok = active && (dt_substep > 0.0f) && (E > 0.0);
        const double E_path = tallies_ok ? E * path_effective : 0.0;
        if (E_path != 0.0) {
            if (in_lump) Kokkos::atomic_add(&tables.J_lump_tally[cell], E_path);
            else Kokkos::atomic_add(&tables.J_nu_tally[pair], E_path);
            if (tables.E_path_absorbed_tally != nullptr)
                Kokkos::atomic_add(&tables.E_path_absorbed_tally[cell], E_path * (double)alpha);
        }
        const double E_deposit = tallies_ok ? E * one_minus_exp : 0.0;
        if (E_deposit != 0.0) Kokkos::atomic_add(&tables.E_absorbed_tally[cell], E_deposit);
        E = E - E_deposit;
        t_remaining = t_remaining - dt_substep;

        // The expansion of the gas does work on the radiation that it holds,
        // so the comoving energy decreases at the rate (1 / 3) div v
        float expansion_factor = 1.0f - dt_substep * tables.expansion_rate[cell];
        expansion_factor = expansion_factor > 0.0f ? expansion_factor : 0.0f;
        E = E * (double)expansion_factor;

        // Kind of the event, with a probability in proportion to its rate.
        // The sequence is: faces, Doppler shift, effective scattering
        int64_t leak_face = -1;
        bool is_doppler = false;
        if (has_event) {
            float probability_before = 0.0f;
            for (int64_t face = 0; face < n_faces; ++face) {
                const float probability_through = probability_before
                                                  + rates[face] / rate_total_safe;
                if (leak_face < 0 && u_event >= probability_before
                    && u_event < probability_through)
                    leak_face = face;
                probability_before = probability_through;
            }
            is_doppler = (leak_face < 0) && (u_event >= probability_before)
                         && (u_event < probability_before + rate_doppler / rate_total_safe);
        }
        // Rounding in 32 bits can put the random number above the sum of the
        // probabilities.  The packet then has no event, if it has no rate for
        // an effective scattering
        const bool is_scatter = has_event && (leak_face < 0) && (!is_doppler)
                                && (rate_scatter > 0.0f);

        if (leak_face >= 0) {
            // A lump packet gets its bin at this time, from the distribution
            // of the lump for the face.  The test of the destination pair
            // must use this bin: the packet had no bin in the lump
            int64_t leak_bin = bin;
            if (in_lump) {
                leak_bin = sample_cumulative_row(tables.lump_leak_cumulative,
                                                 (cell * n_faces + leak_face) * n_bins, n_bins,
                                                 (double)u_leak_bin);
                const double nu_low = nu_edges[leak_bin];
                const double nu_high = nu_edges[leak_bin + 1];
                const double position_in_bin = kDdmcBinMargin
                                               + (double)u_in_bin * (1.0 - 2.0 * kDdmcBinMargin);
                nu = (float)(nu_low + position_in_bin * (nu_high - nu_low));
            }
            const int32_t neighbor = tables.neighbor[cell * n_faces + leak_face];
            if (neighbor >= 0) {
                idx = neighbor;
                if (tables.in_region[(int64_t)neighbor * n_bins + leak_bin] == 0) {
                    exit_kind = (int8_t)DDMC_EXIT_FACE;
                    exit_face = (int8_t)leak_face;
                }
            } else {
                // A border of the mesh.  A border that reflects has no leak
                // rate.  The exit transform of an escape needs the cell, so
                // the packet keeps its cell until that transform
                const int32_t condition = tables.border_condition[cell * n_faces + leak_face];
                if (condition == TRANSPORT_BORDER_OPEN) {
                    exit_kind = (int8_t)DDMC_EXIT_ESCAPE;
                    exit_face = (int8_t)leak_face;
                } else if (condition == TRANSPORT_BORDER_ABSORB) {
                    exit_kind = (int8_t)DDMC_EXIT_ABSORBED;
                    exit_face = (int8_t)leak_face;
                    idx = -1;
                    t_remaining = 0.0f;
                    Kokkos::atomic_add(&tables.E_border_tally[leak_face], E);
                }
            }
        }

        if (is_doppler) {
            // The packet goes to a frequency immediately below the lower edge
            // of its bin.  A lump packet first gets the edge from the
            // distribution of the edges at which the lump ends.  The step
            // below the edge is 1e-3 of the relative width of the bin below,
            // and not less than 3e-7: a smaller step is lost in 32 bits
            int64_t edge_bin = bin;
            if (in_lump)
                edge_bin = sample_cumulative_row(tables.lump_doppler_cumulative, cell * n_bins,
                                                 n_bins, (double)u_doppler_edge);
            // The first bin has no bin below it, so the packet stays in it
            const int64_t edge = edge_bin < 1 ? 1 : edge_bin;
            const double nu_edge = nu_edges[edge];
            const double relative_width = (nu_edge - nu_edges[edge - 1]) / nu_edge;
            const double relative_step = 1e-3 * relative_width > 3e-7 ? 1e-3 * relative_width
                                                                      : 3e-7;
            nu = (float)(nu_edge * (1.0 - relative_step));
        }

        if (is_scatter) {
            int64_t new_bin;
            if (in_lump) {
                // The lump is one group, so the packet leaves the lump: its
                // new bin is a bin that is not in the lump
                new_bin = sample_cumulative_row(tables.lump_scatter_cumulative, cell * n_bins,
                                                n_bins, (double)u_scatter_lump);
            } else {
                // The emission distribution of the cell without the bin of the
                // packet.  The rate of the effective scattering does not
                // include the emission into that bin
                const double cumulative_through = tables.emission_cumulative[pair];
                const double cumulative_before = bin > 0 ? tables.emission_cumulative[pair - 1]
                                                         : 0.0;
                double weight_own = cumulative_through - cumulative_before;
                weight_own = weight_own > 0.0 ? weight_own : 0.0;
                double total_other = tables.emission_cumulative[cell * n_bins + n_bins - 1]
                                     - weight_own;
                total_other = total_other > 0.0 ? total_other : 0.0;
                const double target_other = (double)u_scatter_pair * total_other;
                const double target = target_other < cumulative_before
                                          ? target_other : target_other + weight_own;
                new_bin = clamp_index<int64_t>(
                    count_below(tables.emission_cumulative, cell * n_bins, n_bins, target), 0,
                    n_bins - 1);
            }
            const double nu_low = nu_edges[new_bin];
            const double nu_high = nu_edges[new_bin + 1];
            nu = (float)(nu_low + (double)u_in_bin * (nu_high - nu_low));
        }

        // A Doppler shift or an effective scattering into a pair that is not
        // in the region ends the pass for the packet
        if (is_doppler || is_scatter) {
            const int64_t bin_after = ddmc_bin(nu_edges, n_bins, nu);
            if (tables.in_region[cell * n_bins + bin_after] == 0)
                exit_kind = (int8_t)(is_doppler ? DDMC_EXIT_DOPPLER : DDMC_EXIT_SCATTER);
        }

        packets.nu[i] = nu;
        packets.E[i] = E;
        packets.idx[i] = idx;
        packets.t_remaining[i] = t_remaining;
        exits.exit_kind[i] = exit_kind;
        exits.exit_face[i] = exit_face;
    }
};

// The transforms at the end of a pass (see ddmc_exit in radpy_ddmc.h).  A
// packet in the region has only a cell, a comoving frequency, and a comoving
// energy.  Each transform makes a position and a direction, and then the
// frequency and the energy in the lab frame at that position.  All
// transforms use the geometry at the start of the time step
struct DdmcExit {
    DdmcTables tables;
    TransportPackets packets;
    DdmcExits exits;
    int64_t n_packets;
    double dt;
    double t_start;
    uint64_t seed;
    const double *supplied_random;

    KOKKOS_INLINE_FUNCTION void operator()(const int64_t i) const {
        const int32_t idx = packets.idx[i];
        // A packet that a border absorbed has no transform
        if (idx < 0) return;
        const int64_t cell = (int64_t)idx;
        const int8_t exit_kind = exits.exit_kind[i];
        const int32_t exit_face = (int32_t)exits.exit_face[i];
        const double c_light = tables.c_light;

        double u_position_0, u_position_1, u_position_2, u_direction_cos, u_direction_azimuth,
            u_in_bin, u_tau;
        if (supplied_random != nullptr) {
            u_position_0 = supplied_random[0 * n_packets + i];
            u_position_1 = supplied_random[1 * n_packets + i];
            u_position_2 = supplied_random[2 * n_packets + i];
            u_direction_cos = supplied_random[3 * n_packets + i];
            u_direction_azimuth = supplied_random[4 * n_packets + i];
            u_in_bin = supplied_random[5 * n_packets + i];
            u_tau = supplied_random[6 * n_packets + i];
        } else {
            const uint32_t offset = (uint32_t)i * (uint32_t)DDMC_N_EXIT_STREAMS;
            u_position_0 = philox_uniform(seed, offset + 0u);
            u_position_1 = philox_uniform(seed, offset + 1u);
            u_position_2 = philox_uniform(seed, offset + 2u);
            u_direction_cos = philox_uniform(seed, offset + 3u);
            u_direction_azimuth = philox_uniform(seed, offset + 4u);
            u_in_bin = philox_uniform(seed, offset + 5u);
            u_tau = philox_uniform(seed, offset + 6u);
        }

        const bool is_census = exit_kind == DDMC_EXIT_NONE;
        const bool is_escape = exit_kind == DDMC_EXIT_ESCAPE;
        const bool is_face = exit_kind == DDMC_EXIT_FACE;

        // Position, and direction in the comoving frame
        double Xx, Xy, Xz, D_cmf_x, D_cmf_y, D_cmf_z;
        if (is_face || is_escape) {
            // A packet that leaked into a neighbor cell is in that cell, at
            // the face that the two cells share: the face of the neighbor
            // with the opposite number.  It moves into the cell.  A packet
            // that escapes is on the border and moves out of the mesh.  The
            // radiation that leaves a diffusion region across a face has the
            // cosine law distribution about the normal of the face
            double normal_x, normal_y, normal_z;
            ddmc_face_position(tables, cell, is_face ? (exit_face ^ 1) : exit_face, is_face,
                               u_position_0, u_position_1, u_position_2, Xx, Xy, Xz, normal_x,
                               normal_y, normal_z);
            const double travel_sign = is_face ? -1.0 : 1.0;
            rotate_direction<double>(travel_sign * normal_x, travel_sign * normal_y,
                                     travel_sign * normal_z, Kokkos::sqrt(u_direction_cos),
                                     kTwoPi * u_direction_azimuth, D_cmf_x, D_cmf_y, D_cmf_z);
        } else {
            ddmc_cell_position(tables, cell, u_position_0, u_position_1, u_position_2, Xx, Xy,
                               Xz);
            isotropic_unit_vector(u_direction_cos, u_direction_azimuth, D_cmf_x, D_cmf_y,
                                  D_cmf_z);
        }

        // Comoving frequency.  A packet that leaves the region gets a
        // frequency in its bin, because the frequency of a packet in the
        // region is only the label of its bin.  A census packet keeps its
        // frequency, so its bin is the same at the entry of the next step
        double nu_cmf = (double)packets.nu[i];
        if (!is_census) {
            const int64_t bin = ddmc_bin(tables.nu_edges, tables.n_bins, packets.nu[i]);
            nu_cmf = tables.nu_edges[bin]
                     + u_in_bin * (tables.nu_edges[bin + 1] - tables.nu_edges[bin]);
        }

        // Lab frame.  The transform to the lab frame is the boost with the
        // opposite velocity, and the energy transforms as the frequency
        double vx, vy, vz;
        flow_velocity(tables.homologous, tables.r_0_is_zero, tables.t_expansion, tables.r_0, Xx,
                      Xy, Xz, vx, vy, vz);
        double nu_lab, Dx, Dy, Dz;
        boost<double>(nu_cmf, D_cmf_x, D_cmf_y, D_cmf_z, -vx, -vy, -vz, c_light, nu_lab, Dx, Dy,
                      Dz);
        double doppler = doppler_factor<double>(Dx, Dy, Dz, vx, vy, vz, c_light);
        doppler = doppler > 1e-30 ? doppler : 1e-30;
        const double E_lab = packets.E[i] / doppler;

        if (is_escape) {
            // Observer time: an observer at a large distance in the direction
            // D receives a packet that escaped at the position X at the time
            // t - X.D / c, relative to a packet from the origin
            const double t_in_step = dt - (double)packets.t_remaining[i];
            const double delay = -dot3(Xx, Xy, Xz, Dx, Dy, Dz) / c_light;
            packets.t_escape[i] = (float)(t_start + t_in_step + delay);
            packets.idx[i] = -2;
        }
        if (is_census) {
            packets.t_remaining[i] = 0.0f;
            if (tables.census_moves) {
                // The mesh moves after the transport step, and a packet in the
                // region moves with the gas.  The census thus puts the packet
                // at the position that its point of the flow has at the end of
                // the step: r - r_0 increases by the factor (t + dt) / t.  The
                // velocity of the flow at that position and time is the
                // velocity that the transform to the lab frame used
                const double time_ratio = (tables.t_expansion + dt) / tables.t_expansion;
                double radius = Kokkos::sqrt(dot3(Xx, Xy, Xz, Xx, Xy, Xz));
                radius = radius > 1e-30 ? radius : 1e-30;
                const double position_factor = ((radius - tables.r_0) * time_ratio + tables.r_0)
                                               / radius;
                Xx = Xx * position_factor;
                Xy = Xy * position_factor;
                Xz = Xz * position_factor;
            }
        } else {
            const float u_tau_f32 = (float)u_tau;
            const float u_tau_min = std::numeric_limits<float>::min();
            packets.tau_remaining[i] = -Kokkos::log(u_tau_f32 > u_tau_min ? u_tau_f32
                                                                          : u_tau_min);
        }

        packets.X[3 * i + 0] = Xx;
        packets.X[3 * i + 1] = Xy;
        packets.X[3 * i + 2] = Xz;
        packets.D[3 * i + 0] = Dx;
        packets.D[3 * i + 1] = Dy;
        packets.D[3 * i + 2] = Dz;
        packets.nu[i] = (float)nu_lab;
        packets.E[i] = E_lab;
    }
};

} // namespace radpy
