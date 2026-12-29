#include <cstdint>
#include <stdexcept>
#include <Kokkos_Core.hpp>
#include "collision_strength.hpp"
#include "exec_space.hpp"
#include "segments.hpp"
#include "radpy_opacity.h"

namespace radpy {

// A pair of sums.  The bin sum holds the absorption part and the scattering
// part.  The upper-level sum holds the collision rate and the escape rate
struct PairSum {
    double first;
    double second;
    KOKKOS_INLINE_FUNCTION PairSum() : first(0.0), second(0.0) {}
    KOKKOS_INLINE_FUNCTION PairSum &operator+=(const PairSum &other) {
        first += other.first;
        second += other.second;
        return *this;
    }
};

} // namespace radpy

namespace Kokkos {
template <>
struct reduction_identity<radpy::PairSum> {
    KOKKOS_FORCEINLINE_FUNCTION static radpy::PairSum sum() { return radpy::PairSum(); }
};
} // namespace Kokkos

namespace radpy {

// Sobolev optical depth (not less than zero), and 1 - exp(-tau) with tau
// limited to 700
struct LineDepth {
    double tau;
    double one_minus_exp;
};

// Number density of the lower level of the line
KOKKOS_INLINE_FUNCTION double lower_level_density(const OpacitySobolevArgs &args, int64_t c,
                                                  int64_t l) {
    const int64_t element = args.line_element[l];
    double n_lower = args.n_element[c * args.n_elements + element];
    n_lower *= args.ion_fraction[(c * args.n_elements + element) * args.n_stages
                                 + args.line_stage[l]];
    n_lower *= args.level_population[c * args.n_levels + args.line_lower_level[l]];
    return n_lower;
}

// Correction of the line absorption for stimulated emission, from the
// populations of the two levels: 1 - (n_upper g_lower) / (n_lower g_upper).
// The two levels are in one ion, so the fractions of the ion give the ratio.
// The correction is 1 - exp(-h nu / kT) for a Boltzmann distribution, and
// zero for a line with an inverted population
KOKKOS_INLINE_FUNCTION double stimulated_correction(const OpacitySobolevArgs &args, int64_t c,
                                                    int64_t l) {
    const double *level_population = args.level_population + c * args.n_levels;
    const double lower_population = level_population[args.line_lower_level[l]];
    if (!(lower_population > 0.0)) return 0.0;
    const int64_t upper = args.line_upper[l];
    const double correction =
        1.0 - (level_population[args.upper_level[upper]] * args.line_lower_weight[l])
                  / (lower_population * args.upper_weight[upper]);
    return correction < 0.0 ? 0.0 : correction;
}

// tau = (n_lower - n_upper g_lower / g_upper) * cross_section * c * t / nu
// (Sobolev 1960, for a homologous flow)
KOKKOS_INLINE_FUNCTION LineDepth line_depth(const OpacitySobolevArgs &args, int64_t c,
                                            int64_t l) {
    const double nu = args.line_nu[l];
    double tau = lower_level_density(args, c, l);
    LineDepth depth;
    tau *= stimulated_correction(args, c, l);
    tau *= args.line_cross_section[l] * ((args.c_light * args.t_expansion) / nu);
    const double tau_limited = tau < 0.0 ? 0.0 : (tau > 700.0 ? 700.0 : tau);
    depth.one_minus_exp = 1.0 - Kokkos::exp(-tau_limited);
    depth.tau = tau < 0.0 ? 0.0 : tau;
    return depth;
}

// Escape probability (1 - exp(-tau)) / tau
KOKKOS_INLINE_FUNCTION double escape_probability(const LineDepth &depth) {
    return depth.tau > 1e-6 ? depth.one_minus_exp / (depth.tau < 1e-300 ? 1e-300 : depth.tau)
                            : 1.0 - 0.5 * depth.tau;
}

// Rate of collisional deexcitation C_ul, times 1 - exp(-h nu / kT).  The
// effective collision strength comes from the table of the line, or from the
// formula of van Regemorter (1962, his eq. 16) for a line that has no table.
//
// The factor 1 - exp(-h nu / kT) is not a population ratio.  It comes from
// the detailed balance of the collisions with thermal electrons,
// C_lu = C_ul (g_u / g_l) exp(-h nu / kT): with it, C_ul / A_ul is the
// thermal part of the source function of a two-level atom (Mihalas 1978,
// chapter 11).  It thus uses the gas temperature for all populations
KOKKOS_INLINE_FUNCTION double collision_rate(const OpacitySobolevArgs &args, int64_t c,
                                             int64_t l) {
    const double nu = args.line_nu[l];
    const double T_gas = args.T_gas[c];
    const double h_nu_over_kT = ((args.h_planck / args.kB) * nu) / T_gas;
    const double oscillator_strength = args.line_cross_section[l]
                                       * args.oscillator_per_cross_section;
    double strength = (args.bethe_coefficient
                       * regemorter_gaunt(args, h_nu_over_kT, args.line_stage[l] == 0))
                      * ((oscillator_strength * args.line_lower_weight[l])
                         * (args.Ry / (args.h_planck * nu)));
    strength = strength < args.collision_strength_floor ? args.collision_strength_floor : strength;
    const int64_t row = args.line_collision_row[l];
    if (row >= 0) {
        const double log10_T = Kokkos::log10(T_gas < 1.0 ? 1.0 : T_gas);
        const int64_t node = interpolation_node(args.collision_log10_T, args.n_collision_T,
                                                log10_T);
        const double log10_T_low = args.collision_log10_T[node - 1];
        double weight = (log10_T - log10_T_low) / (args.collision_log10_T[node] - log10_T_low);
        weight = weight < 0.0 ? 0.0 : (weight > 1.0 ? 1.0 : weight);
        const double *table = args.collision_strength + row * args.n_collision_T;
        strength = table[node - 1] * (1.0 - weight) + table[node] * weight;
    }
    const double thermal_factor = 1.0 - Kokkos::exp(-h_nu_over_kT);
    return (((args.collision_rate_coefficient * strength) * thermal_factor) * args.n_e[c])
           / (args.upper_weight[args.line_upper[l]] * Kokkos::sqrt(T_gas));
}

// Fraction of the line interactions that are absorption
KOKKOS_INLINE_FUNCTION double line_epsilon(const OpacitySobolevArgs &args, int64_t c, int64_t l) {
    if (args.epsilon_mode == 2)
        return args.deexcitation_probability[c * args.n_upper + args.line_upper[l]];
    if (args.epsilon_mode == 1) return args.epsilon_constant;
    return 1.0;
}

// One (cell, line) term of the sums of the deexcitation probability
KOKKOS_INLINE_FUNCTION void deexcitation_term(const OpacitySobolevArgs &args, int64_t c, int64_t l,
                                              PairSum &update) {
    const LineDepth depth = line_depth(args, c, l);
    update.first += collision_rate(args, c, l);
    update.second += escape_probability(depth) * args.line_A[l];
}

KOKKOS_INLINE_FUNCTION void deexcitation_store(const OpacitySobolevArgs &args, int64_t i,
                                               const PairSum &total) {
    const double denominator = total.first + total.second;
    args.deexcitation_probability[i] = total.first / (denominator < 1e-300 ? 1e-300 : denominator);
}

// For each (cell, upper level u), the probability that a collision
// deexcites the level before a photon escapes:
//     sum_l C_ul / (sum_l C_ul + sum_l beta_ul A_ul)
// The sums are across the lines with the upper level u
static void deexcitation_probability(const ExecSpace &exec, const OpacitySobolevArgs &arguments) {
    const OpacitySobolevArgs args = arguments;
    const int64_t n_pairs = args.n_cells * args.n_upper;
    if (args.n_lines < kNarrowSegment * args.n_upper) {
        Kokkos::parallel_for(
            "radpy_sobolev_deexcitation_narrow", RangePolicy(exec, 0, n_pairs),
            KOKKOS_LAMBDA(const int64_t i) {
                const int64_t c = i / args.n_upper;
                const int64_t u = i % args.n_upper;
                PairSum total;
                for (int64_t j = args.upper_line_start[u]; j < args.upper_line_start[u + 1]; ++j)
                    deexcitation_term(args, c, args.upper_lines[j], total);
                deexcitation_store(args, i, total);
            });
        return;
    }
    Kokkos::parallel_for(
        "radpy_sobolev_deexcitation", segment_policy(exec, n_pairs),
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t pair_first = team.league_rank() * kSegmentsPerTeam;
            const int64_t pair_last = pair_first + kSegmentsPerTeam < n_pairs
                                          ? pair_first + kSegmentsPerTeam : n_pairs;
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, pair_first, pair_last), [&](const int64_t i) {
                    const int64_t c = i / args.n_upper;
                    const int64_t u = i % args.n_upper;
                    PairSum total;
                    Kokkos::parallel_reduce(
                        Kokkos::ThreadVectorRange(team, args.upper_line_start[u],
                                                  args.upper_line_start[u + 1]),
                        [&](const int64_t j, PairSum &update) {
                            deexcitation_term(args, c, args.upper_lines[j], update);
                        },
                        total);
                    Kokkos::single(Kokkos::PerThread(team),
                                   [&]() { deexcitation_store(args, i, total); });
                });
        });
}

// One (cell, line) term of the bin sum: (1 - exp(-tau)) * nu, divided into
// the absorption part and the scattering part
KOKKOS_INLINE_FUNCTION void bin_term(const OpacitySobolevArgs &args, int64_t c, int64_t l,
                                     PairSum &update) {
    const LineDepth depth = line_depth(args, c, l);
    const double term = depth.one_minus_exp * args.line_nu[l];
    double absorption = term;
    double scattering = 0.0;
    if (args.epsilon_mode != 0) {
        const double epsilon = line_epsilon(args, c, l);
        absorption = term * epsilon;
        scattering = term * (1.0 - epsilon);
    }
    update.first += absorption;
    update.second += scattering;
}

// The expansion opacity of the bin is the sum divided by c * t * dnu
// (Eastman and Pinto 1993, eq. 3.4)
KOKKOS_INLINE_FUNCTION void bin_store(const OpacitySobolevArgs &args, int64_t pair,
                                      const PairSum &total) {
    const double normalization = (args.c_light * args.t_expansion) * args.dnu[pair % args.n_bins];
    args.alpha_abs[pair] = total.first / normalization;
    args.alpha_scat[pair] = total.second / normalization;
}

// The (cell, bin) sums of the Sobolev opacity
static void bin_sums(const ExecSpace &exec, const OpacitySobolevArgs &arguments) {
    const OpacitySobolevArgs args = arguments;
    const int64_t n_pairs = args.n_cells * args.n_bins;
    if (args.n_lines > kWideSegment * args.n_bins) {
        Kokkos::parallel_for(
            "radpy_sobolev_bins_wide", TeamPolicy(exec, n_pairs, Kokkos::AUTO),
            KOKKOS_LAMBDA(const TeamMember &team) {
                const int64_t pair = team.league_rank();
                const int64_t c = pair / args.n_bins;
                const int64_t b = pair % args.n_bins;
                PairSum total;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, args.bin_line_start[b],
                                            args.bin_line_start[b + 1]),
                    [&](const int64_t l, PairSum &update) {
                        bin_term(args, c, l, update);
                    },
                    total);
                if (team.team_rank() == 0) bin_store(args, pair, total);
            });
        return;
    }
    Kokkos::parallel_for(
        "radpy_sobolev_bins", segment_policy(exec, n_pairs),
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t pair_first = team.league_rank() * kSegmentsPerTeam;
            const int64_t pair_last = pair_first + kSegmentsPerTeam < n_pairs
                                          ? pair_first + kSegmentsPerTeam : n_pairs;
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, pair_first, pair_last), [&](const int64_t pair) {
                    const int64_t c = pair / args.n_bins;
                    const int64_t b = pair % args.n_bins;
                    PairSum total;
                    Kokkos::parallel_reduce(
                        Kokkos::ThreadVectorRange(team, args.bin_line_start[b],
                                                  args.bin_line_start[b + 1]),
                        [&](const int64_t l, PairSum &update) {
                            bin_term(args, c, l, update);
                        },
                        total);
                    Kokkos::single(Kokkos::PerThread(team),
                                   [&]() { bin_store(args, pair, total); });
                });
        });
}

} // namespace radpy

extern "C" {

int opacity_sobolev(const OpacitySobolevArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        radpy::ExecSpace &exec = radpy::exec_for(stream);
        if (arguments->epsilon_mode == 2) {
            if (arguments->deexcitation_probability == nullptr)
                throw std::runtime_error("opacity_sobolev: deexcitation_probability is missing");
            if (arguments->n_upper > 0) radpy::deexcitation_probability(exec, *arguments);
        }
        if (arguments->n_cells * arguments->n_bins > 0) radpy::bin_sums(exec, *arguments);
        return 0;
    });
}

} // extern "C"
