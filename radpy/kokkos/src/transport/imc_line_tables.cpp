#include <cstdint>
#include <stdexcept>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "segments.hpp"
#include "imc_lines.hpp"
#include "radpy_imc.h"

// The line tables of a transport step:
// - the opacity without the resonances
// - the resonances of each cell
// - the weight sums of the line selections

namespace radpy {

// Sums of one (cell, bin) pair across the lines that are not resonances, and
// the number of the resonances
struct BinLineSums {
    double absorption;
    double scattering;
    int64_t n_resonances;
    KOKKOS_INLINE_FUNCTION BinLineSums() : absorption(0.0), scattering(0.0), n_resonances(0) {}
    KOKKOS_INLINE_FUNCTION BinLineSums &operator+=(const BinLineSums &other) {
        absorption += other.absorption;
        scattering += other.scattering;
        n_resonances += other.n_resonances;
        return *this;
    }
};

} // namespace radpy

namespace Kokkos {
template <>
struct reduction_identity<radpy::BinLineSums> {
    KOKKOS_FORCEINLINE_FUNCTION static radpy::BinLineSums sum() { return radpy::BinLineSums(); }
};
} // namespace Kokkos

namespace radpy {

// Sobolev optical depth of the line l in the cell c, and 1 - exp(-tau)
KOKKOS_INLINE_FUNCTION float cell_line_depth(const ImcLineArgs &args, int64_t c, int64_t l,
                                             float &one_minus_exp) {
    const float *level_density = args.level_density + c * args.n_levels;
    return line_depth(level_density[args.line_lower_level[l]],
                      level_density[args.line_upper_level[l]], args.line_weight_ratio[l],
                      args.line_kappa[l], (float)(args.c_light * args.t_expansion),
                      one_minus_exp);
}

// A line with this optical depth is a resonance.  All tables use this one
// comparison in 32 bits, so a line is a resonance in all tables or in none
KOKKOS_INLINE_FUNCTION bool is_resonance(const ImcLineArgs &args, float tau) {
    return tau >= (float)args.resonance_tau_min;
}

// One (cell, line) term of the bin sums
KOKKOS_INLINE_FUNCTION void bin_line_term(const ImcLineArgs &args, int64_t c, int64_t l,
                                          BinLineSums &update) {
    float one_minus_exp;
    const float tau = cell_line_depth(args, c, l, one_minus_exp);
    if (is_resonance(args, tau)) {
        update.n_resonances += 1;
        return;
    }
    const double term = (double)one_minus_exp * args.line_nu[l];
    const double epsilon = args.line_epsilon[c * args.n_upper + args.line_upper[l]];
    update.absorption += term * epsilon;
    update.scattering += term * (1.0 - epsilon);
}

// The opacity for the transport is the opacity of all processes other than
// the lines, plus the expansion opacity (Eastman and Pinto 1993, eq. 3.4) of
// the lines that are not resonances
KOKKOS_INLINE_FUNCTION void bin_line_store(const ImcLineArgs &args, int64_t pair,
                                           const BinLineSums &total) {
    const int64_t b = pair % args.n_bins;
    const double normalization = (args.c_light * args.t_expansion)
                                 * (args.nu_edges[b + 1] - args.nu_edges[b]);
    const double other_abs = args.alpha_abs[pair] - args.alpha_abs_line[pair];
    const double other_scat = args.alpha_scat[pair] - args.alpha_scat_line[pair];
    args.alpha_abs_transport[pair] = (other_abs > 0.0 ? other_abs : 0.0)
                                     + total.absorption / normalization;
    args.alpha_scat_transport[pair] = (other_scat > 0.0 ? other_scat : 0.0)
                                      + total.scattering / normalization;
    args.resonance_count[pair] = total.n_resonances;
}

static void transport_opacity(const ExecSpace &exec, const ImcLineArgs &arguments) {
    const ImcLineArgs args = arguments;
    const int64_t n_pairs = args.n_cells * args.n_bins;
    if (args.n_lines > kWideSegment * args.n_bins) {
        Kokkos::parallel_for(
            "radpy_line_opacity_wide", TeamPolicy(exec, n_pairs, Kokkos::AUTO),
            KOKKOS_LAMBDA(const TeamMember &team) {
                const int64_t pair = team.league_rank();
                const int64_t c = pair / args.n_bins;
                const int64_t b = pair % args.n_bins;
                BinLineSums total;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, args.bin_line_start[b],
                                            args.bin_line_start[b + 1]),
                    [&](const int64_t l, BinLineSums &update) {
                        bin_line_term(args, c, l, update);
                    },
                    total);
                if (team.team_rank() == 0) bin_line_store(args, pair, total);
            });
        return;
    }
    Kokkos::parallel_for(
        "radpy_line_opacity", segment_policy(exec, n_pairs),
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t pair_first = team.league_rank() * kSegmentsPerTeam;
            const int64_t pair_last = pair_first + kSegmentsPerTeam < n_pairs
                                          ? pair_first + kSegmentsPerTeam : n_pairs;
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, pair_first, pair_last), [&](const int64_t pair) {
                    const int64_t c = pair / args.n_bins;
                    const int64_t b = pair % args.n_bins;
                    BinLineSums total;
                    Kokkos::parallel_reduce(
                        Kokkos::ThreadVectorRange(team, args.bin_line_start[b],
                                                  args.bin_line_start[b + 1]),
                        [&](const int64_t l, BinLineSums &update) {
                            bin_line_term(args, c, l, update);
                        },
                        total);
                    Kokkos::single(Kokkos::PerThread(team),
                                   [&]() { bin_line_store(args, pair, total); });
                });
        });
}

// Each (cell, bin) pair that has resonances gets one team.  A scan across
// the lines of the bin gives each resonance its position after the first
// resonance of the pair, so the resonances keep the sequence of the lines
static void fill_resonances(const ExecSpace &exec, const ImcLineArgs &arguments,
                            const ImcLineResonances &resonance_table) {
    const ImcLineArgs args = arguments;
    const ImcLineResonances resonances = resonance_table;
    const int64_t n_pairs = args.n_cells * args.n_bins;
    Kokkos::parallel_for(
        "radpy_line_resonances", TeamPolicy(exec, n_pairs, kSegmentLanes),
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t pair = team.league_rank();
            if (args.resonance_count[pair] == 0) return;
            const int64_t c = pair / args.n_bins;
            const int64_t b = pair % args.n_bins;
            const int64_t pair_first = resonances.bin_resonance_start[pair];
            const double c_t = args.c_light * args.t_expansion;
            Kokkos::parallel_scan(
                Kokkos::TeamThreadRange(team, args.bin_line_start[b],
                                        args.bin_line_start[b + 1]),
                [&](const int64_t l, int64_t &n_before, const bool is_final) {
                    float one_minus_exp;
                    const float tau = cell_line_depth(args, c, l, one_minus_exp);
                    const bool resonance = is_resonance(args, tau);
                    if (is_final && resonance) {
                        const int64_t entry = pair_first + n_before;
                        const double nu = args.line_nu[l];
                        resonances.nu[entry] = nu;
                        // The kernel divides chi by the frequency drift
                        // along the path of a packet, which is nu / (c t)
                        // for a homologous flow to the first order in v / c
                        resonances.chi[entry] = (float)(((double)tau * nu) / c_t);
                        resonances.epsilon[entry] =
                            (float)args.line_epsilon[c * args.n_upper + args.line_upper[l]];
                        resonances.line[entry] = (int32_t)l;
                    }
                    n_before += resonance ? 1 : 0;
                });
        });
}

// Weight of one item of a line selection in the cell c.  These are the
// weights that the kernel computes for the items of one block
KOKKOS_INLINE_FUNCTION float selection_item_weight(const ImcLineArgs &args, int32_t kind,
                                                   int64_t c, int64_t item) {
    float one_minus_exp;
    if (kind == IMC_LINE_EMISSION) {
        const float *level_density = args.level_density + c * args.n_levels;
        const float tau = line_depth(
            level_density[args.branch_lower_level[item]],
            level_density[args.branch_upper_level[item]], args.branch_weight_ratio[item],
            args.branch_kappa[item], (float)(args.c_light * args.t_expansion), one_minus_exp);
        return args.branch_A_nu[item] * line_escape_probability(tau, one_minus_exp);
    }
    const float tau = cell_line_depth(args, c, item, one_minus_exp);
    if (is_resonance(args, tau)) return 0.0f;
    return (one_minus_exp * args.line_nu_f32[item])
           * args.line_scatter_fraction[c * args.n_upper + args.line_upper[item]];
}

// The sums of the item weights for each block and each super-block.  Each
// (cell, super-block) pair gets one vector range, which sums the items of
// one block at a time
static void selection_weights(const ExecSpace &exec, const ImcLineArgs &arguments,
                              const ImcLineSelection &selection_table, int32_t kind) {
    const ImcLineArgs args = arguments;
    const ImcLineSelection selection = selection_table;
    const int64_t n_pairs = args.n_cells * selection.n_super;
    Kokkos::parallel_for(
        "radpy_line_selection_weights", segment_policy(exec, n_pairs),
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t pair_first = team.league_rank() * kSegmentsPerTeam;
            const int64_t pair_last = pair_first + kSegmentsPerTeam < n_pairs
                                          ? pair_first + kSegmentsPerTeam : n_pairs;
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, pair_first, pair_last), [&](const int64_t pair) {
                    const int64_t c = pair / selection.n_super;
                    const int64_t super = pair % selection.n_super;
                    double super_total = 0.0;
                    for (int64_t block = selection.super_start[super];
                         block < selection.super_start[super + 1]; ++block) {
                        double block_total = 0.0;
                        Kokkos::parallel_reduce(
                            Kokkos::ThreadVectorRange(team, selection.block_start[block],
                                                      selection.block_start[block + 1]),
                            [&](const int64_t item, double &update) {
                                update += (double)selection_item_weight(args, kind, c, item);
                            },
                            block_total);
                        Kokkos::single(Kokkos::PerThread(team), [&]() {
                            selection.block_weight[c * selection.n_blocks + block] =
                                (float)block_total;
                        });
                        super_total += block_total;
                    }
                    Kokkos::single(Kokkos::PerThread(team),
                                   [&]() { selection.super_weight[pair] = (float)super_total; });
                });
        });
}

} // namespace radpy

extern "C" {

int imc_line_transport_opacity(const ImcLineArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        if (arguments->n_cells * arguments->n_bins > 0)
            radpy::transport_opacity(radpy::exec_for(stream), *arguments);
        return 0;
    });
}

int imc_line_resonances(const ImcLineArgs *arguments, const ImcLineResonances *resonances,
                        void *stream) {
    return radpy::guarded(-1, [&]() {
        if (arguments->resonance_count == nullptr)
            throw std::runtime_error("imc_line_resonances: resonance_count is missing");
        if (arguments->n_cells * arguments->n_bins > 0)
            radpy::fill_resonances(radpy::exec_for(stream), *arguments, *resonances);
        return 0;
    });
}

int imc_line_selection_weights(const ImcLineArgs *arguments, const ImcLineSelection *selection,
                               int32_t kind, void *stream) {
    return radpy::guarded(-1, [&]() {
        if (kind != IMC_LINE_SCATTERING && kind != IMC_LINE_EMISSION)
            throw std::runtime_error("imc_line_selection_weights: the kind has no definition");
        if (arguments->n_cells * selection->n_super > 0)
            radpy::selection_weights(radpy::exec_for(stream), *arguments, *selection, kind);
        return 0;
    });
}

} // extern "C"
