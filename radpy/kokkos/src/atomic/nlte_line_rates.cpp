#include <cstdint>
#include <Kokkos_Core.hpp>
#include "collision_strength.hpp"
#include "exec_space.hpp"
#include "radpy_nlte.h"

namespace radpy {

// One thread does kCellsPerThread cells for kLinesPerThread consecutive
// lines.  The thread reads the constants of a line one time for all of its
// cells.  A small number of lines keeps the work of one thread short, so the
// device has many threads to run at the same time
static constexpr int kCellsPerThread = 8;
static constexpr int64_t kLinesPerThread = 4;

// Rates of one line in one cell.  The last three values are the terms of the
// linear expansion of the escape probability (radpy_nlte.h)
struct LineRates {
    double excitation = 0.0;
    double deexcitation = 0.0;
    double excitation_slope = 0.0;
    double deexcitation_slope = 0.0;
    double source_to_lower = 0.0;
};

// Sums of the lines that have the same excitation entry
struct EntrySums {
    double excitation = 0.0;
    double deexcitation = 0.0;
    double source_to_lower = 0.0;
};

// Adds the sums of the cell c to the entries of the line l
KOKKOS_INLINE_FUNCTION void add_entry_sums(const NlteLineArgs &args, int64_t c, int64_t l,
                                           const EntrySums &sums) {
    double *cell_rate = args.rate + c * args.n_entries;
    Kokkos::atomic_add(cell_rate + args.entry_excitation[l], sums.excitation);
    Kokkos::atomic_add(cell_rate + args.entry_deexcitation[l], sums.deexcitation);
    if (args.source != nullptr && sums.source_to_lower != 0.0) {
        double *cell_source = args.source + c * args.n_states;
        Kokkos::atomic_add(cell_source + args.lower_state[l], sums.source_to_lower);
        Kokkos::atomic_add(cell_source + args.upper_state[l], -sums.source_to_lower);
    }
}

// Adds the rates of all lines to the stage blocks.  The lines are in the
// sequence of their excitation entry, so a thread adds the rates of the lines
// between the same two states in one sum, and then makes one atomic add for
// that sum.  The class Process gives the constants of a line (LineConstants)
// and the rates of a line in a cell (Rates)
template <class Process>
static void add_line_rates(const ExecSpace &exec, const char *label,
                           const NlteLineArgs &line_arguments, const Process process) {
    const NlteLineArgs args = line_arguments;
    const int64_t n_line_groups = (args.n_lines + kLinesPerThread - 1) / kLinesPerThread;
    const int64_t n_cell_groups = (args.n_cells + kCellsPerThread - 1) / kCellsPerThread;
    Kokkos::parallel_for(
        label, RangePolicy(exec, 0, n_line_groups * n_cell_groups),
        KOKKOS_LAMBDA(const int64_t i) {
            const int64_t cell_first = (i % n_cell_groups) * kCellsPerThread;
            const int64_t n_cells_here = (args.n_cells - cell_first < kCellsPerThread)
                                             ? args.n_cells - cell_first : kCellsPerThread;
            const int64_t line_first = (i / n_cell_groups) * kLinesPerThread;
            const int64_t line_last = (line_first + kLinesPerThread < args.n_lines)
                                          ? line_first + kLinesPerThread : args.n_lines;
            EntrySums sums[kCellsPerThread];
            int64_t entry_of_sums = -1;
            for (int64_t l = line_first; l < line_last; ++l) {
                const int64_t entry = args.entry_excitation[l];
                if (entry != entry_of_sums) {
                    if (entry_of_sums >= 0)
                        for (int64_t k = 0; k < n_cells_here; ++k) {
                            add_entry_sums(args, cell_first + k, l - 1, sums[k]);
                            sums[k] = EntrySums();
                        }
                    entry_of_sums = entry;
                }
                const int64_t lower = args.lower_state[l], upper = args.upper_state[l];
                const typename Process::LineConstants line = process.Line(l);
                for (int64_t k = 0; k < n_cells_here; ++k) {
                    const int64_t c = cell_first + k;
                    const double occupation_lower = args.occupation[c * args.n_states + lower];
                    const double occupation_upper = args.occupation[c * args.n_states + upper];
                    const LineRates rates = process.Rates(line, c, lower, upper,
                                                          occupation_lower, occupation_upper);
                    sums[k].excitation += rates.excitation * occupation_upper
                                          - rates.excitation_slope;
                    sums[k].deexcitation += rates.deexcitation * occupation_lower
                                            - rates.deexcitation_slope;
                    sums[k].source_to_lower += rates.source_to_lower;
                }
            }
            if (entry_of_sums >= 0)
                for (int64_t k = 0; k < n_cells_here; ++k)
                    add_entry_sums(args, cell_first + k, line_last - 1, sums[k]);
        });
}

// Derivative of the escape probability (1 - exp(-tau)) / tau.  The function
// uses the series for a small tau, where the closed form loses its digits
KOKKOS_INLINE_FUNCTION double escape_probability_slope(double tau) {
    if (tau < 1.0e-2) return -0.5 + tau * (1.0 / 3.0 - tau * (0.125 - tau / 30.0));
    const double exp_minus_tau = Kokkos::exp(-(tau < 700.0 ? tau : 700.0));
    return -(1.0 - (1.0 + tau) * exp_minus_tau) / (tau * tau);
}

// Radiative rates of a line with the Sobolev escape probability
struct RadiativeProcess {
    NlteRadiativeLineArgs args;
    struct LineConstants {
        int32_t J_column;
        double weight_ratio, B_ul, A, tau_per_density;
    };
    KOKKOS_INLINE_FUNCTION LineConstants Line(int64_t l) const {
        return LineConstants{args.line_J_column[l], args.line_weight_ratio[l], args.line_B_ul[l],
                             args.line_A[l], args.line_tau_coefficient[l] * args.t_expansion};
    }
    KOKKOS_INLINE_FUNCTION LineRates Rates(const LineConstants &line, int64_t c, int64_t lower,
                                           int64_t upper, double occupation_lower,
                                           double occupation_upper) const {
        const double n_lower = args.population[c * args.lines.n_states + lower];
        const double n_upper = args.population[c * args.lines.n_states + upper];
        double escape = 1.0, net_lower_density = 0.0, tau = 0.0;
        if (args.t_expansion > 0.0) {
            net_lower_density = n_lower - n_upper * line.weight_ratio;
            tau = line.tau_per_density * (net_lower_density > 0.0 ? net_lower_density : 0.0);
            escape = tau > 1.0e-6 ? (1.0 - Kokkos::exp(-(tau < 700.0 ? tau : 700.0))) / tau
                                  : 1.0 - 0.5 * tau;
        }
        const double J = line.J_column >= 0
                             ? args.J_line[args.cell_J_row[c] * args.n_J_columns + line.J_column]
                             : 0.0;
        const double absorption = (line.B_ul / line.weight_ratio) * J;
        const double emission = line.A + line.B_ul * J;
        LineRates rates;
        rates.excitation = escape * absorption;
        rates.deexcitation = escape * emission;
        if (args.lines.source == nullptr || !(net_lower_density > 0.0)) return rates;
        const double net_emission = emission * occupation_lower * n_upper
                                    - absorption * occupation_upper * n_lower;
        if (!(net_emission > 0.0)) return rates;
        const double slope = escape_probability_slope(tau) * net_emission * line.tau_per_density;
        rates.excitation_slope = slope;
        rates.deexcitation_slope = slope * line.weight_ratio;
        rates.source_to_lower = -slope * net_lower_density;
        return rates;
    }
};

// Rates of the collisions with thermal electrons for a line
struct CollisionalProcess {
    NlteCollisionalLineArgs args;
    struct LineConstants {
        int32_t kind;
        double energy, lower_weight, upper_weight, regemorter_coefficient;
    };
    KOKKOS_INLINE_FUNCTION LineConstants Line(int64_t l) const {
        return LineConstants{args.line_kind[l], args.line_energy[l], args.line_lower_weight[l],
                             args.line_upper_weight[l], args.line_regemorter_coefficient[l]};
    }
    KOKKOS_INLINE_FUNCTION LineRates Rates(const LineConstants &line, int64_t c, int64_t,
                                           int64_t, double, double) const {
        const double energy_over_kT = line.energy / args.kT[c];
        const double axelrod_strength = args.axelrod_coefficient * line.lower_weight
                                        * line.upper_weight;
        double strength;
        if (line.kind >= 0) {
            const int64_t node = args.cell_collision_node[c];
            const double weight = args.cell_collision_weight[c];
            const double *row = args.collision_strength + (int64_t)line.kind * args.n_collision_T;
            strength = row[node - 1] * (1.0 - weight) + row[node] * weight;
        } else if (line.kind == -3) {
            strength = axelrod_strength;
        } else {
            strength = line.regemorter_coefficient
                       * regemorter_gaunt(args, energy_over_kT, line.kind == -1);
            strength = strength > args.collision_strength_floor ? strength
                                                                : args.collision_strength_floor;
        }
        if (args.subtract_all_pairs) strength -= axelrod_strength;
        LineRates rates;
        rates.deexcitation = args.collision_rate_coefficient * strength
                             / (line.upper_weight * args.sqrt_T[c]) * args.n_e[c];
        rates.excitation = rates.deexcitation * (line.upper_weight / line.lower_weight)
                           * Kokkos::exp(-energy_over_kT);
        return rates;
    }
};

// One thread for each (cell, state).  The thread adds the row of its state in
// the block of its stage: the excitations from the states below it and the
// deexcitations from the states above it.  No other thread writes that row
static void all_pairs_rates(const ExecSpace &exec, const NlteAllPairsArgs &arguments) {
    const NlteAllPairsArgs args = arguments;
    Kokkos::parallel_for(
        "radpy_nlte_all_pairs_rates", RangePolicy(exec, 0, args.n_cells * args.n_states),
        KOKKOS_LAMBDA(const int64_t i) {
            const int64_t c = i / args.n_states;
            const int64_t state = i % args.n_states;
            const int64_t stage_first_state = args.state_stage_first_state[state];
            if (stage_first_state < 0) return;
            const int64_t n_states_stage = args.state_stage_n_states[state];
            const int64_t position = state - stage_first_state;
            double *row = args.rate + c * args.n_entries + args.state_block_start[state]
                          + position * (n_states_stage + 1);
            const double rate_into_state = args.rate_coefficient[c] * args.state_weight[state]
                                           * args.occupation[i];
            const double energy = args.state_energy[state];
            const double inverse_kT = 1.0 / args.kT[c];
            for (int64_t j = 0; j < position; ++j)
                row[j] += rate_into_state
                          * Kokkos::exp(-(energy - args.state_energy[stage_first_state + j])
                                        * inverse_kT);
            for (int64_t j = position + 1; j < n_states_stage; ++j) row[j] += rate_into_state;
        });
}

} // namespace radpy

extern "C" {

int nlte_radiative_line_rates(const NlteRadiativeLineArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        if (arguments->lines.n_lines > 0 && arguments->lines.n_cells > 0)
            radpy::add_line_rates(radpy::exec_for(stream), "radpy_nlte_radiative_line_rates",
                                  arguments->lines, radpy::RadiativeProcess{*arguments});
        return 0;
    });
}

int nlte_collisional_line_rates(const NlteCollisionalLineArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        if (arguments->lines.n_lines > 0 && arguments->lines.n_cells > 0)
            radpy::add_line_rates(radpy::exec_for(stream), "radpy_nlte_collisional_line_rates",
                                  arguments->lines, radpy::CollisionalProcess{*arguments});
        return 0;
    });
}

int nlte_all_pairs_rates(const NlteAllPairsArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        if (arguments->n_states > 0 && arguments->n_cells > 0)
            radpy::all_pairs_rates(radpy::exec_for(stream), *arguments);
        return 0;
    });
}

} // extern "C"
