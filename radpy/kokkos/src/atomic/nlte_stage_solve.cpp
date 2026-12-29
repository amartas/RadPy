#include <cstdint>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "radpy_nlte.h"

namespace radpy {

using TeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>;
using TeamMember = TeamPolicy::member_type;
using TeamScratch = Kokkos::View<double *, ExecSpace::scratch_memory_space,
                                 Kokkos::MemoryUnmanaged>;

static constexpr int kStageTeamSize = 128;
static constexpr double kSmallestRate = 1.0e-300;

// The larger of the two values.  A value that is not a number stays not a
// number, as for the clamp of torch
KOKKOS_INLINE_FUNCTION double at_least(double value, double lower_limit) {
    return value < lower_limit ? lower_limit : value;
}

// LU factorization with partial pivoting of the n x n matrix, in place.  The
// matrix is in the sequence [row, column].  The pivot of a column is the
// first row with the largest value, as in LAPACK.  Returns 0, or the number
// (from 1) of the column that has a zero pivot
KOKKOS_INLINE_FUNCTION int lu_factor(const TeamMember &team, double *matrix, int32_t *pivots,
                                     int n) {
    for (int column = 0; column < n; ++column) {
        double largest = 0.0;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, column, n),
            [&](int row, double &update) {
                const double value = Kokkos::fabs(matrix[row * n + column]);
                if (value > update) update = value;
            },
            Kokkos::Max<double>(largest));
        if (!(largest > 0.0)) return column + 1;
        int pivot_row = n;
        Kokkos::parallel_reduce(
            Kokkos::TeamThreadRange(team, column, n),
            [&](int row, int &update) {
                if (Kokkos::fabs(matrix[row * n + column]) == largest && row < update)
                    update = row;
            },
            Kokkos::Min<int>(pivot_row));
        if (pivot_row >= n) pivot_row = column;
        if (pivot_row != column)
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n), [&](int j) {
                const double value = matrix[column * n + j];
                matrix[column * n + j] = matrix[pivot_row * n + j];
                matrix[pivot_row * n + j] = value;
            });
        Kokkos::single(Kokkos::PerTeam(team), [&]() { pivots[column] = pivot_row; });
        team.team_barrier();
        const double pivot = matrix[column * n + column];
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, column + 1, n),
                             [&](int row) { matrix[row * n + column] /= pivot; });
        team.team_barrier();
        const int n_remaining = n - column - 1;
        Kokkos::parallel_for(
            Kokkos::TeamThreadRange(team, n_remaining * n_remaining), [&](int index) {
                const int row = column + 1 + index / n_remaining;
                const int j = column + 1 + index % n_remaining;
                matrix[row * n + j] -= matrix[row * n + column] * matrix[column * n + j];
            });
        team.team_barrier();
    }
    return 0;
}

// Solves transpose(A) x = b with the factors of lu_factor (P A = L U, so
// transpose(A) = transpose(U) transpose(L) P).  right_sides holds n_right_sides
// vectors of the length n, and the solution replaces each vector
KOKKOS_INLINE_FUNCTION void lu_solve_transposed(const TeamMember &team, const double *factors,
                                                const int32_t *pivots, int n, double *right_sides,
                                                int n_right_sides) {
    for (int column = 0; column < n; ++column) {
        const double pivot = factors[column * n + column];
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, column + 1, n), [&](int row) {
            for (int k = 0; k < n_right_sides; ++k)
                right_sides[k * n + row] -= factors[column * n + row]
                                            * (right_sides[k * n + column] / pivot);
        });
        team.team_barrier();
        Kokkos::single(Kokkos::PerTeam(team), [&]() {
            for (int k = 0; k < n_right_sides; ++k) right_sides[k * n + column] /= pivot;
        });
    }
    team.team_barrier();
    for (int column = n - 1; column > 0; --column) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, column), [&](int row) {
            for (int k = 0; k < n_right_sides; ++k)
                right_sides[k * n + row] -= factors[column * n + row]
                                            * right_sides[k * n + column];
        });
        team.team_barrier();
    }
    Kokkos::single(Kokkos::PerTeam(team), [&]() {
        for (int column = n - 1; column >= 0; --column) {
            const int pivot_row = pivots[column];
            if (pivot_row == column) continue;
            for (int k = 0; k < n_right_sides; ++k) {
                const double value = right_sides[k * n + column];
                right_sides[k * n + column] = right_sides[k * n + pivot_row];
                right_sides[k * n + pivot_row] = value;
            }
        }
    });
    team.team_barrier();
}

// Solves A x = b with the factors of lu_factor.  The solution replaces
// right_side
KOKKOS_INLINE_FUNCTION void lu_solve(const TeamMember &team, const double *factors,
                                     const int32_t *pivots, int n, double *right_side) {
    Kokkos::single(Kokkos::PerTeam(team), [&]() {
        for (int column = 0; column < n; ++column) {
            const int pivot_row = pivots[column];
            if (pivot_row == column) continue;
            const double value = right_side[column];
            right_side[column] = right_side[pivot_row];
            right_side[pivot_row] = value;
        }
    });
    team.team_barrier();
    for (int column = 0; column < n - 1; ++column) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, column + 1, n), [&](int row) {
            right_side[row] -= factors[row * n + column] * right_side[column];
        });
        team.team_barrier();
    }
    for (int column = n - 1; column >= 0; --column) {
        const double pivot = factors[column * n + column];
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, column), [&](int row) {
            right_side[row] -= factors[row * n + column] * (right_side[column] / pivot);
        });
        team.team_barrier();
        Kokkos::single(Kokkos::PerTeam(team), [&]() { right_side[column] /= pivot; });
    }
    team.team_barrier();
}

// ln of the ratio between the ground state population of the next stage and
// the ground state population of this stage
KOKKOS_INLINE_FUNCTION double log_ground_ratio(const NlteStageSolveArgs &args,
                                               int64_t cell_stage) {
    const double ionization_rate = args.ionization_rate[cell_stage];
    const double recombination_rate = args.recombination_rate[cell_stage];
    return ionization_rate > 0.0
               ? Kokkos::log(at_least(ionization_rate, kSmallestRate))
                     - Kokkos::log(at_least(recombination_rate, kSmallestRate))
               : -Kokkos::Experimental::infinity_v<double>;
}

// Pointers and sizes of one (cell, stage).  The indices in the block of the
// stage are:
// - 0: the ground state
// - 1 .. n_excited: the excited states
// - n_states: the ground state of the next stage
struct StageView {
    int64_t cell_stage;        // index of the (cell, stage) pair
    int n_states, n_excited;
    int width;                 // number of rows of the block, n_states + 1
    bool has_next_stage;
    const double *block;       // the rates of the stage, [to, from]
    int64_t first_excited;     // index of the first excited state in the (cell, state) arrays
    double *inverse_loss;      // of the excited states
    int32_t *pivots;
    double *factors;
};

KOKKOS_INLINE_FUNCTION StageView stage_view(const NlteStageSolveArgs &args, int64_t c,
                                            int64_t stage) {
    StageView view;
    view.cell_stage = c * args.n_stages + stage;
    view.n_states = args.stage_n_states[stage];
    view.n_excited = view.n_states - 1;
    view.width = view.n_states + 1;
    view.has_next_stage = stage - args.stage_element_first_stage[stage]
                          < args.stage_element_n_stages[stage] - 1;
    view.block = args.rate + c * args.n_entries + args.stage_block_start[stage];
    view.first_excited = c * args.n_states + args.stage_first_state[stage] + 1;
    view.inverse_loss = args.inverse_loss + view.first_excited;
    view.pivots = args.pivots + view.first_excited;
    view.factors = args.factors + c * args.n_factor_entries + args.stage_factor_start[stage];
    return view;
}

// Rate from the ground state of the next stage into the excited state j
KOKKOS_INLINE_FUNCTION double capture_rate(const StageView &view, int j) {
    return view.has_next_stage ? view.block[(j + 1) * view.width + view.n_states] : 0.0;
}

// One team for each (cell, stage).  The team factors I - P for the excited
// states of the stage.  It then computes, for each excited state, the
// probability that an atom arrives at the next ground state before its own
// ground state (ionization) and the probability of the opposite sequence
// (return), and from them the effective ionization rate and the effective
// recombination rate of the stage
static void factor_stages(const ExecSpace &exec, const NlteStageSolveArgs &arguments) {
    const NlteStageSolveArgs args = arguments;
    const TeamPolicy policy =
        TeamPolicy(exec, args.n_cells * args.n_stages, kStageTeamSize)
            .set_scratch_size(0, Kokkos::PerTeam(2 * args.n_states_stage_max * sizeof(double)));
    Kokkos::parallel_for(
        "radpy_nlte_stage_factor", policy, KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t c = team.league_rank() / args.n_stages;
            const int64_t stage = team.league_rank() % args.n_stages;
            const StageView view = stage_view(args, c, stage);
            const int n_states = view.n_states, n_excited = view.n_excited, width = view.width;
            const double *block = view.block;
            double *inverse_loss = view.inverse_loss;
            double *factors = view.factors;
            // The first n_excited values are the ionization probabilities, and
            // the next n_excited values are the return probabilities
            TeamScratch probability(team.team_scratch(0), 2 * args.n_states_stage_max);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_excited), [&](int j) {
                double loss = 0.0;
                for (int row = 0; row <= n_states; ++row) loss += block[row * width + j + 1];
                inverse_loss[j] = loss > 0.0 ? 1.0 / at_least(loss, kSmallestRate) : 0.0;
            });
            team.team_barrier();
            Kokkos::parallel_for(
                Kokkos::TeamThreadRange(team, n_excited * n_excited), [&](int index) {
                    const int row = index / n_excited, j = index % n_excited;
                    const double value = block[(row + 1) * width + j + 1] * (-inverse_loss[j]);
                    factors[index] = row == j ? value + 1.0 : value;
                });
            team.team_barrier();
            int is_reduced = lu_factor(team, factors, view.pivots, n_excited) != 0;
            if (!is_reduced) {
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_excited), [&](int j) {
                    probability(j) = view.has_next_stage
                                         ? block[n_states * width + j + 1] * inverse_loss[j] : 0.0;
                    probability(n_excited + j) = block[j + 1] * inverse_loss[j];
                });
                team.team_barrier();
                lu_solve_transposed(team, factors, view.pivots, n_excited, probability.data(), 2);
                int n_open_states = 0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, n_excited),
                    [&](int j, int &update) {
                        const double ionization = at_least(probability(j), 0.0);
                        const double back = at_least(probability(n_excited + j), 0.0);
                        probability(j) = ionization;
                        probability(n_excited + j) = back;
                        if (inverse_loss[j] > 0.0
                            && !(Kokkos::fabs(ionization + back - 1.0) <= args.closed_tolerance))
                            update += 1;
                    },
                    n_open_states);
                team.team_barrier();
                is_reduced = n_open_states > 0;
            }
            double ionization_through_excited = 0.0, recombination_through_excited = 0.0;
            double source_to_next_stage = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, n_excited),
                [&](int j, double &update) {
                    update += is_reduced ? 0.0 : block[(j + 1) * width] * probability(j);
                },
                ionization_through_excited);
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, n_excited),
                [&](int j, double &update) {
                    update += capture_rate(view, j)
                              * (is_reduced ? 1.0 : probability(n_excited + j));
                },
                recombination_through_excited);
            if (args.source != nullptr)
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, n_excited),
                    [&](int j, double &update) {
                        update += is_reduced ? 0.0
                                             : args.source[view.first_excited + j] * probability(j);
                    },
                    source_to_next_stage);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                args.ionization_rate[view.cell_stage] =
                    (view.has_next_stage ? block[n_states * width] : 0.0)
                    + ionization_through_excited;
                args.recombination_rate[view.cell_stage] =
                    (view.has_next_stage ? block[n_states] : 0.0) + recombination_through_excited;
                args.stage_is_reduced[view.cell_stage] = is_reduced;
                if (args.source != nullptr)
                    args.source_to_next_stage[view.cell_stage] = source_to_next_stage;
            });
        });
}

// One team for each (cell, stage).  The team computes the ground state of
// its stage from the sequence of the ground states of its element (in units
// of the largest ground state), and the excited states from the factors.
// The populations go to `population` before the normalization, and the sum
// of the stage goes to `stage_population`
static void stage_populations(const ExecSpace &exec, const NlteStageSolveArgs &arguments) {
    const NlteStageSolveArgs args = arguments;
    const TeamPolicy policy =
        TeamPolicy(exec, args.n_cells * args.n_stages, kStageTeamSize)
            .set_scratch_size(0, Kokkos::PerTeam(args.n_states_stage_max * sizeof(double)));
    Kokkos::parallel_for(
        "radpy_nlte_stage_populations", policy, KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t c = team.league_rank() / args.n_stages;
            const int64_t stage = team.league_rank() % args.n_stages;
            const StageView view = stage_view(args, c, stage);
            const int n_excited = view.n_excited, width = view.width;
            const double *block = view.block;
            const double *inverse_loss = view.inverse_loss;
            const int64_t element_first_stage = args.stage_element_first_stage[stage];
            const int64_t n_stages_element = args.stage_element_n_stages[stage];
            const int64_t stage_in_element = stage - element_first_stage;
            const int64_t cell_first_stage = c * args.n_stages + element_first_stage;
            TeamScratch flow(team.team_scratch(0), args.n_states_stage_max);
            // ln of each ground state in units of the first ground state of
            // the element.  largest_stage is the stage with the largest ground
            // state.  A value that is not a number goes to log_largest, and
            // then to all populations of the element
            double log_ground = 0.0, log_largest = 0.0;
            double log_ground_here = 0.0, log_ground_next = 0.0;
            int64_t largest_stage = 0;
            for (int64_t k = 0; k < n_stages_element - 1; ++k) {
                if (k == stage_in_element) log_ground_here = log_ground;
                log_ground += log_ground_ratio(args, cell_first_stage + k);
                if (k == stage_in_element) log_ground_next = log_ground;
                if (log_largest == log_largest
                    && (log_ground > log_largest || log_ground != log_ground)) {
                    log_largest = log_ground;
                    largest_stage = k + 1;
                }
            }
            if (stage_in_element == n_stages_element - 1) log_ground_here = log_ground;
            const double n_ground = Kokkos::exp(log_ground_here - log_largest);
            const double n_ground_next =
                view.has_next_stage ? Kokkos::exp(log_ground_next - log_largest) : 0.0;
            const bool is_reduced = args.stage_is_reduced[view.cell_stage] != 0;
            // Flow into each excited state from the two ground states
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_excited), [&](int j) {
                flow(j) = block[(j + 1) * width] * n_ground
                          + capture_rate(view, j) * n_ground_next;
            });
            team.team_barrier();
            if (!is_reduced) lu_solve(team, view.factors, view.pivots, n_excited, flow.data());
            double n_excited_sum = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, n_excited),
                [&](int j, double &update) {
                    const double n_state = at_least(is_reduced ? 0.0 : flow(j) * inverse_loss[j],
                                                    0.0);
                    args.population[view.first_excited + j] = n_state;
                    update += n_state;
                },
                n_excited_sum);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                args.population[view.first_excited - 1] = at_least(n_ground, 0.0);
                args.stage_population[view.cell_stage] = n_ground + n_excited_sum;
            });
            if (args.source == nullptr) return;
            // The particular solution.  Its ground state is zero in the stage
            // with the largest population.  The balance between two adjacent
            // stages,
            //     ionization_rate(k) n(k) - recombination_rate(k) n(k + 1)
            //         + source_to_next_stage(k) = 0,
            // gives the ground states of the other stages
            const double *ionization_rate = args.ionization_rate + cell_first_stage;
            const double *recombination_rate = args.recombination_rate + cell_first_stage;
            const double *source_to_next_stage = args.source_to_next_stage + cell_first_stage;
            double particular_ground = 0.0, particular_ground_next = 0.0;
            if (stage_in_element >= largest_stage) {
                for (int64_t k = largest_stage; k < stage_in_element; ++k)
                    particular_ground = (ionization_rate[k] * particular_ground
                                         + source_to_next_stage[k])
                                        / at_least(recombination_rate[k], kSmallestRate);
                if (view.has_next_stage)
                    particular_ground_next =
                        (ionization_rate[stage_in_element] * particular_ground
                         + source_to_next_stage[stage_in_element])
                        / at_least(recombination_rate[stage_in_element], kSmallestRate);
            } else {
                for (int64_t k = largest_stage - 1; k >= stage_in_element; --k) {
                    if (k == stage_in_element) particular_ground_next = particular_ground;
                    particular_ground = (recombination_rate[k] * particular_ground
                                         - source_to_next_stage[k])
                                        / at_least(ionization_rate[k], kSmallestRate);
                }
            }
            team.team_barrier();
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_excited), [&](int j) {
                flow(j) = block[(j + 1) * width] * particular_ground
                          + capture_rate(view, j) * particular_ground_next
                          + args.source[view.first_excited + j];
            });
            team.team_barrier();
            if (!is_reduced) lu_solve(team, view.factors, view.pivots, n_excited, flow.data());
            double particular_excited_sum = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, n_excited),
                [&](int j, double &update) {
                    const double n_state = is_reduced ? 0.0 : flow(j) * inverse_loss[j];
                    args.population_particular[view.first_excited + j] = n_state;
                    update += n_state;
                },
                particular_excited_sum);
            Kokkos::single(Kokkos::PerTeam(team), [&]() {
                args.population_particular[view.first_excited - 1] = particular_ground;
                args.stage_population_particular[view.cell_stage] =
                    particular_ground + particular_excited_sum;
            });
        });
}

// One team for each (cell, element).  The team does these steps:
// 1. Add the particular solution
// 2. Do the failure test
// 3. Normalize the populations to the number density of the element
static void finish_elements(const ExecSpace &exec, const NlteStageSolveArgs &arguments) {
    const NlteStageSolveArgs args = arguments;
    Kokkos::parallel_for(
        "radpy_nlte_stage_finish",
        TeamPolicy(exec, args.n_cells * args.n_elements, kStageTeamSize),
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t c = team.league_rank() / args.n_elements;
            const int64_t element = team.league_rank() % args.n_elements;
            const int64_t cell_element = c * args.n_elements + element;
            const int64_t n_states_element = args.element_n_states[element];
            const int64_t n_stages_element = args.element_n_stages[element];
            const int64_t cell_first_state = c * args.n_states + args.element_first_state[element];
            const int64_t cell_first_stage = c * args.n_stages + args.element_first_stage[element];
            double *population = args.population + cell_first_state;
            double *stage_population = args.stage_population + cell_first_stage;
            const int32_t *stage_is_reduced = args.stage_is_reduced + cell_first_stage;
            double total = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, n_states_element),
                [&](int64_t i, double &update) { update += population[i]; }, total);
            if (args.source != nullptr) {
                const double *particular = args.population_particular + cell_first_state;
                const double *stage_particular = args.stage_population_particular
                                                 + cell_first_stage;
                double total_particular = 0.0;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, n_states_element),
                    [&](int64_t i, double &update) { update += particular[i]; },
                    total_particular);
                const double multiple = (args.n_element[cell_element] - total_particular)
                                        / at_least(total, kSmallestRate);
                team.team_barrier();
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, n_states_element),
                    [&](int64_t i, double &update) {
                        population[i] = at_least(particular[i] + multiple * population[i], 0.0);
                        update += population[i];
                    },
                    total);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_stages_element),
                                     [&](int64_t k) {
                                         stage_population[k] = stage_particular[k]
                                                               + multiple * stage_population[k];
                                     });
                team.team_barrier();
            }
            double normalization = 0.0;
            Kokkos::single(
                Kokkos::PerTeam(team),
                [&](double &result) {
                    int64_t largest_stage = 0;
                    for (int64_t k = 1; k < n_stages_element; ++k)
                        if (stage_population[k] > stage_population[largest_stage])
                            largest_stage = k;
                    // Number of reduced stages from the first stage to the
                    // largest stage
                    int64_t n_reduced_to_largest = 0;
                    for (int64_t k = 0; k <= largest_stage; ++k)
                        n_reduced_to_largest += stage_is_reduced[k];
                    // Population of the stages that are reduced, or that have a
                    // reduced stage between them and the largest stage
                    int64_t n_reduced = 0;
                    double population_through_reduced = 0.0;
                    for (int64_t k = 0; k < n_stages_element; ++k) {
                        n_reduced += stage_is_reduced[k];
                        const int64_t n_reduced_between =
                            k >= largest_stage
                                ? n_reduced - n_reduced_to_largest + stage_is_reduced[largest_stage]
                                : n_reduced_to_largest - n_reduced + stage_is_reduced[k];
                        population_through_reduced +=
                            stage_population[k] * (n_reduced_between > 0 ? 1.0 : 0.0);
                    }
                    const double n_element = args.n_element[cell_element];
                    args.failed[cell_element] =
                        !Kokkos::isfinite(total) || (total <= 0.0 && n_element > 0.0)
                        || population_through_reduced > args.lost_fraction * total;
                    result = n_element / at_least(total, kSmallestRate);
                },
                normalization);
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_states_element),
                                 [&](int64_t i) { population[i] *= normalization; });
        });
}

} // namespace radpy

extern "C" {

int nlte_stage_solve(const NlteStageSolveArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        radpy::ExecSpace &exec = radpy::exec_for(stream);
        if (arguments->n_cells > 0 && arguments->n_stages > 0) {
            radpy::factor_stages(exec, *arguments);
            radpy::stage_populations(exec, *arguments);
            radpy::finish_elements(exec, *arguments);
        }
        return 0;
    });
}

} // extern "C"
