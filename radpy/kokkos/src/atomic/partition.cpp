#include <cstdint>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "radpy_atomic.h"

namespace radpy {

using TeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>;
using TeamMember = TeamPolicy::member_type;

// Sum of exp(log_term) in the form max + log(sum of exp(log_term - max)), so
// large exponents do not overflow
struct LogSum {
    double largest; // the largest log_term until now
    double sum;     // sum of exp(log_term - largest)
    KOKKOS_INLINE_FUNCTION LogSum() : largest(-1.0e300), sum(0.0) {}
    KOKKOS_INLINE_FUNCTION LogSum &operator+=(const LogSum &other) {
        if (other.sum == 0.0) return *this;
        if (sum == 0.0) {
            largest = other.largest;
            sum = other.sum;
            return *this;
        }
        if (other.largest > largest) {
            sum = sum * Kokkos::exp(largest - other.largest) + other.sum;
            largest = other.largest;
        } else {
            sum = sum + other.sum * Kokkos::exp(other.largest - largest);
        }
        return *this;
    }
};

} // namespace radpy

namespace Kokkos {
template <>
struct reduction_identity<radpy::LogSum> {
    KOKKOS_FORCEINLINE_FUNCTION static radpy::LogSum sum() { return radpy::LogSum(); }
};
} // namespace Kokkos

namespace radpy {

// Log of the occupation probability of one (cell, level) from Hummer and
// Mihalas (1988).  It has a term for the neutral perturbers (their eq. 4.71)
// and a term for the charged perturbers: a level stays bound with the
// cumulative Holtsmark probability Q(beta), where beta is the ratio of the
// critical field of the level to the mean field of the plasma (eq. 4.26)
KOKKOS_INLINE_FUNCTION double log_occupation(const AtomicPartitionArgs &args, int64_t c,
                                             int64_t l) {
    const double energy_ev = args.level_energy[l];
    if (!(energy_ev > 0.0)) return 0.0;
    const double energy = energy_ev * args.ev2erg;
    double binding_energy = args.level_ion_potential[l] - energy;
    binding_energy = binding_energy > 1e-30 ? binding_energy : 1e-30;
    const double orbit_radius = (args.e_charge * args.e_charge) / binding_energy;
    const double log_neutral = -(4.0 * M_PI / 3.0) * args.number_density[c] * orbit_radius
                               * orbit_radius * orbit_radius;
    const double core_charge = args.level_core_charge[l];
    const double n_effective = core_charge * Kokkos::sqrt(args.Ry / binding_energy);
    double K_n;
    if (n_effective <= 3.0) {
        K_n = 1.0;
    } else {
        const double n_effective_ratio = n_effective / (n_effective + 1.0);
        K_n = (16.0 / 3.0) * n_effective_ratio * n_effective_ratio * (n_effective + 7.0 / 6.0)
              / (n_effective * n_effective + n_effective + 0.5);
    }
    const double binding_hartree = binding_energy / (2.0 * args.Ry);
    const double critical_field = K_n * binding_hartree * binding_hartree / (4.0 * core_charge);
    double n_e = args.n_e[c];
    n_e = n_e > 1e-30 ? n_e : 1e-30;
    const double mean_field = args.holtsmark_field_coefficient * (args.a_bohr * args.a_bohr)
                              * Kokkos::pow(n_e, 2.0 / 3.0);
    const double beta = critical_field / (mean_field > 1e-300 ? mean_field : 1e-300);
    // Q(beta) is linear between the table points and 1 above the table
    const double beta_max = args.holtsmark_beta[args.n_holtsmark - 1];
    const double beta_clamped = beta < 0.0 ? 0.0 : (beta > beta_max ? beta_max : beta);
    int64_t low = 0, high = args.n_holtsmark;
    while (low < high) {
        const int64_t middle = (low + high) / 2;
        if (args.holtsmark_beta[middle] < beta_clamped) low = middle + 1;
        else high = middle;
    }
    const int64_t node = low < 1 ? 1 : (low > args.n_holtsmark - 1 ? args.n_holtsmark - 1 : low);
    const double beta_0 = args.holtsmark_beta[node - 1];
    const double beta_1 = args.holtsmark_beta[node];
    const double holtsmark_cumulative_0 = args.holtsmark_Q[node - 1];
    const double holtsmark_cumulative_1 = args.holtsmark_Q[node];
    double d_beta = beta_1 - beta_0;
    d_beta = d_beta > 1e-30 ? d_beta : 1e-30;
    double holtsmark_cumulative =
        holtsmark_cumulative_0
        + (holtsmark_cumulative_1 - holtsmark_cumulative_0) * (beta_clamped - beta_0) / d_beta;
    if (beta >= beta_max) holtsmark_cumulative = 1.0;
    holtsmark_cumulative = holtsmark_cumulative < 0.0
                               ? 0.0
                               : (holtsmark_cumulative > 1.0 ? 1.0 : holtsmark_cumulative);
    const double log_charged =
        Kokkos::log(holtsmark_cumulative > 1e-300 ? holtsmark_cumulative : 1e-300);
    return log_neutral + log_charged;
}

// Log of the Boltzmann term of one level, with the occupation probability
KOKKOS_INLINE_FUNCTION double log_level_term(const AtomicPartitionArgs &args, int64_t c, int64_t l,
                                             double inverse_kT) {
    const double energy = args.level_energy[l] * args.ev2erg;
    return Kokkos::log(args.level_weight[l]) - energy * inverse_kT + log_occupation(args, c, l);
}

// Partition function of each (cell, ion), then the population of each level
// as a fraction of its ion
static void partition(const ExecSpace &exec, const AtomicPartitionArgs &arguments) {
    const AtomicPartitionArgs args = arguments;
    const int64_t n_teams = args.n_cells * args.n_ions;
    const bool want_levels = args.want_levels != 0;
    Kokkos::parallel_for(
        "radpy_partition_function", TeamPolicy(exec, n_teams, Kokkos::AUTO),
        KOKKOS_LAMBDA(const TeamMember &team) {
            const int64_t rank = team.league_rank();
            const int64_t c = rank / args.n_ions;
            const int64_t ion = rank % args.n_ions;
            const int64_t level_first = args.ion_level_start[ion];
            const int64_t level_last = args.ion_level_start[ion + 1];
            const double inverse_kT = 1.0 / (args.kB * args.T_gas[c]);
            double *log_terms = want_levels ? args.level_population + c * args.n_levels : nullptr;
            LogSum total;
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, level_first, level_last),
                [&](const int64_t l, LogSum &update) {
                    const double log_term = log_level_term(args, c, l, inverse_kT);
                    if (log_terms != nullptr) log_terms[l] = log_term;
                    if (log_term > -1.0e300 && log_term == log_term) {
                        LogSum one;
                        one.largest = log_term;
                        one.sum = 1.0;
                        update += one;
                    }
                },
                total);
            if (team.team_rank() == 0) {
                // An ion with no level that has a finite term gets the
                // partition function 1
                const bool is_empty = total.sum == 0.0;
                args.partition_function[rank] =
                    is_empty ? 1.0 : Kokkos::exp(total.largest + Kokkos::log(total.sum));
            }
        });
    if (!want_levels) return;
    Kokkos::parallel_for(
        "radpy_level_population", RangePolicy(exec, 0, args.n_cells * args.n_levels),
        KOKKOS_LAMBDA(const int64_t i) {
            const int64_t c = i / args.n_levels;
            const int64_t l = i % args.n_levels;
            const double Z_ion = args.partition_function[c * args.n_ions + args.level_ion[l]];
            double population = Kokkos::exp(args.level_population[i] - Kokkos::log(Z_ion));
            if (!(population == population) || population > 1.0e300 || population < -1.0e300)
                population = 0.0;
            args.level_population[i] = population;
        });
}

} // namespace radpy

extern "C" {

int atomic_partition(const AtomicPartitionArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        radpy::partition(radpy::exec_for(stream), *arguments);
        return 0;
    });
}

} // extern "C"
