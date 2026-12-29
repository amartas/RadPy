#include <cstdint>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "root_finder.hpp"
#include "radpy_state.h"

namespace radpy {

using TeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>;
using TeamMember = TeamPolicy::member_type;

static constexpr double kPi = 3.14159265358979323846;

// Fraction of the frequency integral of the Planck function above
// x = h nu / kT, from the series sum_n exp(-n x) (x^3 / n + 3 x^2 / n^2
// + 6 x / n^3 + 6 / n^4)
KOKKOS_INLINE_FUNCTION double planck_fraction_above(double h_nu_over_kT, double normalization) {
    if (h_nu_over_kT < 0.0) h_nu_over_kT = 0.0;
    if (h_nu_over_kT > 1.0e3) h_nu_over_kT = 1.0e3;
    const double h_nu_over_kT_squared = h_nu_over_kT * h_nu_over_kT;
    const double h_nu_over_kT_cubed = h_nu_over_kT_squared * h_nu_over_kT;
    const double exp_minus_h_nu_over_kT = Kokkos::exp(-h_nu_over_kT);
    double exp_minus_n_h_nu_over_kT = exp_minus_h_nu_over_kT;
    double total = 0.0;
    for (int n = 1; n <= 32; ++n) {
        const double inverse_n = 1.0 / (double)n;
        total += exp_minus_n_h_nu_over_kT
                 * (h_nu_over_kT_cubed * inverse_n
                    + 3.0 * h_nu_over_kT_squared * (inverse_n * inverse_n)
                    + 6.0 * h_nu_over_kT * (inverse_n * inverse_n * inverse_n)
                    + 6.0 * (inverse_n * inverse_n * inverse_n * inverse_n));
        exp_minus_n_h_nu_over_kT *= exp_minus_h_nu_over_kT;
    }
    return normalization * total;
}

// Fraction of the frequency integral of the Planck function below x, from
// the power series of x^3 / (exp(x) - 1) with the Bernoulli numbers
KOKKOS_INLINE_FUNCTION double planck_fraction_below(double h_nu_over_kT, double normalization) {
    if (h_nu_over_kT < 0.0) h_nu_over_kT = 0.0;
    const double h_nu_over_kT_squared = h_nu_over_kT * h_nu_over_kT;
    const double h_nu_over_kT_cubed = h_nu_over_kT_squared * h_nu_over_kT;
    const double series =
        (h_nu_over_kT_cubed * (1.0 / 3.0) - h_nu_over_kT_cubed * h_nu_over_kT * (1.0 / 8.0)
         + h_nu_over_kT_cubed * h_nu_over_kT_squared * (1.0 / 60.0)
         - h_nu_over_kT_cubed * h_nu_over_kT_squared * h_nu_over_kT_squared * (1.0 / 5040.0)
         + h_nu_over_kT_cubed * h_nu_over_kT_cubed * h_nu_over_kT_cubed * (1.0 / 272160.0)
         - h_nu_over_kT_cubed * h_nu_over_kT_cubed * h_nu_over_kT_cubed * h_nu_over_kT_squared
               * (1.0 / 13305600.0));
    return normalization * series;
}

KOKKOS_INLINE_FUNCTION double planck_fraction_in_bin(double h_nu_over_kT_low,
                                                     double h_nu_over_kT_high,
                                                     double series_switch,
                                                     double normalization) {
    const double fraction =
        h_nu_over_kT_high < series_switch
            ? planck_fraction_below(h_nu_over_kT_high, normalization)
                  - planck_fraction_below(h_nu_over_kT_low, normalization)
            : planck_fraction_above(h_nu_over_kT_low, normalization)
                  - planck_fraction_above(h_nu_over_kT_high, normalization);
    return fraction > 0.0 ? fraction : 0.0;
}

// Emission rate minus absorption rate of the cell at the temperature exp(log_T)
KOKKOS_INLINE_FUNCTION double equilibrium_residual(const TeamMember &team,
                                                   const StateTemperatureArgs &args, int64_t c,
                                                   double log_T) {
    double T_gas = Kokkos::exp(log_T);
    if (T_gas < args.T_min) T_gas = args.T_min;
    if (T_gas > args.T_max) T_gas = args.T_max;
    const double kT = args.kB * (T_gas > 1.0 ? T_gas : 1.0);
    const double *alpha_abs = args.alpha_abs + c * args.n_bins;
    double alpha_planck_sum = 0.0;
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 0, args.n_bins),
        [&](const int64_t b, double &update) {
            const double h_nu_over_kT_low = (args.h_planck * args.nu_edges[b]) / kT;
            const double h_nu_over_kT_high = (args.h_planck * args.nu_edges[b + 1]) / kT;
            update += alpha_abs[b] * planck_fraction_in_bin(h_nu_over_kT_low, h_nu_over_kT_high,
                                                            args.planck_series_switch,
                                                            args.planck_normalization);
        },
        alpha_planck_sum);
    const double T_gas_squared = T_gas * T_gas;
    const double E_emitted = 4.0 * kPi
                             * (alpha_planck_sum
                                * (args.planck_total_coefficient * T_gas_squared * T_gas_squared));
    return E_emitted - args.E_absorbed[c];
}

static int64_t temperature(const ExecSpace &exec, const StateTemperatureArgs &arguments) {
    const StateTemperatureArgs args = arguments;
    if (args.n_cells == 0) return 1;
    // One team for each cell.  The sum across the bins is a reduction of the team
    int team_size = 32;
    while (team_size < args.n_bins && team_size < 256) team_size *= 2;
    int64_t most_iterations = 0;
    Kokkos::parallel_reduce(
        "radpy_equilibrium_temperature", TeamPolicy(exec, args.n_cells, team_size),
        KOKKOS_LAMBDA(const TeamMember &team, int64_t &largest) {
            const int64_t c = team.league_rank();
            auto residual = [&](double log_T) {
                return equilibrium_residual(team, args, c, log_T);
            };
            const int64_t n_done = brent_solve(
                residual, args.log_T_low[c], args.log_T_high[c], args.max_iter, args.x_tolerance,
                args.residual_tolerance, args.boundary_tolerance, team.team_rank() == 0,
                args.log_T + c, args.flags + c * 8, args.diagnostics + c * 5);
            largest = largest > n_done ? largest : n_done;
        },
        Kokkos::Max<int64_t>(most_iterations));
    return most_iterations > 1 ? most_iterations : 1;
}

} // namespace radpy

extern "C" {

int state_temperature(const StateTemperatureArgs *arguments, int64_t *n_iterations, void *stream) {
    return radpy::guarded(-1, [&]() {
        const int64_t n_iterations_max = radpy::temperature(radpy::exec_for(stream), *arguments);
        if (n_iterations) *n_iterations = n_iterations_max;
        return 0;
    });
}

} // extern "C"
