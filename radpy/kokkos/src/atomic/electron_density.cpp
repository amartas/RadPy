#include <cstdint>
#include <stdexcept>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "root_finder.hpp"
#include "radpy_atomic.h"

namespace radpy {

using TeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>;
using TeamMember = TeamPolicy::member_type;

static constexpr int kMaxStages = 64;
static constexpr double kInfinity = Kokkos::Experimental::infinity_v<double>;
static constexpr double kPi = 3.14159265358979323846;

KOKKOS_INLINE_FUNCTION double stage_partition(const AtomicElectronDensityArgs &args, int64_t c,
                                              int64_t z, int64_t stage) {
    const int64_t ion = args.ion_of_stage[z * args.n_stages + stage];
    return ion < 0 ? 1.0 : args.partition_function[c * args.n_ions + ion];
}

// Mean charge of the element z from the Saha equation at (T, n_e).  The
// function builds the log of the stage populations relative to the neutral
// stage and normalizes them with a log-sum-exp
KOKKOS_INLINE_FUNCTION double mean_charge(const AtomicElectronDensityArgs &args, int64_t c,
                                          int64_t z, double log_n_e,
                                          double log_thermal_volume, double kT) {
    double log_stage[kMaxStages];
    const double log_2 = Kokkos::log(2.0);
    log_stage[0] = 0.0;
    double partition_previous = stage_partition(args, c, z, 0);
    for (int64_t stage = 0; stage + 1 < args.n_stages; ++stage) {
        // Log of the Saha factor.  A stage that the data does not have has
        // an infinite potential, which the clamp changes to -500
        double log_factor = ((log_2 - log_n_e) - log_thermal_volume)
                            - args.stage_potential[z * args.n_stages + stage] / kT;
        if (log_factor < -500.0) log_factor = -500.0;
        else if (log_factor > 500.0) log_factor = 500.0;
        const double partition_next = stage_partition(args, c, z, stage + 1);
        const double ratio = Kokkos::exp(log_factor) * (partition_next / partition_previous);
        const double ratio_safe = ratio < 1.0e-300 ? 1.0e-300 : ratio;
        log_stage[stage + 1] = log_stage[stage] + Kokkos::log(ratio_safe);
        partition_previous = partition_next;
    }
    double largest = -kInfinity;
    for (int64_t stage = 0; stage < args.n_stages; ++stage) {
        const double value = args.stage_allowed[z * args.n_stages + stage] ? log_stage[stage]
                                                                     : -kInfinity;
        log_stage[stage] = value;
        if (value > largest) largest = value;
    }
    const double shift = Kokkos::isinf(largest) ? 0.0 : largest;
    double sum = 0.0;
    for (int64_t stage = 0; stage < args.n_stages; ++stage)
        sum += Kokkos::exp(log_stage[stage] - shift);
    const double log_total = Kokkos::log(sum) + shift;
    double charge = 0.0;
    for (int64_t stage = 0; stage < args.n_stages; ++stage)
        charge += Kokkos::exp(log_stage[stage] - log_total) * (double)stage;
    return charge;
}

// Charge conservation residual: n_e minus the electrons that the Saha
// fractions release at that n_e
KOKKOS_INLINE_FUNCTION double charge_residual(const TeamMember &team,
                                              const AtomicElectronDensityArgs &args, int64_t c,
                                              double log_n_e_trial) {
    const double n_e = Kokkos::exp(log_n_e_trial);
    const double T_gas = args.T_gas[c];
    const double thermal_wavelength =
        args.h_planck / Kokkos::sqrt(2.0 * kPi * args.m_e * args.kB * T_gas);
    const double log_n_e = Kokkos::log(n_e < 1.0e-30 ? 1.0e-30 : n_e);
    const double log_thermal_volume = 3.0 * Kokkos::log(thermal_wavelength);
    const double kT = args.kB * T_gas;
    double n_e_from_ions = 0.0;
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, 0, args.n_elements),
        [&](const int64_t z, double &update) {
            update += args.n_element[c * args.n_elements + z]
                      * mean_charge(args, c, z, log_n_e, log_thermal_volume, kT);
        },
        n_e_from_ions);
    return n_e - n_e_from_ions;
}

static int64_t electron_density(const ExecSpace &exec, const AtomicElectronDensityArgs &arguments) {
    const AtomicElectronDensityArgs args = arguments;
    if (args.n_stages > kMaxStages)
        throw std::runtime_error("atomic_electron_density: more than 64 ion stages");
    if (args.n_cells == 0) return 1;
    // One team for each cell.  The sum of the residual across the elements
    // is a reduction of the team
    int team_size = 32;
    while (team_size < args.n_elements && team_size < 256) team_size *= 2;
    int64_t most_iterations = 0;
    Kokkos::parallel_reduce(
        "radpy_electron_density", TeamPolicy(exec, args.n_cells, team_size),
        KOKKOS_LAMBDA(const TeamMember &team, int64_t &largest) {
            const int64_t c = team.league_rank();
            auto residual = [&](double log_n_e) { return charge_residual(team, args, c, log_n_e); };
            const int64_t n_done = brent_solve(
                residual, args.log_n_e_low[c], args.log_n_e_high[c], args.max_iter,
                args.x_tolerance, args.residual_tolerance, args.boundary_tolerance,
                team.team_rank() == 0, args.log_n_e + c, args.flags + c * 8,
                args.diagnostics + c * 5);
            largest = largest > n_done ? largest : n_done;
        },
        Kokkos::Max<int64_t>(most_iterations));
    return most_iterations > 1 ? most_iterations : 1;
}

} // namespace radpy

extern "C" {

int atomic_electron_density(const AtomicElectronDensityArgs *arguments, int64_t *n_iterations,
                            void *stream) {
    return radpy::guarded(-1, [&]() {
        const int64_t n_iterations_max =
            radpy::electron_density(radpy::exec_for(stream), *arguments);
        if (n_iterations) *n_iterations = n_iterations_max;
        return 0;
    });
}

} // extern "C"
