#include <cstdint>
#include <Kokkos_Core.hpp>
#include "exec_space.hpp"
#include "radpy_nlte.h"

namespace radpy {

// The four sums of one grid point of the march (radpy_nlte.h)
struct SpencerFanoSums {
    double net_ionization, excitation_above, excitation_here, ionization_here;
    KOKKOS_INLINE_FUNCTION SpencerFanoSums &operator+=(const SpencerFanoSums &other) {
        net_ionization += other.net_ionization;
        excitation_above += other.excitation_above;
        excitation_here += other.excitation_here;
        ionization_here += other.ionization_here;
        return *this;
    }
};

} // namespace radpy

namespace Kokkos {
template <>
struct reduction_identity<radpy::SpencerFanoSums> {
    KOKKOS_FORCEINLINE_FUNCTION static radpy::SpencerFanoSums sum() {
        return radpy::SpencerFanoSums{0.0, 0.0, 0.0, 0.0};
    }
};
} // namespace Kokkos

namespace radpy {

using SpencerFanoTeamPolicy = Kokkos::TeamPolicy<ExecSpace, Kokkos::IndexType<int64_t>>;
using SpencerFanoTeam = SpencerFanoTeamPolicy::member_type;

static constexpr int kSpencerFanoTeamSize = 256;

// The value in the range [lower_limit, upper_limit].  A value that is not a
// number stays not a number, as for the clamp of torch
KOKKOS_INLINE_FUNCTION double in_range(double value, double lower_limit, double upper_limit) {
    return value < lower_limit ? lower_limit : (value > upper_limit ? upper_limit : value);
}

// Probability that the energy of the secondary electron is less than `share`
// times its largest value, from one row of secondary_cdf.  The share grid is
// 0 and then points with equal steps in log10(share).  The interpolation is
// linear in the share between the first two points and linear in
// log10(share) above them.  The result is zero for a share that is not in
// the range (0, 1]
KOKKOS_INLINE_FUNCTION double secondary_cdf_at(const double *cdf_row,
                                               const double *share_plus_one,
                                               const double *log10_share, int64_t n_share,
                                               double share) {
    const double u = 1.0 + share;
    if (!(u > share_plus_one[0] && u <= share_plus_one[n_share - 1])) return 0.0;
    if (u < share_plus_one[1]) {
        const double weight = in_range(
            (u - share_plus_one[0]) / (share_plus_one[1] - share_plus_one[0]), 0.0, 1.0);
        return cdf_row[0] * (1.0 - weight) + cdf_row[1] * weight;
    }
    const double log10_value =
        Kokkos::log10(in_range(u, share_plus_one[1], share_plus_one[n_share - 1]) - 1.0);
    // First point of log10_share that is not less than the value
    int64_t low = 0, high = n_share - 1;
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        if (log10_share[middle] < log10_value) low = middle + 1;
        else high = middle;
    }
    const int64_t node = low < 1 ? 1 : (low > n_share - 2 ? n_share - 2 : low);
    const double weight = in_range((log10_value - log10_share[node - 1])
                                       / (log10_share[node] - log10_share[node - 1]),
                                   0.0, 1.0);
    return cdf_row[node] * (1.0 - weight) + cdf_row[node + 1] * weight;
}

// Fills ionization_kernel[point, ion, m] for the grid points
// k = k_first - point of one launch and the points m > k:
//     ionization_sigma(E_m) * trapezoid_weight_m * (P_secondary - P_primary)
// The array is the same for all cells
static void fill_ionization_kernel(const ExecSpace &exec, const NlteSpencerFanoArgs args,
                                   int64_t k_first, int64_t n_points) {
    const int64_t n_energy = args.n_energy, n_ions = args.n_ions, n_share = args.n_share;
    Kokkos::parallel_for(
        "radpy_nlte_spencer_fano_ionization",
        RangePolicy(exec, 0, n_points * n_ions * n_energy),
        KOKKOS_LAMBDA(const int64_t index) {
            const int64_t m = index % n_energy, point_ion = index / n_energy;
            const int64_t ion = point_ion % n_ions, k = k_first - point_ion / n_ions;
            if (m <= k) return;
            const double energy_k = args.energy[k];
            // Largest energy of the secondary electron
            const double secondary_max = 0.5 * args.energy_available[ion * n_energy + m];
            // The secondary electron starts above E_k when its energy is more
            // than E_k.  The primary electron keeps E_m - potential - secondary
            // energy, so it goes below E_k when the secondary electron has more
            // than E_m - potential - E_k
            const double share_secondary = in_range(energy_k / secondary_max, 0.0, 1.0);
            const double share_primary = in_range(
                (args.energy[m] - args.ionization_potential[ion] - energy_k) / secondary_max,
                0.0, 1.0);
            const double *cdf_row = args.secondary_cdf + (ion * n_energy + m) * n_share;
            const double P_secondary = 1.0 - secondary_cdf_at(
                cdf_row, args.share_plus_one, args.log10_share, n_share, share_secondary);
            const double P_primary = 1.0 - secondary_cdf_at(
                cdf_row, args.share_plus_one, args.log10_share, n_share, share_primary);
            args.ionization_kernel[index] = args.ionization_sigma[ion * n_energy + m]
                                            * args.trapezoid_weight[m]
                                            * (P_secondary - P_primary);
        });
}

// One team for each cell goes down through the grid points of one launch.  At
// each point k, the team computes y_k from the sums across the points above
// k, the ions, and the bins, and then it adds the segment k to the cumulative
// integral of each bin
static void march_cells(const ExecSpace &exec, const NlteSpencerFanoArgs args, int64_t k_first,
                        int64_t n_points) {
    const int64_t n_energy = args.n_energy, n_ions = args.n_ions, n_bins = args.n_bins;
    Kokkos::parallel_for(
        "radpy_nlte_spencer_fano_march",
        SpencerFanoTeamPolicy(exec, args.n_cells, kSpencerFanoTeamSize),
        KOKKOS_LAMBDA(const SpencerFanoTeam &team) {
            const int64_t cell = team.league_rank();
            double *y = args.degradation_spectrum + cell * n_energy;
            double *cumulative = args.bin_cumulative + cell * n_bins * n_energy;
            const double *bin_sigma = args.bin_sigma + cell * n_bins * n_energy;
            const double *n_ion = args.n_ion + cell * n_ions;
            for (int64_t point = 0; point < n_points; ++point) {
                const int64_t k = k_first - point, k_above = k + 1;
                const int64_t n_above = n_energy - k_above;
                const double segment_width = args.segment_width[k];
                const double *kernel = args.ionization_kernel + point * n_ions * n_energy;
                SpencerFanoSums sums;
                Kokkos::parallel_reduce(
                    Kokkos::TeamThreadRange(team, n_above + n_ions + n_bins),
                    [&](int64_t index, SpencerFanoSums &update) {
                        if (index < n_above) {
                            const int64_t m = k_above + index;
                            double kernel_m = 0.0;
                            for (int64_t ion = 0; ion < n_ions; ++ion)
                                kernel_m += kernel[ion * n_energy + m] * n_ion[ion];
                            update.net_ionization += y[m] * kernel_m;
                        } else if (index < n_above + n_ions) {
                            const int64_t ion = index - n_above;
                            update.ionization_here +=
                                n_ion[ion] * args.ionization_sigma[ion * n_energy + k];
                        } else {
                            const int64_t bin = index - n_above - n_ions;
                            const int64_t window = bin * (n_energy - 1) + k;
                            const double *bin_cumulative = cumulative + bin * n_energy;
                            const int64_t top = args.window_top_segment[window];
                            const double top_weight = args.window_top_weight[window];
                            const double above_top = bin_cumulative[top + 1] * (1.0 - top_weight)
                                                     + bin_cumulative[top] * top_weight;
                            if (args.bin_energy[bin] <= args.energy[k]) {
                                // The window starts at E_k
                                update.excitation_above +=
                                    args.first_segment_weight_above[window] * y[k_above]
                                        * bin_sigma[bin * n_energy + k_above]
                                    + (bin_cumulative[k_above] - above_top);
                                update.excitation_here += args.first_segment_weight[window]
                                                          * bin_sigma[bin * n_energy + k];
                            } else {
                                // The window starts at the energy of the bin,
                                // which is above E_k
                                const int64_t bottom = args.window_bottom_segment[window];
                                const double bottom_weight = args.window_bottom_weight[window];
                                update.excitation_above +=
                                    bin_cumulative[bottom + 1] * (1.0 - bottom_weight)
                                    + bin_cumulative[bottom] * bottom_weight - above_top;
                            }
                        }
                    },
                    Kokkos::Sum<SpencerFanoSums>(sums));
                double y_k = (args.source_above[k] + sums.net_ionization - sums.excitation_above)
                             / (args.loss_function[cell * n_energy + k] + sums.excitation_here
                                + sums.ionization_here * (0.5 * segment_width));
                y_k = y_k < 0.0 ? 0.0 : y_k;
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, n_bins), [&](int64_t bin) {
                    const double *sigma = bin_sigma + bin * n_energy;
                    cumulative[bin * n_energy + k] =
                        cumulative[bin * n_energy + k_above]
                        + 0.5 * segment_width * (y_k * sigma[k] + y[k_above] * sigma[k_above]);
                });
                Kokkos::single(Kokkos::PerTeam(team), [&]() { y[k] = y_k; });
                team.team_barrier();
            }
        });
}

} // namespace radpy

extern "C" {

int nlte_spencer_fano(const NlteSpencerFanoArgs *arguments, void *stream) {
    return radpy::guarded(-1, [&]() {
        radpy::ExecSpace &exec = radpy::exec_for(stream);
        if (arguments->n_cells > 0 && arguments->n_energy > 1) {
            const int64_t n_points_per_launch =
                arguments->n_points_per_launch > 0 ? arguments->n_points_per_launch : 1;
            for (int64_t k_first = arguments->n_energy - 2; k_first >= 0;
                 k_first -= n_points_per_launch) {
                const int64_t n_points =
                    n_points_per_launch < k_first + 1 ? n_points_per_launch : k_first + 1;
                if (arguments->n_ions > 0)
                    radpy::fill_ionization_kernel(exec, *arguments, k_first, n_points);
                radpy::march_cells(exec, *arguments, k_first, n_points);
            }
        }
        return 0;
    });
}

} // extern "C"
