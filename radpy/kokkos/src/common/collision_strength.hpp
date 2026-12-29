#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>

namespace radpy {

// Upper node of the interval of a linear interpolation
KOKKOS_INLINE_FUNCTION int64_t interpolation_node(const double *node_values, int64_t n_nodes,
                                                  double value) {
    int64_t low = 0, high = n_nodes;
    while (low < high) {
        const int64_t middle = (low + high) / 2;
        if (node_values[middle] < value) low = middle + 1;
        else high = middle;
    }
    return low < 1 ? 1 : (low > n_nodes - 1 ? n_nodes - 1 : low);
}

// Effective Gaunt factor P(y) of van Regemorter (1962) with y = h nu / kT.
// The function interpolates log P in log y in his Table 2 and uses his
// limits below and above the table.  The argument structure has these fields:
// - gaunt_log_y: log y of the table
// - gaunt_log_P_neutral, gaunt_log_P_ion: log P of the table for neutral
//   atoms and for ions
// - n_gaunt: number of the points of the table
// - gaunt_y_low, gaunt_y_high: range of y in the table
// - sqrt3_over_2pi, euler_gamma: constants of the limit below the table
// - gaunt_P_high_neutral, gaunt_P_high_ion: constants of the limit above the
//   table
template <class Args>
KOKKOS_INLINE_FUNCTION double regemorter_gaunt(const Args &args, double h_nu_over_kT,
                                               bool is_neutral) {
    const double h_nu_over_kT_clamped =
        h_nu_over_kT < args.gaunt_y_low
            ? args.gaunt_y_low
            : (h_nu_over_kT > args.gaunt_y_high ? args.gaunt_y_high : h_nu_over_kT);
    const double log_y = Kokkos::log(h_nu_over_kT_clamped);
    const int64_t node = interpolation_node(args.gaunt_log_y, args.n_gaunt, log_y);
    const double weight = (log_y - args.gaunt_log_y[node - 1])
                          / (args.gaunt_log_y[node] - args.gaunt_log_y[node - 1]);
    const double *log_P = is_neutral ? args.gaunt_log_P_neutral : args.gaunt_log_P_ion;
    double gaunt = Kokkos::exp(log_P[node - 1] * (1.0 - weight) + log_P[node] * weight);
    if (h_nu_over_kT < args.gaunt_y_low)
        gaunt = args.sqrt3_over_2pi
                * (-args.euler_gamma - Kokkos::log(h_nu_over_kT < 1e-30 ? 1e-30 : h_nu_over_kT));
    if (h_nu_over_kT > args.gaunt_y_high)
        gaunt = is_neutral ? args.gaunt_P_high_neutral * Kokkos::rsqrt(h_nu_over_kT)
                           : args.gaunt_P_high_ion;
    return gaunt;
}

} // namespace radpy
