#pragma once
#include <cstdint>
#include <Kokkos_Core.hpp>

namespace radpy {

// Machine epsilon in the Brent tolerance
constexpr double kRootEpsilon = 2.220446049250313e-16;

// Positions in the flags of a root solve
enum RootFlag { ROOT_BRACKETED = 0, ROOT_CONVERGED, ROOT_AT_LOW, ROOT_AT_HIGH,
                ROOT_CLAMP_LOW, ROOT_CLAMP_HIGH, ROOT_BAD_START, ROOT_BAD_ITERATION };

// State of Brent's method.  The root is between best and opposite, and
// previous is the iterate before best
struct BrentState {
    double previous, best, opposite;
    double f_previous, f_best, f_opposite;
    double step_last, step_before_last;
    bool any_bad;
};

// Makes sure that the root is between best and opposite and that
// |f_best| <= |f_opposite|
KOKKOS_INLINE_FUNCTION void brent_arrange(BrentState &state) {
    if ((state.f_best > 0.0 && state.f_opposite > 0.0)
        || (state.f_best < 0.0 && state.f_opposite < 0.0)) {
        state.opposite = state.previous;
        state.f_opposite = state.f_previous;
        state.step_last = state.best - state.previous;
        state.step_before_last = state.step_last;
    }
    if (Kokkos::fabs(state.f_opposite) < Kokkos::fabs(state.f_best)) {
        state.previous = state.best;
        state.best = state.opposite;
        state.opposite = state.previous;
        state.f_previous = state.f_best;
        state.f_best = state.f_opposite;
        state.f_opposite = state.f_previous;
    }
}

// Half of the bracket width |opposite - best| at convergence
KOKKOS_INLINE_FUNCTION double brent_tolerance(const BrentState &state, double x_tolerance) {
    double x_scale = Kokkos::fabs(state.best) + Kokkos::fabs(state.opposite);
    if (x_scale < 1.0) x_scale = 1.0;
    return 2.0 * kRootEpsilon * Kokkos::fabs(state.best) + 0.5 * x_tolerance * x_scale;
}

// The next trial point.  It is one of these points:
// - the inverse quadratic interpolation through the three points
// - the secant while previous is opposite
// - the midpoint when one of those steps goes out of the bracket or decreases
//   too slowly (Brent 1973)
KOKKOS_INLINE_FUNCTION double brent_next(BrentState &state, double x_tolerance) {
    const double tolerance = brent_tolerance(state, x_tolerance);
    const double half_width = 0.5 * (state.opposite - state.best);
    bool bisect = true;
    if (Kokkos::fabs(state.step_before_last) >= tolerance
        && Kokkos::fabs(state.f_previous) > Kokkos::fabs(state.f_best)) {
        const double ratio_best_previous = state.f_best / state.f_previous;
        double step_numerator, step_denominator;
        if (state.previous == state.opposite) {
            step_numerator = 2.0 * half_width * ratio_best_previous;
            step_denominator = ratio_best_previous - 1.0;
        } else {
            const double ratio_previous_opposite = state.f_previous / state.f_opposite;
            const double ratio_best_opposite = state.f_best / state.f_opposite;
            step_numerator =
                ratio_best_previous
                * (ratio_previous_opposite * (ratio_best_opposite - ratio_previous_opposite)
                       * 2.0 * half_width
                   - (1.0 - ratio_best_opposite) * (state.best - state.previous));
            step_denominator = (ratio_previous_opposite - 1.0) * (ratio_best_opposite - 1.0)
                               * (ratio_best_previous - 1.0);
        }
        if (step_numerator < 0.0) {
            step_numerator = -step_numerator;
            step_denominator = -step_denominator;
        }
        const double limit_1 = 3.0 * half_width * step_denominator
                               - Kokkos::fabs(tolerance * step_denominator);
        const double limit_2 = Kokkos::fabs(state.step_before_last * step_denominator);
        if (2.0 * step_numerator < (limit_1 < limit_2 ? limit_1 : limit_2)) {
            state.step_before_last = state.step_last;
            state.step_last = step_numerator / step_denominator;
            bisect = false;
        }
    }
    if (bisect) {
        state.step_last = half_width;
        state.step_before_last = half_width;
    }
    // A step smaller than the tolerance cannot close the bracket
    const double step = Kokkos::fabs(state.step_last) > tolerance
                            ? state.step_last
                            : (half_width >= 0.0 ? tolerance : -tolerance);
    return state.best + step;
}

// Puts the new iterate in the bracket.  Returns true at convergence
KOKKOS_INLINE_FUNCTION bool brent_update(BrentState &state, double x_new, double f_new,
                                         double x_tolerance, double residual_tolerance) {
    state.any_bad = state.any_bad || !Kokkos::isfinite(f_new);
    state.previous = state.best;
    state.f_previous = state.f_best;
    state.best = x_new;
    state.f_best = f_new;
    brent_arrange(state);
    return (Kokkos::fabs(0.5 * (state.opposite - state.best))
            <= brent_tolerance(state, x_tolerance))
           || (Kokkos::fabs(state.f_best) <= residual_tolerance);
}

// Brent root solve of residual(x) on the bracket [x_low, x_high] of one
// cell.  The function returns the number of iterations and writes:
// - the root to *x_root
// - the 8 flags to flags
// - the 5 diagnostic values to diagnostics
//
// A cell with the same sign of the residual at the two ends gets x_low when
// the residual is positive, and x_high if not
template <class Residual>
KOKKOS_INLINE_FUNCTION int64_t brent_solve(const Residual &residual, double x_low, double x_high,
                                           int64_t max_iter, double x_tolerance,
                                           double residual_tolerance, double boundary_tolerance,
                                           bool write, double *x_root, int8_t *flags,
                                           double *diagnostics) {
    BrentState state;
    state.previous = x_low;
    state.best = x_high;
    state.f_previous = residual(x_low);
    state.f_best = residual(x_high);
    const double f_low = state.f_previous, f_high = state.f_best;
    const bool root_at_low = (Kokkos::fabs(f_low) <= boundary_tolerance) && Kokkos::isfinite(f_low);
    const bool root_at_high = (Kokkos::fabs(f_high) <= boundary_tolerance)
                              && Kokkos::isfinite(f_high) && !root_at_low;
    const bool at_boundary = root_at_low || root_at_high;
    const bool bracketed = ((f_low * f_high) < 0.0) && !at_boundary;
    const bool clamp_low = (!bracketed) && !at_boundary && (f_low >= 0.0);
    const bool clamp_high = (!bracketed) && !at_boundary && (f_low < 0.0);
    const bool bad_start = !(Kokkos::isfinite(f_low) && Kokkos::isfinite(f_high));
    double x_result = clamp_low ? x_low : x_high;
    if (root_at_low) x_result = x_low;
    if (root_at_high) x_result = x_high;
    double f_result = 0.0;
    double bracket_low = x_low, bracket_high = x_high;
    state.any_bad = false;
    int64_t n_done = 0;
    bool converged = false;
    if (bracketed) {
        state.opposite = state.best;
        state.f_opposite = state.f_best;
        state.step_last = 0.0;
        state.step_before_last = 0.0;
        brent_arrange(state);
        for (int64_t iteration = 0; iteration < max_iter; ++iteration) {
            const double x_trial = brent_next(state, x_tolerance);
            converged = brent_update(state, x_trial, residual(x_trial), x_tolerance,
                                     residual_tolerance);
            n_done = iteration + 1;
            if (converged) break;
        }
        x_result = state.best;
        f_result = state.f_best;
        bracket_low = state.best < state.opposite ? state.best : state.opposite;
        bracket_high = state.best < state.opposite ? state.opposite : state.best;
    }
    if (write) {
        flags[ROOT_BRACKETED] = bracketed;
        flags[ROOT_CONVERGED] = converged;
        flags[ROOT_AT_LOW] = root_at_low;
        flags[ROOT_AT_HIGH] = root_at_high;
        flags[ROOT_CLAMP_LOW] = clamp_low;
        flags[ROOT_CLAMP_HIGH] = clamp_high;
        flags[ROOT_BAD_START] = bad_start;
        flags[ROOT_BAD_ITERATION] = state.any_bad;
        diagnostics[0] = f_low;
        diagnostics[1] = f_high;
        diagnostics[2] = bracket_low;
        diagnostics[3] = bracket_high;
        diagnostics[4] = f_result;
        *x_root = x_result;
    }
    return bracketed ? n_done : 0;
}

} // namespace radpy
