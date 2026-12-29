from dataclasses import dataclass
import torch as tch

# Machine epsilon in the tolerance.  The Kokkos root solvers use the same
# value
ROOT_EPSILON = 2.220446049250313e-16

@dataclass
class RootReport:
    """
    Record of one root solve for ReportRootSolve.

    Attributes
    ----------
    flags : tch.Tensor
        (n_rows, 8) int8.  The columns are:

        - 0: bracketed
        - 1: converged
        - 2: root at the low end
        - 3: root at the high end
        - 4: clamped to the low end
        - 5: clamped to the high end
        - 6: residual not finite at the start
        - 7: residual not finite in an iteration
    diagnostics : tch.Tensor
        (n_rows, 5).  The columns are:

        - 0: residual at the low end
        - 1: residual at the high end
        - 2: low end of the last bracket
        - 3: high end of the last bracket
        - 4: residual at the root
    n_iterations : int
        The largest number of iterations that a row used.
    """
    flags: tch.Tensor
    diagnostics: tch.Tensor
    n_iterations: int

@dataclass
class _BrentState:
    x_previous: tch.Tensor           # the iterate before x_best
    x_best: tch.Tensor               # the iterate with the smallest |residual|
    x_opposite: tch.Tensor           # the bracket end across the root from x_best
    residual_previous: tch.Tensor
    residual_best: tch.Tensor
    residual_opposite: tch.Tensor
    step_last: tch.Tensor
    step_before_last: tch.Tensor

    def Where(self, mask, other):
        """Take the rows of this state where `mask` is true, else `other`."""
        names = self.__dataclass_fields__
        return _BrentState(*(tch.where(mask, getattr(self, name), getattr(other, name))
                             for name in names))

# Half of the bracket width |x_opposite - x_best| at convergence
def _Tolerance(x_best, x_opposite, x_tolerance):
    return (2.0 * ROOT_EPSILON * x_best.abs()
            + 0.5 * x_tolerance * (x_best.abs() + x_opposite.abs()).clamp_min(1.0))

# Makes sure that the root is between x_best and x_opposite, and that
# |residual_best| <= |residual_opposite|
def _Arrange(state):
    same_sign = (((state.residual_best > 0) & (state.residual_opposite > 0))
                 | ((state.residual_best < 0) & (state.residual_opposite < 0)))
    x_opposite = tch.where(same_sign, state.x_previous, state.x_opposite)
    residual_opposite = tch.where(same_sign, state.residual_previous,
                                  state.residual_opposite)
    step_last = tch.where(same_sign, state.x_best - state.x_previous, state.step_last)
    step_before_last = tch.where(same_sign, step_last, state.step_before_last)
    swap = residual_opposite.abs() < state.residual_best.abs()
    return _BrentState(
        x_previous=tch.where(swap, state.x_best, state.x_previous),
        x_best=tch.where(swap, x_opposite, state.x_best),
        x_opposite=tch.where(swap, state.x_best, x_opposite),
        residual_previous=tch.where(swap, state.residual_best, state.residual_previous),
        residual_best=tch.where(swap, residual_opposite, state.residual_best),
        residual_opposite=tch.where(swap, state.residual_best, residual_opposite),
        step_last=step_last, step_before_last=step_before_last)

# The next trial point.  It comes from the inverse quadratic interpolation
# through the three points, or from the secant while x_previous is
# x_opposite.  The midpoint replaces a step that goes out of the bracket or
# that decreases too slowly (Brent 1973)
def _NextPoint(state, x_tolerance):
    tolerance = _Tolerance(state.x_best, state.x_opposite, x_tolerance)
    half_width = 0.5 * (state.x_opposite - state.x_best)
    ratio_best_previous = state.residual_best / state.residual_previous
    ratio_previous_opposite = state.residual_previous / state.residual_opposite
    ratio_best_opposite = state.residual_best / state.residual_opposite
    is_secant = state.x_previous == state.x_opposite
    numerator = tch.where(
        is_secant, 2.0 * half_width * ratio_best_previous,
        ratio_best_previous
        * (ratio_previous_opposite * (ratio_best_opposite - ratio_previous_opposite)
           * 2.0 * half_width
           - (1.0 - ratio_best_opposite) * (state.x_best - state.x_previous)))
    denominator = tch.where(
        is_secant, ratio_best_previous - 1.0,
        (ratio_previous_opposite - 1.0) * (ratio_best_opposite - 1.0)
        * (ratio_best_previous - 1.0))
    denominator = tch.where(numerator < 0, -denominator, denominator)
    numerator = numerator.abs()
    limit = tch.minimum(3.0 * half_width * denominator - (tolerance * denominator).abs(),
                        (state.step_before_last * denominator).abs())
    interpolate = ((state.step_before_last.abs() >= tolerance)
                   & (state.residual_previous.abs() > state.residual_best.abs())
                   & (2.0 * numerator < limit))
    step_before_last = tch.where(interpolate, state.step_last, half_width)
    step_last = tch.where(interpolate, numerator / denominator, half_width)
    # A step smaller than the tolerance cannot close the bracket
    step = tch.where(step_last.abs() > tolerance, step_last,
                     tch.where(half_width >= 0, tolerance, -tolerance))
    trial = _BrentState(state.x_previous, state.x_best, state.x_opposite,
                        state.residual_previous, state.residual_best,
                        state.residual_opposite, step_last, step_before_last)
    return state.x_best + step, trial

def Brent(Residual, x_low, x_high, max_iter, x_tolerance, residual_tolerance=0.0,
          boundary_tolerance=1e-30):
    """
    Brent root solve on one bracket [x_low, x_high] for each row.

    This is the torch equivalent of the Kokkos root solvers.  It makes one
    evaluation of the residual in each iteration and uses the same
    convergence test and the same flags.

    Parameters
    ----------
    Residual : callable
        Residual(x) -> (n_rows,) residual of each row at x.  A row that is
        complete gets its final x.
    x_low, x_high : tch.Tensor
        (n_rows,) ends of the bracket.
    max_iter : int
        Largest number of iterations.
    x_tolerance : float
        Relative width of the bracket at convergence.
    residual_tolerance : float
        |residual| at convergence.
    boundary_tolerance : float
        |residual| at an end of the bracket below which that end is the
        root.

    Returns
    -------
    x_root : tch.Tensor
        (n_rows,) the root.  A row with the same sign of the residual at the
        two ends gets x_low when the residual is positive, and x_high if not.
    ok : tch.Tensor
        (n_rows,) bool.  It is true for:

        - a row that converged
        - a row with a root at an end
        - a row with no bracket (a clamped row)
    report : RootReport
    """
    residual_low, residual_high = Residual(x_low), Residual(x_high)
    is_finite = tch.isfinite(residual_low) & tch.isfinite(residual_high)
    root_at_low = (residual_low.abs() <= boundary_tolerance) & tch.isfinite(residual_low)
    root_at_high = ((residual_high.abs() <= boundary_tolerance)
                    & tch.isfinite(residual_high) & ~root_at_low)
    at_boundary = root_at_low | root_at_high
    bracketed = (residual_low * residual_high < 0) & ~at_boundary
    clamp_low = ~bracketed & ~at_boundary & (residual_low >= 0)
    clamp_high = ~bracketed & ~at_boundary & (residual_low < 0)
    x_fallback = tch.where(clamp_low | root_at_low, x_low, x_high)
    zero = tch.zeros_like(x_low)
    state = _Arrange(_BrentState(x_low, x_high, x_high, residual_low, residual_high,
                                 residual_high, zero, zero))
    converged = tch.zeros_like(bracketed)
    not_finite_in_iteration = tch.zeros_like(bracketed)
    n_iterations = 0
    for iteration in range(max_iter):
        active = bracketed & ~converged
        if not bool(active.any()):
            break
        x_trial, trial = _NextPoint(state, x_tolerance)
        x_trial = tch.where(active, x_trial, tch.where(bracketed, state.x_best, x_fallback))
        residual_trial = Residual(x_trial)
        not_finite_in_iteration |= active & ~tch.isfinite(residual_trial)
        updated = _Arrange(_BrentState(
            trial.x_best, x_trial, trial.x_opposite, trial.residual_best,
            residual_trial, trial.residual_opposite, trial.step_last,
            trial.step_before_last))
        state = updated.Where(active, state)
        half_width = (0.5 * (state.x_opposite - state.x_best)).abs()
        done = ((half_width <= _Tolerance(state.x_best, state.x_opposite, x_tolerance))
                | (state.residual_best.abs() <= residual_tolerance))
        converged |= active & done
        n_iterations = iteration + 1
    x_root = tch.where(bracketed, state.x_best, x_fallback)
    residual_root = tch.where(bracketed, state.residual_best, zero)
    bracket_low = tch.where(bracketed, tch.minimum(state.x_best, state.x_opposite), x_low)
    bracket_high = tch.where(bracketed, tch.maximum(state.x_best, state.x_opposite), x_high)
    ok = ~bracketed | converged | at_boundary
    flags = tch.stack([bracketed, converged, root_at_low, root_at_high, clamp_low,
                       clamp_high, ~is_finite, not_finite_in_iteration], dim=1).to(tch.int8)
    diagnostics = tch.stack([residual_low, residual_high, bracket_low, bracket_high,
                             residual_root], dim=1)
    return x_root, ok, RootReport(flags, diagnostics, n_iterations)
