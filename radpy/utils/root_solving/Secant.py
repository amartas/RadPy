import math
import torch as tch
from .Brent import RootReport

# A secant step smaller than this fraction of the tolerance completes a row
# at its last point with no more evaluations: the root is at that point to
# much better than the tolerance.  A step between this limit and the
# tolerance is taken, so the result has the accuracy of the secant step and
# not only the accuracy of the tolerance
_NEGLIGIBLE_STEP_FRACTION = 0.01
# For a row without a bracket: if the last step left more than this fraction
# of its residual, the next step is a minimum of two times the last step
_SLOW_STEP_FRACTION = 0.5

@tch.no_grad()
def SecantBracket(Residual, x_low, x_high, x_start, max_iter, x_tolerance,
                  first_step=0.1, max_step=math.log(10.0), residual_tolerance=0.0,
                  boundary_tolerance=1e-30, FirstStep=None):
    """
    Secant root solve with a bracket safeguard for each row in
    [x_low, x_high], from a start value, for a residual that increases with
    x.

    The first two evaluations are at x_start and at one step from x_start
    in the direction of the root.  Each subsequent iteration evaluates one
    point.  This point is the secant point through the last two points,
    limited to the bracket, or the middle of the bracket when the secant
    step did not decrease to half in two iterations (the rule of Brent
    1973).  Until a sign change gives a bracket, a step in the direction of
    the last step is a minimum of two times that step if that step left more
    than half of the residual.  Thus each step decreases the residual to
    half or has two times the length.  A row that is at an end of the
    interval, with a residual that points out of the interval, stays at that
    end (a clamped row).

    A row converges when the width of its bracket or its last secant step
    is less than x_tolerance times (|x_a| + |x_b|, 1 as a minimum), or when
    |residual| is less than residual_tolerance at a point, x_start
    included.  The result is the last point that the solver evaluated for
    each row, so the caller can use the state of that evaluation.

    Parameters
    ----------
    Residual : callable
        Residual(x, rows) -> (n,) residual at x for the rows `rows`, where x
        has one value for each of these rows.
    x_low, x_high : tch.Tensor
        (n_rows,) ends of the interval.
    x_start : tch.Tensor
        (n_rows,) start value.  The solver moves it into the interval.
    max_iter : int
        Largest number of evaluations after the first two.
    x_tolerance : float
        Relative width or step at convergence.
    first_step : float
        Length of the first step from x_start.
    max_step : float
        Largest step of a row without a bracket.
    residual_tolerance : float or tch.Tensor
        |residual| at convergence: one value, or (n_rows,).
    boundary_tolerance : float
        |residual| below which a point is the root.
    FirstStep : callable, optional
        FirstStep(residual at x_start) -> (n_rows,) length of the first
        step.  It replaces first_step for a caller that can estimate the
        distance to the root from the first residual.

    Returns
    -------
    x_root : tch.Tensor
        (n_rows,) the root, or the end of the interval for a clamped row.
    ok : tch.Tensor
        (n_rows,) bool.  It is true for a row that converged and for a
        clamped row.
    report : RootReport
        The diagnostics hold:

        - the residual at x_start
        - the residual at the second point
        - the bracket (or the last two points)
        - the residual at x_root

        A row that stays at x_start has no second point, and its second
        residual is the residual at x_start.
    """
    n_rows = x_start.numel()
    device = x_start.device
    all_rows = tch.arange(n_rows, device=device)
    infinity = float("inf")
    x_start = tch.minimum(tch.maximum(x_start, x_low), x_high)
    residual_tolerance = tch.as_tensor(residual_tolerance, device=device,
                                       dtype=x_start.dtype).expand(n_rows)
    residual_start = Residual(x_start, all_rows)
    is_finite_at_start = tch.isfinite(residual_start)
    x_last, residual_last = x_start.clone(), residual_start.clone()
    x_previous, residual_previous = x_start.clone(), residual_start.clone()
    residual_second = residual_start.clone()
    converged = ((residual_start.abs() <= boundary_tolerance)
                 | (residual_start.abs() <= residual_tolerance)) & is_finite_at_start
    bracketed = tch.zeros_like(converged)
    # The points of the bracket with a negative and with a positive residual
    x_negative = tch.full_like(x_start, -infinity)
    x_positive = tch.full_like(x_start, infinity)
    step_last = tch.full_like(x_start, infinity)
    step_before_last = tch.full_like(x_start, infinity)
    not_finite_in_iteration = tch.zeros_like(converged)
    # The second point is one step in the direction of the root.  A row that
    # is at the end of the interval in that direction stays there
    direction = -tch.sign(residual_start)
    step = first_step if FirstStep is None else FirstStep(residual_start)
    x_second = tch.minimum(tch.maximum(x_start + step * direction, x_low), x_high)
    is_at_end = (x_second == x_start) & ~converged & is_finite_at_start
    clamp_low = is_at_end & (residual_start > 0)
    clamp_high = is_at_end & (residual_start < 0)
    active = is_finite_at_start & ~converged & ~is_at_end
    rows = active.nonzero(as_tuple=False).squeeze(1)
    n_iterations = 0
    if rows.numel() > 0:
        residual = Residual(x_second[rows], rows)
        residual_second[rows] = residual
        x_previous[rows], residual_previous[rows] = x_start[rows], residual_start[rows]
        x_last[rows], residual_last[rows] = x_second[rows], residual
        not_finite = ~tch.isfinite(residual)
        not_finite_in_iteration[rows] = not_finite
        active[rows[not_finite]] = False
        sign_change = (residual * residual_start[rows] < 0) & ~not_finite
        rows_with_change = rows[sign_change]
        bracketed[rows_with_change] = True
        new_is_negative = residual[sign_change] < 0
        x_negative[rows_with_change] = tch.where(new_is_negative, x_second[rows_with_change],
                                                 x_start[rows_with_change])
        x_positive[rows_with_change] = tch.where(new_is_negative, x_start[rows_with_change],
                                                 x_second[rows_with_change])
        step_last[rows] = (x_second[rows] - x_start[rows]).abs()
        x_scale = (x_previous[rows].abs() + x_last[rows].abs()).clamp_min(1.0)
        width = tch.where(bracketed[rows], (x_positive[rows] - x_negative[rows]).abs(),
                          tch.full_like(x_scale, infinity))
        converged[rows] = ((width <= x_tolerance * x_scale)
                           | (residual.abs() <= residual_tolerance[rows])
                           | (residual.abs() <= boundary_tolerance)) & ~not_finite
    for iteration in range(max_iter):
        rows = (active & ~converged).nonzero(as_tuple=False).squeeze(1)
        if rows.numel() == 0:
            break
        x_a, residual_a = x_previous[rows], residual_previous[rows]
        x_b, residual_b = x_last[rows], residual_last[rows]
        has_bracket = bracketed[rows]
        d_residual = residual_b - residual_a
        dx = x_b - x_a
        slope_is_positive = (d_residual * dx) > 0
        x_secant = x_b - residual_b * dx / tch.where(d_residual != 0, d_residual,
                                                     tch.ones_like(d_residual))
        # A row with a bracket uses the secant point, limited to the bracket,
        # while its step continues to decrease, and the middle of the bracket
        # if not.  The limit prevents bisections after a point that noise put
        # out of the bracket.  A secant step below the tolerance means that
        # the last point is the root
        bracket_low = tch.minimum(x_negative[rows], x_positive[rows])
        bracket_high = tch.maximum(x_negative[rows], x_positive[rows])
        x_tolerance_rows = x_tolerance * (x_a.abs() + x_b.abs()).clamp_min(1.0)
        x_in_bracket = tch.minimum(tch.maximum(x_secant, bracket_low), bracket_high)
        step_decreases = (x_in_bracket - x_b).abs() <= 0.5 * step_before_last[rows]
        x_new_bracket = tch.where(slope_is_positive & step_decreases, x_in_bracket,
                                  0.5 * (bracket_low + bracket_high))
        step_is_negligible = (has_bracket & slope_is_positive & step_decreases
                              & ((x_in_bracket - x_b).abs()
                                 < _NEGLIGIBLE_STEP_FRACTION * x_tolerance_rows))
        converged[rows[step_is_negligible]] = True
        # A row without a bracket uses the secant step in the direction of
        # the root, limited to max_step and to the interval.  The secant step
        # is too short for a convex residual, so a step in the direction of a
        # slow step is a minimum of two times that step.  A step that removed
        # more than half of the residual is near the root, and a step of two
        # times its length would go far past the root
        step = tch.where(slope_is_positive, x_secant - x_b, -tch.sign(residual_b) * max_step)
        is_slow = ((step * (x_b - x_a) > 0)
                   & (residual_b.abs() > _SLOW_STEP_FRACTION * residual_a.abs()))
        step_doubled = tch.sign(step) * tch.maximum(step.abs(), 2.0 * step_last[rows])
        step = tch.where(is_slow, step_doubled, step).clamp(-max_step, max_step)
        x_new_free = tch.minimum(tch.maximum(x_b + step, x_low[rows]), x_high[rows])
        is_at_end = ~has_bracket & (x_new_free == x_b)
        clamp_low[rows[is_at_end & (residual_b > 0)]] = True
        clamp_high[rows[is_at_end & (residual_b < 0)]] = True
        active[rows[is_at_end]] = False
        x_new = tch.where(has_bracket, x_new_bracket, x_new_free)
        evaluate = ~is_at_end & ~step_is_negligible
        rows, x_new, x_b = rows[evaluate], x_new[evaluate], x_b[evaluate]
        residual_b, has_bracket = residual_b[evaluate], has_bracket[evaluate]
        if rows.numel() == 0:
            n_iterations = iteration + 1
            continue
        residual = Residual(x_new, rows)
        not_finite = ~tch.isfinite(residual)
        not_finite_in_iteration[rows] |= not_finite
        active[rows[not_finite]] = False
        is_new_bracket = ~has_bracket & (residual * residual_b < 0) & ~not_finite
        update = (has_bracket | is_new_bracket) & ~not_finite
        rows_update = rows[update]
        new_is_negative = residual[update] < 0
        x_negative[rows_update] = tch.where(
            new_is_negative, x_new[update],
            tch.where(is_new_bracket[update], x_b[update], x_negative[rows_update]))
        x_positive[rows_update] = tch.where(
            new_is_negative,
            tch.where(is_new_bracket[update], x_b[update], x_positive[rows_update]),
            x_new[update])
        bracketed[rows_update] = True
        step_size = (x_new - x_b).abs()
        step_before_last[rows] = step_last[rows]
        step_last[rows] = step_size
        x_previous[rows], residual_previous[rows] = x_b, residual_b
        x_last[rows], residual_last[rows] = x_new, residual
        x_scale = (x_b.abs() + x_new.abs()).clamp_min(1.0)
        width = tch.where(bracketed[rows], (x_positive[rows] - x_negative[rows]).abs(),
                          tch.full_like(x_scale, infinity))
        converged[rows] = ((width <= x_tolerance * x_scale)
                           | (step_size <= x_tolerance * x_scale)
                           | (residual.abs() <= residual_tolerance[rows])
                           | (residual.abs() <= boundary_tolerance)) & ~not_finite
        n_iterations = iteration + 1
    is_at_root = converged & (residual_last.abs() <= boundary_tolerance)
    root_at_low = is_at_root & (x_last == x_low)
    root_at_high = is_at_root & (x_last == x_high) & ~root_at_low
    ok = converged | clamp_low | clamp_high
    flags = tch.stack([bracketed, converged, root_at_low, root_at_high, clamp_low,
                       clamp_high, ~is_finite_at_start, not_finite_in_iteration],
                      dim=1).to(tch.int8)
    end_a = tch.where(bracketed, tch.minimum(x_negative, x_positive), x_previous)
    end_b = tch.where(bracketed, tch.maximum(x_negative, x_positive), x_last)
    diagnostics = tch.stack([residual_start, residual_second, end_a, end_b, residual_last],
                            dim=1)
    return x_last, ok, RootReport(flags, diagnostics, n_iterations)
