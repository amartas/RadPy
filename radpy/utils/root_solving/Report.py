import logging
import torch as tch

_log = logging.getLogger("radpy")
# Kinds of problems in the last report of each quantity
_last_kinds = {}

def RootIsOk(flags):
    """
    (n_rows,) bool from the flags of a root solve.  A root is not ok only
    when the solver had a bracket and did not converge.
    """
    flag = flags.bool()
    bracketed, converged = flag[:, 0], flag[:, 1]
    at_boundary = flag[:, 2] | flag[:, 3]
    return ~bracketed | converged | at_boundary

def ReportRootSolve(label, reports, max_iter, x_tolerance):
    """
    Write a warning to the log when a root solve had rows without a normal
    root.  A report with the same kinds of problems as the last report for
    the same label is a debug record, so a run does not repeat the warning
    in each time step.

    Parameters
    ----------
    label : str
        Name of the quantity that the solver finds, for example "n_e".
    reports : list of RootReport
        One report for each block of cells.
    max_iter : int
        The iteration limit of the solver.
    x_tolerance : float
        The relative bracket width at convergence.

    Returns
    -------
    str or None
        The text of the warning, or None when all rows have a normal root.
    """
    if not reports:
        return None
    device = reports[0].flags.device
    flags = tch.cat([report.flags.to(device) for report in reports]).bool()
    diagnostics = tch.cat([report.diagnostics.to(device) for report in reports])
    n_iterations = max(report.n_iterations for report in reports)
    (bracketed, converged, root_at_low, root_at_high, clamp_low, clamp_high,
     not_finite_at_start, not_finite_in_iteration) = flags.unbind(1)
    residual_low, residual_high, bracket_low, bracket_high, residual_root = \
        diagnostics.unbind(1)
    n_rows = int(bracketed.numel())
    not_converged = bracketed & ~converged
    counts = dict(
        boundary=int((root_at_low | root_at_high).sum()),
        start=int(not_finite_at_start.sum()),
        iteration=int((not_finite_in_iteration & bracketed).sum()),
        low=int(clamp_low.sum()), high=int(clamp_high.sum()),
        not_converged=int(not_converged.sum()))
    if sum(counts.values()) == 0:
        _last_kinds.pop(label, None)
        return None
    lines = [f"Root solve for {label}: {n_rows} cells, "
             f"{n_iterations} of {max_iter} iterations."]
    if counts["boundary"] > 0:
        lines.append(
            f"  The root is at an end of the bracket for {counts['boundary']} cells "
            f"({int(root_at_low.sum())} at the low end, "
            f"{int(root_at_high.sum())} at the high end).")
    if counts["start"] > 0:
        lines.append(f"  The residual is not finite at an end of the bracket for "
                     f"{counts['start']} cells.")
    if counts["iteration"] > 0:
        lines.append(f"  The residual became not finite in an iteration for "
                     f"{counts['iteration']} cells.")
    for name, mask in (("low", clamp_low), ("high", clamp_high)):
        if counts[name] > 0:
            smallest = tch.minimum(residual_low[mask].abs(), residual_high[mask].abs())
            lines.append(
                f"  The solver set {counts[name]} cells to the {name} limit because "
                f"the bracket has no sign change (smallest |residual|: median "
                f"{float(smallest.median()):.2e}, maximum {float(smallest.max()):.2e}).")
    if counts["not_converged"] > 0:
        width = (bracket_high - bracket_low).abs()[not_converged]
        scale = (bracket_low.abs() + bracket_high.abs()).clamp_min(1.0)[not_converged]
        residual = residual_root[not_converged].abs()
        residual = residual[tch.isfinite(residual)]
        largest = f"{float(residual.max()):.2e}" if residual.numel() > 0 else "nan"
        lines.append(
            f"  The solver did not converge for {counts['not_converged']} cells "
            f"(largest relative width {float((width / scale).max()):.2e}, tolerance "
            f"{x_tolerance:.0e}, largest |residual| {largest}).")
    text = "\n".join(lines)
    # A run has one report for each time step.  The log gets a warning when
    # the kinds of problems of a quantity change, and a debug record for a
    # report with the same kinds as the report before it
    kinds = tuple(name for name, count in counts.items() if count > 0)
    if _last_kinds.get(label) == kinds:
        _log.debug(text)
    else:
        _log.warning(text)
    _last_kinds[label] = kinds
    return text
