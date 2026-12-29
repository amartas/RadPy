import torch as tch

# Largest number of elements of the (levels x frequencies) temporary tensors
_ELEMENT_BUDGET = 16 * 1024 * 1024

@tch.no_grad()
def BoundFreeSigma(atomic_data, table, nu, nu_threshold):
    """
    Photoionization cross sections of levels from the tables of the atomic
    data.  The function interpolates log(sigma) in log(nu) and continues a
    table above its last point with sigma ~ nu^-3.  A level without a table,
    or with a table of fewer than two points, gets zero.

    Parameters
    ----------
    atomic_data : AtomicData
    table : tch.Tensor
        (n_levels,) table of each level, or -1.
    nu : tch.Tensor
        (n_levels, n_nu) frequencies for each level [Hz].
    nu_threshold : tch.Tensor
        (n_levels,) threshold frequencies [Hz].

    Returns
    -------
    tch.Tensor
        (n_levels, n_nu) cross sections [cm^2].
    """
    tiny = 1e-300
    sigma = tch.zeros(nu.shape, device=nu.device, dtype=atomic_data.bound_free_sigma.dtype)
    has_table = table >= 0
    table_index = table.clamp_min(0)
    start = atomic_data.bound_free_start[table_index]
    table_length = tch.where(has_table, atomic_data.bound_free_start[table_index + 1] - start,
                             tch.zeros_like(start))
    # Tables with the same length go through one batch.  This prevents
    # padding of all tables to the longest table
    levels_per_chunk = max(1, _ELEMENT_BUDGET // max(1, nu.shape[1]))
    for length in tch.unique(table_length).tolist():
        if length < 2:
            continue
        all_rows = (table_length == length).nonzero(as_tuple=False).squeeze(1)
        for first in range(0, int(all_rows.numel()), levels_per_chunk):
            rows = all_rows[first:first + levels_per_chunk]
            point = start[rows][:, None] + tch.arange(length, device=nu.device)[None, :]
            table_nu = atomic_data.bound_free_nu[point]
            table_sigma = atomic_data.bound_free_sigma[point]
            nu_rows = nu[rows].contiguous()
            upper = tch.searchsorted(table_nu, nu_rows).clamp(1, length - 1)
            log_nu_low = tch.log(table_nu.gather(1, upper - 1).clamp_min(tiny))
            log_nu_high = tch.log(table_nu.gather(1, upper).clamp_min(tiny))
            log_sigma_low = tch.log(table_sigma.gather(1, upper - 1).clamp_min(tiny))
            log_sigma_high = tch.log(table_sigma.gather(1, upper).clamp_min(tiny))
            log_nu = tch.log(nu_rows.clamp_min(tiny))
            weight = ((log_nu - log_nu_low)
                      / (log_nu_high - log_nu_low).clamp_min(tiny)).clamp(0.0, 1.0)
            log_sigma = log_sigma_low + weight * (log_sigma_high - log_sigma_low)
            last_nu, last_sigma = table_nu[:, -1:], table_sigma[:, -1:]
            log_sigma = tch.where(
                nu_rows > last_nu,
                tch.log(last_sigma.clamp_min(tiny))
                - 3.0 * (log_nu - tch.log(last_nu.clamp_min(tiny))), log_sigma)
            below = (nu_rows < nu_threshold[rows][:, None]) | (nu_rows < 0.9 * table_nu[:, :1])
            sigma[rows] = tch.where(below, tch.zeros_like(log_sigma), tch.exp(log_sigma))
    return sigma
