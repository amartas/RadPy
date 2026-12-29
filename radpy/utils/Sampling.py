import math
import torch as tch
from .. import settings as stg

def IsotropicDirections(n_samples, device=None, dtype=None):
    """
    (n_samples, 3) unit vectors with an isotropic distribution.

    The polar cosine is uniform in [-1, 1] and the azimuth is uniform in
    [0, 2 pi) (https://mathworld.wolfram.com/SpherePointPicking.html).
    """
    device = stg.ResolveDevice(device)
    dtype = dtype or stg.DTYPE
    cos_polar = 2.0 * tch.rand(n_samples, device=device, dtype=dtype) - 1.0
    sin_polar = tch.sqrt((1.0 - cos_polar * cos_polar).clamp_min(0.0))
    azimuth = 2.0 * math.pi * tch.rand(n_samples, device=device, dtype=dtype)
    return tch.stack((sin_polar * tch.cos(azimuth), sin_polar * tch.sin(azimuth),
                      cos_polar), dim=1)

def SampleOpticalDepth(n_samples, device=None, dtype=None):
    """(n_samples,) optical depths to the next interaction, -ln(u)."""
    device = stg.ResolveDevice(device)
    dtype = dtype or stg.DTYPE
    uniform = tch.rand(n_samples, device=device, dtype=dtype).clamp_min(1e-300)
    return -tch.log(uniform)

def SampleCumulativeRows(cumulative, row_index, uniform):
    """
    Sample one column for each entry of `row_index` from the rows of a
    cumulative table.

    The function adds an offset to each row, so that one sorted search finds
    the columns of all rows.

    Parameters
    ----------
    cumulative : tch.Tensor
        (n_rows, n_columns) cumulative sums along the columns.  The last
        column is the row total.
    row_index : tch.Tensor
        (N,) row of each sample.
    uniform : tch.Tensor
        (N,) uniform random numbers in [0, 1).

    Returns
    -------
    tch.Tensor
        (N,) column index of each sample.
    """
    n_rows, n_columns = cumulative.shape
    row_total = cumulative[:, -1]
    largest_total = float(row_total.max().clamp_min(1e-300))
    row_offset = largest_total * tch.arange(n_rows, device=cumulative.device,
                                            dtype=cumulative.dtype)
    shifted = (cumulative + row_offset[:, None]).reshape(-1).contiguous()
    target = uniform.to(cumulative.dtype) * row_total[row_index] + row_offset[row_index]
    column = tch.searchsorted(shifted, target) - row_index * n_columns
    # A cumulative row that saturates can round the index past the last column
    return column.clamp(min=0, max=n_columns - 1)
