import math
import torch as tch
from . import settings as stg

SPACINGS = ("log", "linear")

class SpectrumGrid:
    """
    Frequency grid.

    All code that uses a grid must read nu_edges and must not assume a
    spacing.

    Parameters
    ----------
    nu_min, nu_max : float
        First and last bin edges [Hz].
    n_bins : int
        Number of bins.
    spacing : str
        "log" for edges with a constant ratio, or "linear" for edges with a
        constant difference.
    device : torch device, optional

    Attributes
    ----------
    nu_edges : tch.Tensor
        (n_bins + 1,) bin edges [Hz].
    nu : tch.Tensor
        (n_bins,) bin centers [Hz].  This is the geometric mean of the edges
        for the "log" spacing and the arithmetic mean for "linear".
    dnu : tch.Tensor
        (n_bins,) bin widths [Hz].
    """

    def __init__(self, nu_min, nu_max, n_bins, spacing="log", device=None):
        if spacing not in SPACINGS:
            raise ValueError(f"The spacing must be one of {SPACINGS}, but it is "
                             f"{spacing!r}.")
        if not (nu_min > 0.0 and nu_max > nu_min):
            raise ValueError(f"The grid needs 0 < nu_min < nu_max, but nu_min is "
                             f"{nu_min} and nu_max is {nu_max}.")
        if int(n_bins) < 1:
            raise ValueError(f"The grid needs one or more bins, but n_bins is {n_bins}.")
        self.device = stg.ResolveDevice(device)
        self.dtype = stg.DTYPE
        self.nu_min = float(nu_min)
        self.nu_max = float(nu_max)
        self.n_bins = int(n_bins)
        self.spacing = spacing
        if spacing == "log":
            self.nu_edges = tch.logspace(math.log10(nu_min), math.log10(nu_max),
                                         self.n_bins + 1, device=self.device,
                                         dtype=self.dtype)
            self.nu = tch.sqrt(self.nu_edges[:-1] * self.nu_edges[1:])
        else:
            self.nu_edges = tch.linspace(nu_min, nu_max, self.n_bins + 1,
                                         device=self.device, dtype=self.dtype)
            self.nu = 0.5 * (self.nu_edges[:-1] + self.nu_edges[1:])
        self.dnu = self.nu_edges[1:] - self.nu_edges[:-1]
        self._copies = {self.device: self}

    def To(self, device):
        """The same grid on a different device.  The grid keeps each copy."""
        device = tch.device(device)
        copy = self._copies.get(device)
        if copy is None:
            copy = object.__new__(SpectrumGrid)
            copy.__dict__.update(self.__dict__)
            copy.device = device
            copy.nu_edges = self.nu_edges.to(device)
            copy.nu = self.nu.to(device)
            copy.dnu = self.dnu.to(device)
            self._copies[device] = copy
        return copy

    def FindBin(self, nu):
        """
        Bin index of each frequency.  A frequency below the grid gives -1,
        and a frequency above the grid gives n_bins.
        """
        return (tch.bucketize(nu, self.nu_edges) - 1).clamp(-1, self.n_bins)

    def SampleInBin(self, bin_index, uniform):
        """
        Frequency in each bin from a uniform random number in [0, 1).  The
        distribution in a bin is uniform in frequency.
        """
        bin_index = bin_index.clamp(0, self.n_bins - 1)
        nu_low = self.nu_edges[bin_index]
        nu_high = self.nu_edges[bin_index + 1]
        return nu_low + uniform * (nu_high - nu_low)
