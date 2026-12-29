import math
import numpy as np
import torch as tch

TIME_BINNINGS = (None, "linear", "log")
PHI_BINNINGS = ("angle", "cos")

class Observer:
    """
    Radiation that escaped through the open borders of the mesh, in the bins
    of a cube.

    The cube has these axes:

    1. observer time
    2. polar angle phi of the escape direction from +z
    3. azimuth theta of the escape direction from +x
    4. frequency in the lab frame

    Each transport method adds its escaped radiation to the same cube.

    Parameters
    ----------
    spectrum : SpectrumGrid
        Frequency bins of the cube.
    time_binning : str, optional
        The type of the time bins:

        - None for one time bin that holds all times
        - "linear" for bins of the constant width `dt_bin`
        - "log" for bins with the constant ratio 1 + dt_fraction
    t_min : float, optional
        First edge of the time bins [s].  "log" needs t_min > 0.
    t_max : float, optional
        End of the time range [s].  Without it, the cube gets more time bins
        when radiation arrives after the last bin.
    dt_bin : float, optional
        Width of the "linear" time bins [s].
    dt_fraction : float, optional
        Width of a "log" time bin as a fraction of its start time.
    n_phi, n_theta : int
        Number of bins in the polar angle and in the azimuth.
    phi_binning : str
        "angle" for bins of equal width in phi, or "cos" for bins of equal
        solid angle.
    keep_packets : bool
        Keep the escaped packets in host memory (observer.packets).

    Attributes
    ----------
    E_escaped : float
        Energy of all escaped packets [erg], which includes packets that are
        not in the range of the cube.
    n_escaped : int
        Number of all escaped packets.
    packets : list of Packets
        The escaped packets on the host, when `keep_packets` is True.
    """

    def __init__(self, spectrum, time_binning=None, t_min=None, t_max=None, dt_bin=None,
                 dt_fraction=None, n_phi=1, n_theta=1, phi_binning="angle",
                 keep_packets=False):
        if time_binning not in TIME_BINNINGS:
            raise ValueError(f"time_binning must be one of {TIME_BINNINGS}, but it is "
                             f"{time_binning!r}.")
        if phi_binning not in PHI_BINNINGS:
            raise ValueError(f"phi_binning must be one of {PHI_BINNINGS}, but it is "
                             f"{phi_binning!r}.")
        if int(n_phi) < 1 or int(n_theta) < 1:
            raise ValueError("n_phi and n_theta must be 1 or more.")
        self.time_binning = time_binning
        self.t_min = None if t_min is None else float(t_min)
        self.t_max = None if t_max is None else float(t_max)
        self.dt_bin = None
        self.dt_fraction = None
        if time_binning is None:
            self.n_t = 1
        else:
            if t_min is None:
                raise ValueError(f"The {time_binning} time bins need t_min.")
            if t_max is not None and self.t_max <= self.t_min:
                raise ValueError(f"t_max ({t_max}) must be more than t_min ({t_min}).")
            if time_binning == "linear":
                if dt_bin is None or not float(dt_bin) > 0.0:
                    raise ValueError(f"The linear time bins need dt_bin > 0, but it is "
                                     f"{dt_bin}.")
                self.dt_bin = float(dt_bin)
            else:
                if not self.t_min > 0.0:
                    raise ValueError(f"The log time bins need t_min > 0, but it is {t_min}.")
                if dt_fraction is None or not 0.0 < float(dt_fraction) < 1.0:
                    raise ValueError(f"The log time bins need dt_fraction in (0, 1), but "
                                     f"it is {dt_fraction}.")
                self.dt_fraction = float(dt_fraction)
            self.n_t = self._BinsFor(self.t_max) if self.t_max is not None else 1
        self.grows = time_binning is not None and self.t_max is None
        self.n_phi, self.n_theta = int(n_phi), int(n_theta)
        self.phi_binning = phi_binning
        self.angular = self.n_phi > 1 or self.n_theta > 1
        if phi_binning == "cos":
            cos_edges = np.linspace(1.0, -1.0, self.n_phi + 1)
            self.phi_edges = np.arccos(cos_edges)
            self.phi_centers = np.arccos(0.5 * (cos_edges[:-1] + cos_edges[1:]))
        else:
            self.phi_edges = np.linspace(0.0, np.pi, self.n_phi + 1)
            self.phi_centers = 0.5 * (self.phi_edges[:-1] + self.phi_edges[1:])
        self.theta_edges = np.linspace(0.0, 2.0 * np.pi, self.n_theta + 1)
        self.theta_centers = 0.5 * (self.theta_edges[:-1] + self.theta_edges[1:])
        # Solid angle of each direction bin [sr]
        self.solid_angle = ((np.cos(self.phi_edges[:-1]) - np.cos(self.phi_edges[1:]))[:, None]
                            * np.diff(self.theta_edges)[None, :])
        self.spectrum = spectrum
        self.nu = spectrum.nu.detach().cpu().numpy().astype(np.float64)
        self.nu_edges = spectrum.nu_edges.detach().cpu().numpy().astype(np.float64)
        self.dnu = spectrum.dnu.detach().cpu().numpy().astype(np.float64)
        self.n_nu = int(self.nu.size)
        self.keep_packets = bool(keep_packets)
        self.packets = []
        self.E_escaped = 0.0
        self.n_escaped = 0
        self.n_binned = 0
        self._cubes = {}

    def _BinsFor(self, t_observed):
        """Number of time bins from t_min that hold the time t."""
        if self.time_binning == "linear":
            return max(1, int(math.ceil((t_observed - self.t_min) / self.dt_bin)))
        return max(1, int(math.ceil(math.log(t_observed / self.t_min)
                                    / math.log(1.0 + self.dt_fraction))))

    @property
    def shape(self):
        return (self.n_t, self.n_phi, self.n_theta, self.n_nu)

    @property
    def t_edges(self):
        """(n_t + 1,) edges of the time bins [s]."""
        if self.time_binning is None:
            return np.array([-np.inf, np.inf])
        if self.time_binning == "linear":
            return self.t_min + np.arange(self.n_t + 1, dtype=np.float64) * self.dt_bin
        return self.t_min * (1.0 + self.dt_fraction) ** np.arange(self.n_t + 1,
                                                                  dtype=np.float64)

    @property
    def t_centers(self):
        """(n_t,) centers of the time bins [s] (geometric mean for log bins)."""
        edges = self.t_edges
        if self.time_binning == "log":
            return np.sqrt(edges[:-1] * edges[1:])
        return 0.5 * (edges[:-1] + edges[1:])

    @property
    def dt_bins(self):
        """(n_t,) widths of the time bins [s]."""
        return np.diff(self.t_edges)

    def _Grow(self, t_latest):
        """Add time bins until the cube holds the time `t_latest`."""
        n_needed = self._BinsFor(t_latest)
        # One more bin, because a time on the last edge is in the next bin
        while self.t_edges[-1] <= t_latest or self.n_t < n_needed:
            self.n_t = max(self.n_t + 1, n_needed)
        for device, cube in list(self._cubes.items()):
            if cube.shape[0] < self.n_t:
                larger = tch.zeros(self.shape, device=device, dtype=tch.float64)
                larger[:cube.shape[0]] = cube
                self._cubes[device] = larger

    def Locate(self, t_escape, nu, E, D=None):
        """
        Bin of each packet that is in the range of the cube.

        Parameters
        ----------
        t_escape : tch.Tensor
            (N,) observer time [s].
        nu : tch.Tensor
            (N,) frequency in the lab frame [Hz].
        E : tch.Tensor
            (N,) energy [erg].
        D : tch.Tensor, optional
            (N, 3) escape direction, for a cube with direction bins.

        Returns
        -------
        keep : tch.Tensor
            (M,) rows of the input that are in the cube.
        bins : tuple of tch.Tensor
            The (time, phi, theta, frequency) bin of each kept row.
        """
        device = nu.device
        t_observed = t_escape.to(tch.float64)
        nu = nu.to(tch.float64)
        valid = (tch.isfinite(t_observed) & tch.isfinite(nu) & tch.isfinite(E)
                 & (nu >= float(self.nu_edges[0])) & (nu < float(self.nu_edges[-1]))
                 & (E > 0.0))
        if self.time_binning is not None:
            valid &= t_observed >= self.t_min
            if self.t_max is not None:
                valid &= t_observed < self.t_max
        keep = valid.nonzero().squeeze(1)
        t_observed = t_observed[keep]
        nu = nu[keep]
        if self.time_binning is None or keep.numel() == 0:
            t_bin = tch.zeros_like(keep)
        else:
            if self.grows:
                self._Grow(float(t_observed.max()))
            if self.time_binning == "log":
                t_edges = tch.as_tensor(self.t_edges, dtype=tch.float64, device=device)
                t_bin = tch.searchsorted(t_edges, t_observed, right=True) - 1
            else:
                t_bin = tch.floor((t_observed - self.t_min) / self.dt_bin).long()
            t_bin = t_bin.clamp_(0, self.n_t - 1)
        nu_edges = tch.as_tensor(self.nu_edges, dtype=tch.float64, device=device)
        nu_bin = (tch.searchsorted(nu_edges, nu, right=True) - 1).clamp_(0, self.n_nu - 1)
        if self.angular:
            D = D[keep].to(tch.float64)
            cos_phi = D[:, 2].clamp(-1.0, 1.0)
            theta = tch.remainder(tch.atan2(D[:, 1], D[:, 0]), 2.0 * math.pi)
            if self.phi_binning == "cos":
                phi_bin = ((1.0 - cos_phi) * (0.5 * self.n_phi)).long()
            else:
                phi_bin = (tch.arccos(cos_phi) * (self.n_phi / math.pi)).long()
            phi_bin = phi_bin.clamp_(0, self.n_phi - 1)
            theta_bin = (theta * (self.n_theta / (2.0 * math.pi))).long().clamp_(
                0, self.n_theta - 1)
        else:
            phi_bin = tch.zeros_like(t_bin)
            theta_bin = phi_bin
        return keep, (t_bin, phi_bin, theta_bin, nu_bin)

    def Add(self, packets):
        """
        Add escaped packets to the cube.  The binning uses the device of the
        packets, and each device has its own cube, so only the cubes move to
        the host.
        """
        n_packets = packets.n
        if n_packets == 0:
            return
        self.n_escaped += n_packets
        self.E_escaped += packets.EnergySum()
        if self.keep_packets:
            self.packets.append(packets.To("cpu"))
        keep, (t_bin, phi_bin, theta_bin, nu_bin) = self.Locate(
            packets.t_escape, packets.nu, packets.E, packets.D)
        self.n_binned += int(keep.numel())
        if keep.numel() == 0:
            return
        device = packets.device
        cube = self._cubes.get(device)
        if cube is None:
            cube = self._cubes[device] = tch.zeros(self.shape, device=device,
                                                   dtype=tch.float64)
        flat = ((t_bin * self.n_phi + phi_bin) * self.n_theta + theta_bin) * self.n_nu + nu_bin
        cube.view(-1).index_add_(0, flat, packets.E[keep].to(tch.float64))

    def Energy(self):
        """
        (n_t, n_phi, n_theta, n_nu) energy that escaped into each bin [erg],
        as a numpy array.
        """
        total = np.zeros(self.shape, dtype=np.float64)
        for cube in self._cubes.values():
            total[:cube.shape[0]] += cube.cpu().numpy()
        return total

    def Luminosity(self):
        """
        (n_t, n_phi, n_theta, n_nu) luminosity L_nu [erg s^-1 Hz^-1] that an
        observer in each direction bin infers for an isotropic source:
        E * (4 pi / solid angle) / (dt dnu).
        """
        if self.time_binning is None:
            raise ValueError("The observer has one time bin for all times, so it has no "
                             "luminosity.  Give the observer time bins, or use Energy().")
        return (self.Energy() * (4.0 * np.pi / self.solid_angle)[None, :, :, None]
                / (self.dt_bins[:, None, None, None] * self.dnu[None, None, None, :]))

    def BolometricLuminosity(self):
        """(n_t,) luminosity of the frequency range of the cube [erg s^-1]."""
        if self.time_binning is None:
            raise ValueError("The observer has one time bin for all times, so it has no "
                             "luminosity.  Give the observer time bins, or use Energy().")
        return self.Energy().sum(axis=(1, 2, 3)) / self.dt_bins
