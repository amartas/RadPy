import os
import h5py
import numpy as np

def WriteSpectrum(observer, path):
    """
    Write the cube of an Observer to an HDF5 file.

    The file has these datasets:

    - time, time_edges: centers and edges of the observer time bins [s].
    - spectrum/Lnu: (n_t, n_phi, n_theta, n_nu) luminosity [erg s^-1 Hz^-1]
      that an observer in each direction bin infers for an isotropic source.
    - spectrum/nu, spectrum/nu_edges: frequency bins [Hz].
    - spectrum/phi, spectrum/phi_edges: bins of the polar angle [rad].
    - spectrum/theta, spectrum/theta_edges: bins of the azimuth [rad].
    - LC/bolometric/L_band: (n_t,) luminosity in the range of the frequency
      grid [erg s^-1].

    Parameters
    ----------
    observer : Observer
        An observer with time bins.
    path : str

    Returns
    -------
    str
        The path of the file.
    """
    if observer.time_binning is None:
        raise ValueError("The observer has one time bin for all times.  A spectrum file "
                         "needs an observer with time bins.")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    luminosity = observer.Luminosity()
    with h5py.File(path, "w") as file:
        file.create_dataset("time", data=observer.t_centers, compression="gzip")
        file.create_dataset("time_edges", data=observer.t_edges, compression="gzip")
        spectrum = file.create_group("spectrum")
        spectrum.create_dataset("Lnu", data=luminosity, compression="gzip")
        spectrum.create_dataset("nu", data=observer.nu, compression="gzip")
        spectrum.create_dataset("nu_edges", data=observer.nu_edges, compression="gzip")
        spectrum.create_dataset("phi", data=observer.phi_centers, compression="gzip")
        spectrum.create_dataset("theta", data=observer.theta_centers, compression="gzip")
        spectrum.create_dataset("phi_edges", data=observer.phi_edges, compression="gzip")
        spectrum.create_dataset("theta_edges", data=observer.theta_edges, compression="gzip")
        bolometric = file.create_group("LC/bolometric")
        bolometric.create_dataset("L_band", data=observer.BolometricLuminosity(),
                                  compression="gzip")
        t_edges = observer.t_edges
        file.attrs["t_min"] = float(t_edges[0])
        file.attrs["t_max"] = float(observer.t_max if observer.t_max is not None
                                    else t_edges[-1])
        file.attrs["time_binning"] = observer.time_binning
        if observer.time_binning == "log":
            file.attrs["dt_frac"] = float(observer.dt_fraction)
            file.attrs["dt_bin"] = float("nan")
        else:
            file.attrs["dt_bin"] = float(observer.dt_bin)
        file.attrs["units_time"] = "s"
        file.attrs["units_Lnu"] = "erg s^-1 Hz^-1"
        file.attrs["units_nu"] = "Hz"
        file.attrs["units_phi"] = "rad"
        file.attrs["units_theta"] = "rad"
        file.attrs["units_L_band"] = "erg s^-1"
        file.attrs["n_phi"] = observer.n_phi
        file.attrs["n_theta"] = observer.n_theta
        file.attrs["phi_binning"] = observer.phi_binning
        file.attrs["n_escaped"] = int(observer.n_escaped)
        file.attrs["E_escaped"] = float(observer.E_escaped)
    return path

def ReadSpectrum(path):
    """
    Read a spectrum file of WriteSpectrum.

    Returns
    -------
    dict
        The data of the file, with these keys:

        - time, time_edges: centers and edges of the observer time bins [s].
        - nu, nu_edges: frequency bins [Hz].
        - Lnu_angular: the four-dimension cube.
        - Lnu: (n_t, n_nu) the luminosity as the mean across all directions,
          with the solid angle of each direction bin as its weight.
    """
    with h5py.File(path, "r") as file:
        cube = file["spectrum/Lnu"][:]
        out = dict(time=file["time"][:], time_edges=file["time_edges"][:],
                   nu=file["spectrum/nu"][:], nu_edges=file["spectrum/nu_edges"][:],
                   Lnu_angular=cube)
        if "phi_edges" in file["spectrum"]:
            phi_edges = file["spectrum/phi_edges"][:]
            theta_edges = file["spectrum/theta_edges"][:]
            solid_angle = ((np.cos(phi_edges[:-1]) - np.cos(phi_edges[1:]))[:, None]
                           * np.diff(theta_edges)[None, :])
        else:
            solid_angle = np.full(cube.shape[1:3], 4.0 * np.pi / (cube.shape[1]
                                                                 * cube.shape[2]))
    out["Lnu"] = (cube * solid_angle[None, :, :, None]).sum(axis=(1, 2)) / solid_angle.sum()
    return out
