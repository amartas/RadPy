import os
import pytest
import torch as tch
from radpy import kokkos, settings

needs_cuda = pytest.mark.skipif(not tch.cuda.is_available(),
                                reason="This test needs a CUDA device.")
needs_library = pytest.mark.skipif(
    not kokkos.IsAvailable(),
    reason="This test needs CUDA and the Kokkos library (run radpy-build).")

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

def OutputPath(name):
    """Path of a file that a test writes (plots and data)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR, name)

def AtomicDataPath():
    """
    Path of the atomic database for the tests, or None when the file does not
    exist.  The setting radpy.settings.ATOMIC_DATA_PATH gives the file.
    """
    path = settings.ATOMIC_DATA_PATH
    return path if os.path.isfile(path) else None

needs_atomic_data = pytest.mark.skipif(
    AtomicDataPath() is None,
    reason=f"This test needs the atomic database {settings.ATOMIC_DATA_PATH}.")

def PureHydrogenMesh(density, T_gas, n_cells=4, n_bins=400, flow="static", t=None):
    """
    A mesh of pure hydrogen with a uniform density and temperature, and the
    atomic data of hydrogen.

    Returns
    -------
    mesh : Spherical1D
    atomic_data : AtomicData
    """
    import numpy as np
    import radpy as rp
    composition = rp.Composition(Z=[1], A=[1],
                                 atomic_weight=[rp.constants.standard_atomic_mass[1]
                                                / rp.constants.amu2g])
    if flow == "homologous":
        r_borders = np.linspace(0.0, 1.0e9 * t, n_cells + 1)
    else:
        r_borders = np.linspace(1e13, 5e14, n_cells + 1)
    mesh = rp.mesh.Spherical1D(r_borders, flow=flow, t=t)
    mesh.AttachSpectrum(rp.SpectrumGrid(1e12, 1e17, n_bins))
    mesh.AttachComposition(composition)
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS, rp.fields.N_E])
    mesh.gas.mass_fraction = 1.0
    mesh.gas.density = density
    mesh.gas.T_gas = T_gas
    mesh.gas.n_e = 1e8
    atomic_data = rp.atomic.LoadAtomicData(AtomicDataPath(), composition)
    return mesh, atomic_data

def GraySphere(n_cells=20, r_outer=1.0, r_inner=0.0, kappa_abs=0.0, kappa_scat=0.0,
               density=1.0, T_gas=1.0e4, n_bins=20, nu_min=1e13, nu_max=1e16,
               flow="static", t=None, phi_borders=None, theta_borders=None):
    """
    A sphere with a gray opacity and its opacity fields.

    The mesh is Spherical1D.  With phi_borders, it is Spherical2D.  With
    theta_borders, it is Spherical3D, and phi_borders has the default of one
    polar cell from 0 to pi.

    Returns
    -------
    mesh : Mesh
    opacity : TotalOpacity
    """
    import numpy as np
    import radpy as rp
    r_borders = np.linspace(r_inner, r_outer, n_cells + 1)
    if theta_borders is not None:
        mesh = rp.mesh.Spherical3D(r_borders, [0.0, np.pi] if phi_borders is None
                                   else phi_borders, theta_borders, flow=flow, t=t)
    elif phi_borders is None:
        mesh = rp.mesh.Spherical1D(r_borders, flow=flow, t=t)
    else:
        mesh = rp.mesh.Spherical2D(r_borders, phi_borders, flow=flow, t=t)
    return mesh, GrayMesh(mesh, kappa_abs, kappa_scat, density, T_gas, n_bins, nu_min, nu_max)

def GrayMesh(mesh, kappa_abs=0.0, kappa_scat=0.0, density=1.0, T_gas=1.0e4, n_bins=20,
             nu_min=1e13, nu_max=1e16):
    """
    Give a mesh a uniform gas with a gray opacity, and compute its opacity
    fields.

    Returns
    -------
    opacity : TotalOpacity
    """
    import radpy as rp
    mesh.AttachSpectrum(rp.SpectrumGrid(nu_min, nu_max, n_bins))
    mesh.Require([rp.fields.DENSITY, rp.fields.T_GAS])
    mesh.gas.density = density
    mesh.gas.T_gas = T_gas
    opacity = rp.opacity.TotalOpacity([rp.opacity.Gray(kappa_abs=kappa_abs,
                                                       kappa_scat=kappa_scat)])
    opacity(mesh)
    return opacity

def UniformPackets(mesh, n_packets, E_total, nu, dt, direction="isotropic"):
    """
    Packets with random positions, uniform in the volume of the mesh, and the
    same frequency.

    Parameters
    ----------
    direction : str
        "isotropic", or "radial" for directions along the radius vector.
    """
    import torch as tch
    from radpy.transport import Packets, tracking
    from radpy.utils import Sampling
    tracker = tracking.TrackerFor(mesh)
    volume = mesh.geometry.volume
    cells = tch.multinomial(volume / volume.sum(), n_packets, replacement=True)
    packets = Packets(n_packets, device=mesh.device)
    packets.X = tracker.SamplePosition(mesh, cells)
    if direction == "radial":
        packets.D = tch.nn.functional.normalize(packets.X, dim=1)
    else:
        packets.D = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.nu = float(nu)
    packets.E = E_total / n_packets
    packets.idx = cells
    packets.tau_remaining = Sampling.SampleOpticalDepth(n_packets, device=mesh.device)
    packets.t_remaining = float(dt)
    return packets

def SimWithPackets(mesh, packets, n_shards=1, batch_size=0):
    """
    A Sim container whose packet pool holds `packets`.  The pool has the
    layout that a transport operator makes: n_shards shards on the device of
    the mesh, or, with batch_size above zero, one shard in host memory.
    """
    import radpy as rp
    sim = rp.Sim(mesh)
    if n_shards > 1:
        pool = rp.transport.PacketPool([mesh.device] * n_shards)
    elif batch_size > 0:
        pool = rp.transport.PacketPool([mesh.device], storage_device="cpu")
    else:
        pool = rp.transport.PacketPool([mesh.device])
    pool.Append(packets)
    sim.Attach("packets", pool)
    return sim

# Energy density of a pulse that diffuses from a thin shell at the radius
# r_shell in an infinite medium, as the mean in each shell of the mesh and in
# the time range [t_low, t_high].  The radial integral of the Green function
# of the spherical diffusion equation is analytic
def AnalyticPulseEnergyDensity(r_borders, t_low, t_high, diffusion_coefficient, r_shell,
                               E_total, volume):
    import math
    import numpy as np
    from scipy.special import erf
    nodes, weights = np.polynomial.legendre.leggauss(8)
    energy_density = np.zeros(volume.shape)
    for node, weight in zip(nodes, weights):
        t = 0.5 * (t_high + t_low) + 0.5 * (t_high - t_low) * node
        width_squared = 4.0 * diffusion_coefficient * t
        width = math.sqrt(width_squared)
        integral = (-0.5 * width_squared * (np.exp(-(r_borders - r_shell) ** 2 / width_squared)
                                            - np.exp(-(r_borders + r_shell) ** 2
                                                     / width_squared))
                    + 0.5 * r_shell * math.sqrt(math.pi * width_squared)
                    * (erf((r_borders - r_shell) / width) + erf((r_borders + r_shell) / width)))
        energy_density += (0.5 * weight * E_total / (r_shell * math.sqrt(math.pi * width_squared))
                           * np.diff(integral) / volume)
    return energy_density

def ShellPackets(mesh, n_packets, r_shell, E_total, nu, dt):
    """
    Packets at random positions on the sphere with the radius r_shell, with
    isotropic directions and the same frequency.
    """
    import torch as tch
    from radpy.transport import Packets, tracking
    from radpy.utils import Sampling
    packets = Packets(n_packets, device=mesh.device)
    packets.X = Sampling.IsotropicDirections(n_packets, device=mesh.device) * float(r_shell)
    packets.D = Sampling.IsotropicDirections(n_packets, device=mesh.device)
    packets.nu = float(nu)
    packets.E = E_total / n_packets
    packets.idx = tracking.TrackerFor(mesh).Locate(mesh, packets.X)[0]
    packets.tau_remaining = Sampling.SampleOpticalDepth(n_packets, device=mesh.device)
    packets.t_remaining = float(dt)
    return packets
