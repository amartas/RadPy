import torch as tch
from ...mesh import StandardFields as fld
from ...utils import Planck as plk
from ...utils import Relativity as rel
from ...utils import Sampling as smp
from .Packets import Packets

def PacketBudget(E_cell, n_packets):
    """
    (n_cells,) number of packets for each cell, in proportion to its energy.
    The numbers add to approximately `n_packets`.  Each cell that has energy
    gets one packet or more, so no energy is lost.
    """
    has_energy = E_cell > 0
    weight = E_cell / E_cell.sum().clamp_min(1e-300)
    count = (weight * float(n_packets)).round().to(tch.long)
    return tch.where(has_energy, count.clamp(min=1), tch.zeros_like(count))

class EmissionTable:
    """
    Distribution of the frequency of the thermal emission of each cell.

    The table is the cumulative sum of opacity.emissivity * dnu across the
    bins.  The kernel uses it for the frequency of a packet that the gas
    absorbs and emits again, and the emission code uses it for the packets
    of a thermal source.

    A cell with zero emissivity uses the Planck function at gas.T_gas.  If
    that is also zero, the distribution is uniform in frequency.

    Attributes
    ----------
    cumulative : tch.Tensor
        (n_cells, n_bins)
    total : tch.Tensor
        (n_cells,) the last column of `cumulative`.
    """

    def __init__(self, mesh):
        spectrum = mesh.spectrum
        weight = mesh.opacity.emissivity * spectrum.dnu[None, :]
        empty = ~(weight.sum(dim=1) > 0.0)
        if bool(empty.any()):
            weight = weight.clone()
            if mesh.Has(fld.T_GAS):
                weight[empty] = plk.PlanckBinIntegral(spectrum.nu_edges, mesh.gas.T_gas[empty])
                empty = ~(weight.sum(dim=1) > 0.0)
            weight[empty] = spectrum.dnu
        self.cumulative = tch.cumsum(weight, dim=1)
        self.total = self.cumulative[:, -1].clone()

    def SampleFrequency(self, spectrum, cells):
        """(N,) comoving frequencies of thermal emission in the cells `cells`."""
        n_samples = int(cells.numel())
        uniform = tch.rand(n_samples, device=cells.device, dtype=self.cumulative.dtype)
        bin_index = smp.SampleCumulativeRows(self.cumulative, cells, uniform)
        uniform_in_bin = tch.rand(n_samples, device=cells.device, dtype=spectrum.dtype)
        return spectrum.SampleInBin(bin_index, uniform_in_bin)

def SampleSourceFrequency(mesh, source, cells):
    """
    (N,) comoving frequencies for packets of a source that has its own
    frequency grid, from the field source.<name>_spectrum of each cell.
    """
    spectrum = mesh.SourceSpectrumGrid(source.name)
    relative_energy = getattr(mesh.source, fld.SourceSpectrum(source.name).name)
    cumulative = tch.cumsum(relative_energy.clamp_min(0.0), dim=1)
    if not bool((cumulative[cells.unique(), -1] > 0.0).all()):
        raise ValueError(f"The source '{source.name}' has energy in a cell with an "
                         f"empty spectrum.")
    n_samples = int(cells.numel())
    uniform = tch.rand(n_samples, device=cells.device, dtype=cumulative.dtype)
    bin_index = smp.SampleCumulativeRows(cumulative, cells, uniform)
    uniform_in_bin = tch.rand(n_samples, device=cells.device, dtype=spectrum.dtype)
    return spectrum.SampleInBin(bin_index, uniform_in_bin)

def FlowVelocity(mesh, X, use_velocity):
    """
    (N, 3) velocity for the frame transforms at the positions X.  The
    velocity is zero when `use_velocity` is False (relativity off) or when
    the mesh does not move.
    """
    if use_velocity and mesh.flow.moves:
        return mesh.flow.VelocityAt(X, mesh.t)
    return tch.zeros_like(X)

def MakePackets(mesh, tracker, cells, nu_cmf, E_cmf, t_remaining, is_gamma, use_velocity):
    """
    Make packets with random positions in their cells and isotropic
    directions in the comoving frame.

    Parameters
    ----------
    cells : tch.Tensor
        (N,) cell of each packet.
    nu_cmf : tch.Tensor
        (N,) comoving frequencies [Hz].
    E_cmf : tch.Tensor
        (N,) comoving energies [erg].
    t_remaining : tch.Tensor
        (N,) time that each packet has in the time step [s].
    is_gamma : bool
    use_velocity : bool
        Use the flow velocity for the transform to the lab frame.

    Returns
    -------
    Packets
    """
    n_packets = int(cells.numel())
    device, dtype = mesh.device, mesh.dtype
    X = tracker.SamplePosition(mesh, cells)
    D_cmf = smp.IsotropicDirections(n_packets, device=device, dtype=dtype)
    velocity = FlowVelocity(mesh, X, use_velocity)
    nu_lab, D_lab = rel.BoostToLab(nu_cmf, D_cmf, velocity)
    packets = Packets(n_packets, device=device)
    packets.X = X
    packets.D = D_lab
    packets.nu = nu_lab
    # The energy transforms as the frequency
    packets.E = E_cmf * nu_lab / nu_cmf.clamp_min(1e-300)
    packets.idx = cells
    packets.tau_remaining = smp.SampleOpticalDepth(n_packets, device=device, dtype=dtype)
    packets.t_remaining = t_remaining
    packets.gamma = bool(is_gamma)
    return packets

def EmitSource(mesh, tracker, source, n_packets, dt, emission_table, use_velocity):
    """
    Make the packets for the energy of one source on the mesh.

    Parameters
    ----------
    source : SourceSpec
    n_packets : int
        Number of packets for the source in this time step.
    dt : float
        Length of the time step [s].
    emission_table : EmissionTable
        Frequency distribution for a thermal source.

    Returns
    -------
    Packets or None
        None when the source has no energy.
    """
    E_cell = getattr(mesh.source, fld.SourceEnergy(source.name).name).clamp_min(0.0)
    if not float(E_cell.sum()) > 0.0:
        return None
    if n_packets <= 0:
        raise ValueError(f"The source '{source.name}' has energy, but its number of "
                         f"packets is {n_packets}.")
    count = PacketBudget(E_cell, n_packets)
    cells = tch.repeat_interleave(tch.arange(mesh.n_cells, device=mesh.device), count)
    E_cmf = (E_cell / count.clamp_min(1).to(mesh.dtype))[cells]
    if source.spectrum is not None:
        nu_cmf = SampleSourceFrequency(mesh, source, cells)
    else:
        nu_cmf = emission_table.SampleFrequency(mesh.spectrum, cells)
    n_made = int(cells.numel())
    if source.emission_time == "uniform":
        # A packet that the source emits at the time u * dt in the step has
        # the time (1 - u) * dt, which has the same distribution as u * dt
        t_remaining = tch.rand(n_made, device=mesh.device, dtype=mesh.dtype) * float(dt)
    else:
        t_remaining = tch.full((n_made,), float(dt), device=mesh.device, dtype=mesh.dtype)
    return MakePackets(mesh, tracker, cells, nu_cmf, E_cmf, t_remaining,
                       source.particle == "gamma", use_velocity)
