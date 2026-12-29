import math
import torch as tch
from ... import constants as cst
from ...mesh import StandardFields as fld
from ...utils import Relativity as rel
from ..Diffusion import DensmoreCoefficient
from ..Emit import FlowVelocity
from ..Packets import DIFFUSION_PENDING

# The interface of the IMC operator to a region of the mesh that a diffusion
# method moves.  The region is a set of (cell, bin) pairs, where the bin is
# the bin of the comoving frequency.  The operator gets the region as a
# DiffusionInterface object and does not know the method that moves it.
#
# The opacity of the region is the opacity of the mesh, opacity.alpha_abs and
# opacity.alpha_scat, with all lines.  With line resonances, the kernel moves
# the packets with an opacity that does not include the resonances, so it
# gets the opacity of the mesh in two more pointers.
#
# The kernel has the interface at a face crossing and after an interaction
# (imc_kernel.hpp).  The function GateRelocations applies the same boundary
# condition to the packets that the motion of the mesh put into a new cell

# Coefficients of the energy factor of a packet that enters the region
# against the flow, and the upper limit of 1 / |mu| in that factor
# (Wollaeger et al. 2013).  The kernel has the same values
ENTRY_ENERGY_INVERSE_MU = 0.55
ENTRY_ENERGY_MU = 1.25
ENTRY_ENERGY_INVERSE_MU_MAX = 1.0e3
# Distance of a reflected packet from the face, as a fraction of the radius
REFLECTION_STEP = 1.0e-9

def CheckInterface(mesh, tracker):
    """
    Give an error for a mesh class whose kernel variant does not have the
    interface.
    """
    if not getattr(tracker, "HAS_DIFFUSION_INTERFACE", False):
        raise TypeError(
            f"The IMC kernel has no interface to a diffusion region for the mesh class "
            f"{type(mesh).__name__}.  Only the mesh class Spherical1D has it.")

def SetPointers(kernel_tables, mesh, interface, Pointer, PointerInt8):
    """
    Set the inputs of the interface in an ImcTables structure.

    Parameters
    ----------
    kernel_tables : Kernel.ImcTables
    mesh : Mesh
    interface : DiffusionInterface
    Pointer : callable
        Pointer(tensor) gives the device pointer to a tensor of 64-bit
        floats and keeps the tensor alive.
    PointerInt8 : callable
        The same for a tensor of 8-bit integers.
    """
    kernel_tables.diffusion_region = PointerInt8(interface.region)
    kernel_tables.alpha_abs_region = Pointer(mesh.opacity.alpha_abs)
    kernel_tables.alpha_scat_region = Pointer(mesh.opacity.alpha_scat)
    kernel_tables.diffusion_interface = 1
    kernel_tables.diffusion_tau_gate = interface.tau_gate
    kernel_tables.extrapolation_distance = interface.extrapolation_distance

def EntryEnergyFactor(mu_cmf, U):
    """
    Energy factor of a packet that enters the region against the flow
    (Wollaeger et al. 2013): 1 + 2 U (0.55 min(1 / |mu|, 1000) - 1.25 |mu|).

    Parameters
    ----------
    mu_cmf : tch.Tensor
        Cosine of the angle between the direction and the radial direction
        in the comoving frame.
    U : tch.Tensor
        Radial speed of the gas divided by c.
    """
    mu_abs = mu_cmf.abs()
    inverse_mu = (1.0 / mu_abs.clamp_min(1e-30)).clamp_max(ENTRY_ENERGY_INVERSE_MU_MAX)
    return 1.0 + 2.0 * U * (ENTRY_ENERGY_INVERSE_MU * inverse_mu - ENTRY_ENERGY_MU * mu_abs)

def MissProbability(coefficient, mu_abs, n_meetings):
    """
    Probability that the region does not take a packet that the motion of
    the mesh put into a cell of the region.

    Parameters
    ----------
    coefficient : tch.Tensor
        Coefficient of the diffusion boundary condition of the new pair
        (DensmoreCoefficient).
    mu_abs : tch.Tensor
        Absolute cosine of the angle between the direction and the face
        normal in the comoving frame.
    n_meetings : tch.Tensor
        Number of times that the packet meets the boundary condition, 1 or
        more.

    Notes
    -----
    A packet that crosses the face in the kernel meets the boundary
    condition one time, with the entry probability
    coefficient * (1 + 1.5 mu).  The face of a moving mesh passes a packet
    that scatters in its cell many times: the packet meets the face one time
    for each mean free path between its position and the face.  The mean of
    the entry probability for an isotropic flux is 2 * coefficient.  The
    function uses that mean for each meeting before the last, and the
    direction of the packet for the last.
    """
    last = 1.0 - coefficient * (1.0 + 1.5 * mu_abs)
    return (1.0 - 2.0 * coefficient).clamp_min(0.0) ** (n_meetings - 1.0) * last

def GateRelocations(mesh, mesh_here, shard, in_mesh, cell, interface, mirrors, uses_velocity):
    """
    Apply the boundary condition of the region to the packets that the
    motion of the mesh put into a new cell.  The step frame calls this
    function before the packets move (the argument relocation_gate of
    BeginStep).

    A packet meets the condition when its old pair is not in the region, its
    new pair is in the region, and the optical depth of the new pair is the
    gate value or more.  The region takes the packet with the probability
    1 - MissProbability, and the packet then gets the mark
    diffusion_pending.  If not, the packet goes back into its old cell: it
    gets a position immediately on the old side of the face and a direction
    from the cosine law in the comoving frame, away from the region.  Its
    comoving frequency and energy do not change in the frame of the gas at
    its position before the call.

    Parameters
    ----------
    mesh : Mesh
    mesh_here : Mesh or MeshMirror
        The mesh on the device of the shard.
    shard : Packets
        The packets.  shard.idx is the cell of each packet before the motion
        of the mesh.
    in_mesh : tch.Tensor
        (N,) mask of the packets in the mesh.
    cell : tch.Tensor
        (N,) cell of each position on the mesh as it is now.
    interface : DiffusionInterface
    mirrors : DeviceMirrors
        Copies of the mesh tensors on the device of the shard.
    uses_velocity : bool
        The frame transforms use the flow velocity.

    Returns
    -------
    tch.Tensor
        (N,) cell of each packet.
    """
    device = shard.device
    pending = shard.fields[DIFFUSION_PENDING.name]
    cell_before = shard.idx.to(cell.dtype)
    moved = (in_mesh & (cell >= 0) & (cell != cell_before) & (~pending) & (~shard.gamma))
    if not bool(moved.any()):
        return cell
    rows = moved.nonzero().squeeze(1)
    cell_old = cell_before[rows].long()
    cell_new = cell[rows].long()
    X = shard.X[rows]
    D = shard.D[rows]
    region = mirrors.Tensor(interface.region, device)
    alpha_abs = mirrors.Tensor(mesh.opacity.alpha_abs, device)
    alpha_scat = mirrors.Tensor(mesh.opacity.alpha_scat, device)
    nu_edges = mirrors.Tensor(mesh.spectrum.nu_edges, device)
    n_bins = region.shape[1]
    velocity = FlowVelocity(mesh_here, X, uses_velocity)
    # The comoving bin, with the frequency in the data type of the packet
    # frequency, as in the split of the packets between the two methods
    nu_cmf = (shard.nu[rows].to(tch.float64) * rel.DopplerFactor(D, velocity)).to(shard.nu.dtype)
    bin_index = (tch.bucketize(nu_cmf.to(tch.float64), nu_edges) - 1).clamp(0, n_bins - 1)
    alpha_abs_new = alpha_abs[cell_new, bin_index]
    alpha_scat_new = alpha_scat[cell_new, bin_index]
    geometry = mesh_here.geometry
    width_new = (geometry.r_outer - geometry.r_inner)[cell_new]
    meets_region = ((~region[cell_old, bin_index]) & region[cell_new, bin_index]
                    & ((alpha_abs_new + alpha_scat_new) * width_new >= interface.tau_gate))
    if not bool(meets_region.any()):
        return cell
    if mesh.Has(fld.FLECK_FACTOR):
        fleck_factor = mirrors.Tensor(mesh.gas.fleck_factor, device)[cell_new]
    else:
        fleck_factor = tch.zeros_like(width_new)
    # The coefficient of the new pair with the Fleck factor of the new cell,
    # as in the kernel
    coefficient = DensmoreCoefficient(width_new, alpha_abs_new, alpha_scat_new, fleck_factor,
                                      interface.extrapolation_distance)
    radius = tch.linalg.vector_norm(X, dim=1).clamp_min(1e-30)
    radial = X / radius[:, None]
    mu_lab = (D * radial).sum(dim=1)
    U = (velocity * radial).sum(dim=1) / cst.c_light
    mu_cmf = (mu_lab - U) / (1.0 - mu_lab * U).clamp_min(1e-30)
    # The face of the old cell on the side of the new cell
    goes_out = cell_new > cell_old
    r_face = tch.where(goes_out, geometry.r_outer[cell_old], geometry.r_inner[cell_old])
    mean_free_path_old = 1.0 / (alpha_abs[cell_old, bin_index]
                                + alpha_scat[cell_old, bin_index]).clamp_min(1e-300)
    n_meetings = ((radius - r_face).abs() / mean_free_path_old).clamp_min(1.0)
    n_rows = int(rows.numel())

    def Uniform():
        return tch.rand(n_rows, device=device, dtype=tch.float64)

    enters = meets_region & (Uniform() >= MissProbability(coefficient, mu_cmf.abs(),
                                                          n_meetings))
    reflects = meets_region & (~enters)
    E = shard.E[rows]
    E = tch.where(enters & (mu_cmf < 0.0), E * EntryEnergyFactor(mu_cmf, U), E)
    pending[rows] = pending[rows] | enters
    # Reflection: the cosine law about the radial direction in the comoving
    # frame, and then the aberration to the lab frame
    away_sign = tch.where(goes_out, -1.0, 1.0).to(tch.float64)
    mu_reflect_cmf = tch.sqrt(Uniform()) * away_sign
    mu_reflect_lab = (mu_reflect_cmf + U) / (1.0 + mu_reflect_cmf * U).clamp_min(1e-30)
    sin_reflect = tch.sqrt((1.0 - mu_reflect_lab ** 2).clamp_min(0.0))
    reference_axis = tch.zeros_like(radial)
    reference_axis.scatter_(1, radial.abs().argmin(dim=1, keepdim=True), 1.0)
    e1 = tch.linalg.cross(radial, reference_axis)
    e1 = e1 / tch.linalg.vector_norm(e1, dim=1, keepdim=True).clamp_min(1e-30)
    e2 = tch.linalg.cross(radial, e1)
    azimuth = 2.0 * math.pi * Uniform()
    D_reflect = (mu_reflect_lab[:, None] * radial + sin_reflect[:, None]
                 * (tch.cos(azimuth)[:, None] * e1 + tch.sin(azimuth)[:, None] * e2))
    D_reflect = D_reflect / tch.linalg.vector_norm(D_reflect, dim=1, keepdim=True).clamp_min(
        1e-30)
    r_reflect = r_face * (1.0 + away_sign * REFLECTION_STEP)
    # The comoving frequency and energy of a reflected packet do not change.
    # The two transforms use the flow velocity at the position before the
    # reflection
    frame_factor = (1.0 - mu_lab * U) / (1.0 - mu_reflect_lab * U).clamp_min(1e-30)
    shard.D[rows] = tch.where(reflects[:, None], D_reflect, D)
    shard.X[rows] = tch.where(reflects[:, None], radial * r_reflect[:, None], X)
    shard.E[rows] = tch.where(reflects, E * frame_factor, E)
    shard.nu[rows] = tch.where(reflects,
                               (shard.nu[rows].to(tch.float64) * frame_factor).to(shard.nu.dtype),
                               shard.nu[rows])
    cell = cell.clone()
    cell[rows] = tch.where(reflects, cell_old, cell_new).to(cell.dtype)
    return cell
