import torch as tch
from ... import constants as cst
from ...mesh import StandardFields as fld
from ...utils import Planck as plk
from .. import PacketKernel
from ..Diffusion import DensmoreCoefficient, SourceFraction
from . import Kernel

# The tables of the DDMC kernel for one transport step.  They are tables of
# one step: the operator does not keep them.
#
# Terms:
# - A pair is one cell and one frequency bin, (cell, bin).  The bin is the
#   bin of the comoving frequency.
# - The region is the set of pairs that the diffusion method moves.
# - The lump of a cell is the set of the pairs of the region with a large
#   absorption optical depth.  The packets in the lump of a cell are one
#   group with mean opacities (Wollaeger and van Rossum 2014).

# Upper limit of a rate before the conversion to 32 bits.  The Doppler rate of
# a bin far above the Planck maximum can be larger than the 32-bit range
RATE_MAX = 1.0e30
# All pairs of the region of a cell are in the lump when this fraction of the
# emission of the cell, or more, is in pairs of the region
CLOSED_CYCLE_FRACTION = 0.999

def PlanckEdgeDensity(nu_edges, T_gas):
    """
    Fraction of the Planck energy density for each unit of ln(nu), at the
    lower edge of each bin: (15 / pi^4) x^4 / (exp(x) - 1) with
    x = h nu / (k T_gas).

    Parameters
    ----------
    nu_edges : tch.Tensor
        (n_bins + 1,) bin edges [Hz].
    T_gas : tch.Tensor
        (n_cells,) temperatures [K].

    Returns
    -------
    tch.Tensor
        (n_cells, n_bins)
    """
    h_nu_over_kT = (cst.h_planck * nu_edges[None, :-1]
                    / (cst.kB * T_gas[:, None].clamp_min(1.0))).clamp(max=700.0)
    return plk.PLANCK_15_OVER_PI4 * h_nu_over_kT ** 4 / tch.expm1(h_nu_over_kT).clamp_min(1e-300)

def AllPairs(mesh):
    """(n_cells, n_bins) region with all pairs of the mesh."""
    return tch.ones((mesh.n_cells, mesh.spectrum.n_bins), dtype=tch.bool, device=mesh.device)

class RegionTables:
    """
    The rates and the distributions of the diffusion region for one step, on
    the home device of the mesh.

    Parameters
    ----------
    mesh : Mesh
    geometry : module
        The geometry module of the mesh class (GeometryFor).
    region : tch.Tensor
        (n_cells, n_bins) bool, True for a pair of the region.
    tau_lump : float
        A pair of the region is in the lump of its cell when its absorption
        optical depth, alpha_abs * width, is this value or more.
    emission_table : EmissionTable
        Frequency distribution of the thermal emission of each cell.
    border_conditions : list of int
        Kernel code of the border condition of each face number.
    uses_velocity : bool
        The frame transforms use the flow velocity.  If False, the radiation
        in the region has no Doppler shift and no expansion loss.

    Attributes
    ----------
    in_region, in_lump : tch.Tensor
        (n_cells, n_bins) bool.
    source_fraction : tch.Tensor
        (n_cells, n_bins) spectrum of the source function of each cell.
    leak : tch.Tensor
        (n_cells, n_bins, n_faces) leak opacity of each pair across each
        face [cm^-1].
    doppler : tch.Tensor
        (n_cells, n_bins) opacity of the Doppler shift across the lower edge
        of each bin [cm^-1].
    emission_fraction : tch.Tensor
        (n_cells, n_bins) fraction of the thermal emission of the cell in
        each bin.
    lump_leak : tch.Tensor
        (n_cells, n_faces) leak opacity of the lump of each cell [cm^-1].
    lump_doppler, lump_alpha, lump_emission_fraction : tch.Tensor
        (n_cells,) values of the lump of each cell.
    lump_weight : tch.Tensor
        (n_cells, n_bins) fraction of the radiation of the lump in each bin
        of the lump.  A row with a lump has the sum one.
    rates : tch.Tensor
        (n_cells, n_bins, n_faces + 4) 32-bit rows of the kernel: the leak
        across each face, the Doppler shift, the effective scattering, the
        absorption, and the absorption that heats the gas [cm^-1].  A pair in
        the lump has the values of the lump.
    lump_leak_cumulative : tch.Tensor
        (n_cells, n_faces, n_bins) distribution of the bin of a lump packet
        that leaks across a face.
    lump_doppler_cumulative : tch.Tensor
        (n_cells, n_bins) distribution of the bin whose lower edge a lump
        packet crosses in a Doppler shift.
    lump_scatter_cumulative : tch.Tensor
        (n_cells, n_bins) distribution of the bin of a lump packet after an
        effective scattering.
    neighbor, border_condition : tch.Tensor
        (n_cells, n_faces) 32-bit integers.
    expansion_rate : tch.Tensor
        (n_cells,) 32-bit rate of the expansion loss [s^-1].

    Notes
    -----
    Each rate is an opacity [cm^-1].

    Leak across a face with the area A of a cell with the volume V.  tau is
    (alpha_abs + alpha_scat) * width of a cell in the bin of the pair:

    - The neighbor pair is in the region:
      (2 / 3) (A / V) / (tau_self + tau_neighbor).  This is the finite
      difference form of the diffusion flux between two cell centers.
    - The neighbor pair is not in the region, or the face is a border of the
      mesh that is open or absorbs: (1 / 2) (A / V) * coefficient, with the
      coefficient of DensmoreCoefficient.
    - The face is a border that reflects, or it has no area: zero.

    Doppler shift.  The expansion of the gas decreases the comoving
    frequency of the radiation at the rate d ln(nu) / ds = -drift, with
    drift = expansion_rate / c.  The energy that crosses the lower edge of a
    bin for each unit of path is drift times the energy for each unit of
    ln(nu) at the edge.  The spectrum in a bin has the Planck shape at
    gas.T_gas, so the rate of a packet in the bin is
    edge_density * drift / planck_fraction.  The rate is not larger than
    drift / ln(nu_upper / nu_lower), the value for a flat spectrum in the
    bin.  The first bin has no bin below it, so its rate is zero.

    Absorption and emission.  With the Fleck factor, the fraction
    1 - fleck_factor of the absorption is an effective scattering: the gas
    emits the energy again in the same time step.  The fraction
    emission_fraction of the emission is in the bin (or in the lump) of the
    packet and is not an event:

        effective_scatter = (1 - emission_fraction) (1 - fleck_factor) alpha
        alpha_deposit     = fleck_factor alpha

    Lump.  The radiation in the lump of a cell has the spectrum of the
    source function.  The values of the lump are means with the weights
    source_fraction across the pairs of the lump.  The Doppler rate of the
    lump has only the edges at which the lump ends: the lower edges of the
    bins of the lump whose bin below is not in the lump.
    """

    def __init__(self, mesh, geometry, region, tau_lump, emission_table, border_conditions,
                 uses_velocity):
        spectrum = mesh.spectrum
        n_cells, n_bins, n_faces = mesh.n_cells, spectrum.n_bins, geometry.N_FACES
        dtype = tch.float64
        alpha_abs = mesh.opacity.alpha_abs.to(dtype)
        alpha_scat = mesh.opacity.alpha_scat.to(dtype)
        alpha_total = alpha_abs + alpha_scat
        T_gas = mesh.gas.T_gas.to(dtype)
        fleck_factor = (mesh.gas.fleck_factor.to(dtype) if mesh.Has(fld.FLECK_FACTOR)
                        else tch.zeros_like(T_gas))
        in_region = region.to(tch.bool)
        zeros = tch.zeros_like(alpha_abs)

        source_fraction = SourceFraction(mesh).to(dtype)
        planck_fraction = plk.PlanckFractionPerBin(spectrum.nu_edges, T_gas)
        source_alpha_abs = source_fraction * alpha_abs
        source_mean_alpha_abs = source_alpha_abs.sum(dim=1).clamp_min(1e-300)

        # Lump.  The closed-cycle rule: when nearly all emission of a cell is
        # in pairs of the region, a packet that leaves the lump through an
        # effective scattering comes back after a small number of events.
        # The lump then takes all pairs of the region of the cell, so these
        # events do not occur
        in_lump = in_region & (alpha_abs * geometry.RegionWidth(mesh)[:, None] >= tau_lump)
        emission = mesh.opacity.emissivity.to(dtype) * spectrum.dnu[None, :]
        emission_in_region = (tch.where(in_region, emission, zeros).sum(dim=1)
                              / emission.sum(dim=1).clamp_min(1e-300))
        closed_cycle = emission_in_region >= CLOSED_CYCLE_FRACTION
        in_lump = in_lump | (in_region & closed_cycle[:, None])
        lump_source = tch.where(in_lump, source_fraction, zeros).sum(dim=1)
        lump_source_inverse = tch.where(lump_source > 0.0, 1.0 / lump_source.clamp_min(1e-300),
                                        tch.zeros_like(lump_source))
        lump_weight = tch.where(in_lump, source_fraction, zeros) * lump_source_inverse[:, None]

        # Leak across each face
        area_over_volume = geometry.FaceAreaOverVolume(mesh).to(dtype)
        face_width = geometry.FaceWidth(mesh).to(dtype)
        neighbor = geometry.Neighbor(mesh)
        border_condition = tch.full((n_cells, n_faces), PacketKernel.BORDER_NONE,
                                    dtype=tch.int32, device=mesh.device)
        leak = tch.zeros((n_cells, n_bins, n_faces), dtype=dtype, device=mesh.device)
        for face in range(n_faces):
            has_neighbor = neighbor[:, face] >= 0
            neighbor_cell = neighbor[:, face].clamp_min(0)
            border_condition[:, face] = tch.where(
                has_neighbor, PacketKernel.BORDER_NONE, int(border_conditions[face]))
            tau_self = alpha_total * face_width[:, face, None]
            # The face f of a cell is the face f XOR 1 of its neighbor
            tau_neighbor = alpha_total[neighbor_cell] * face_width[neighbor_cell, face ^ 1, None]
            leak_in_region = ((2.0 / 3.0) * area_over_volume[:, face, None]
                              / (tau_self + tau_neighbor).clamp_min(1e-30))
            coefficient = DensmoreCoefficient(face_width[:, face, None], alpha_abs, alpha_scat,
                                              fleck_factor[:, None])
            leak_out_of_region = 0.5 * area_over_volume[:, face, None] * coefficient
            neighbor_in_region = has_neighbor[:, None] & in_region[neighbor_cell]
            lets_packets_through = has_neighbor | (
                (border_condition[:, face] == PacketKernel.BORDER_CODES["open"])
                | (border_condition[:, face] == PacketKernel.BORDER_CODES["absorb"]))
            leak_face = tch.where(neighbor_in_region, leak_in_region, leak_out_of_region)
            leak[:, :, face] = tch.where(in_region & lets_packets_through[:, None], leak_face,
                                         zeros)
        lump_leak = (lump_weight[:, :, None] * leak).sum(dim=1)

        # Doppler shift
        if uses_velocity:
            expansion_rate = geometry.ExpansionRate(mesh).to(dtype)
        else:
            expansion_rate = tch.zeros_like(T_gas)
        drift = (expansion_rate / cst.c_light)[:, None]
        edge_density = PlanckEdgeDensity(spectrum.nu_edges, T_gas)
        edge_rate = edge_density * drift / planck_fraction.clamp_min(1e-300)
        log_bin_width = tch.log(spectrum.nu_edges[1:] / spectrum.nu_edges[:-1]).to(dtype)
        doppler = tch.minimum(edge_rate, drift / log_bin_width.clamp_min(1e-30)[None, :])
        doppler[:, 0] = 0.0
        doppler = tch.where(in_region, doppler, zeros)
        bin_below_in_lump = tch.cat([tch.zeros_like(in_lump[:, :1]), in_lump[:, :-1]], dim=1)
        is_lump_edge = in_lump & (~bin_below_in_lump)
        lump_edge_weight = tch.where(is_lump_edge, source_fraction * edge_rate, zeros)
        lump_doppler = lump_edge_weight.sum(dim=1) * lump_source_inverse

        # Absorption and emission
        emission_fraction = (source_alpha_abs / source_mean_alpha_abs[:, None]).clamp(0.0, 1.0)
        lump_source_alpha_abs = tch.where(in_lump, source_alpha_abs, zeros).sum(dim=1)
        lump_alpha = lump_source_alpha_abs * lump_source_inverse
        lump_emission_fraction = (lump_source_alpha_abs / source_mean_alpha_abs).clamp_max(1.0)

        def Narrow(rate):
            return rate.clamp(max=RATE_MAX).to(tch.float32)

        # The rows of the kernel.  A pair in the lump has the values of the lump
        fleck_factor_f32 = fleck_factor.to(tch.float32)[:, None]
        rate_emission_fraction = tch.where(in_lump, Narrow(lump_emission_fraction)[:, None],
                                           Narrow(emission_fraction))
        rate_alpha = tch.where(in_lump, Narrow(lump_alpha)[:, None], Narrow(alpha_abs))
        rates = tch.empty((n_cells, n_bins, n_faces + Kernel.N_RATES_AFTER_LEAKS),
                          dtype=tch.float32, device=mesh.device)
        rates[:, :, :n_faces] = tch.where(in_lump[:, :, None], Narrow(lump_leak)[:, None, :],
                                          Narrow(leak))
        rates[:, :, n_faces + 0] = tch.where(in_lump, Narrow(lump_doppler)[:, None],
                                             Narrow(doppler))
        rates[:, :, n_faces + 1] = ((1.0 - rate_emission_fraction) * (1.0 - fleck_factor_f32)
                                    * rate_alpha)
        rates[:, :, n_faces + 2] = rate_alpha
        rates[:, :, n_faces + 3] = fleck_factor_f32 * rate_alpha

        self.n_faces = n_faces
        self.in_region = in_region
        self.in_lump = in_lump
        self.source_fraction = source_fraction
        self.leak = leak
        self.doppler = doppler
        self.emission_fraction = emission_fraction
        self.lump_leak = lump_leak
        self.lump_doppler = lump_doppler
        self.lump_alpha = lump_alpha
        self.lump_emission_fraction = lump_emission_fraction
        self.lump_weight = lump_weight
        self.rates = rates
        # The distributions of a lump packet at an event
        self.lump_leak_cumulative = tch.cumsum(
            (tch.where(in_lump, source_fraction, zeros)[:, :, None] * leak).permute(0, 2, 1),
            dim=2).contiguous()
        self.lump_doppler_cumulative = tch.cumsum(lump_edge_weight, dim=1)
        self.lump_scatter_cumulative = tch.cumsum(tch.where(in_lump, zeros, source_alpha_abs),
                                                  dim=1)
        self.emission_cumulative = emission_table.cumulative
        self.neighbor = neighbor.to(tch.int32)
        self.border_condition = border_condition
        self.expansion_rate = expansion_rate.to(tch.float32)

class KernelTables:
    """
    The DdmcTables structure for one transport device, with the tensors that
    its pointers refer to.

    Parameters
    ----------
    region_tables : RegionTables
    mesh : Mesh
    geometry : module
        The geometry module of the mesh class.
    device : torch device
    tallies : StepTallies
        The tallies of the step on `device`, to which the kernel adds.
    dt : float
        Length of the time step [s].
    t_eps : float
        A packet with less time than this is at the end of its step [s].
    uses_velocity : bool
        The frame transforms use the flow velocity.
    path_absorbed_tally : bool
        Make the tally of E * path * absorption, which is a check of the
        J_nu tally.

    Attributes
    ----------
    struct : Kernel.DdmcTables
    tallies : StepTallies
    in_region : tch.Tensor
        (n_cells, n_bins) bool, the region on `device`.
    J_lump_tally : tch.Tensor
        (n_cells,) sum of E * path of the packets in the lump of each cell
        since the last SpreadLump call [erg cm].
    E_path_absorbed_tally : tch.Tensor or None
        (n_cells,) sum of E * path * absorption [erg].
    """

    def __init__(self, region_tables, mesh, geometry, device, tallies, dt, t_eps,
                 uses_velocity, path_absorbed_tally=False):
        device = tch.device(device)
        self.device = device
        self.tallies = tallies
        self.dt = float(dt)
        self.tensors = []

        def Pointer(tensor, dtype):
            tensor = tensor.to(device=device, dtype=dtype)
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            self.tensors.append(tensor)
            return tensor.data_ptr()

        n_cells, n_bins = mesh.n_cells, mesh.spectrum.n_bins
        self.in_region = region_tables.in_region.to(device)
        self.lump_weight = region_tables.lump_weight.to(device)
        self.has_lump = bool(region_tables.in_lump.any())
        self.J_lump_tally = tch.zeros(n_cells, dtype=tch.float64, device=device)
        self.E_path_absorbed_tally = (tch.zeros(n_cells, dtype=tch.float64, device=device)
                                      if path_absorbed_tally else None)
        struct = Kernel.DdmcTables()
        struct.J_nu_tally = tallies.J_nu.data_ptr()
        struct.J_lump_tally = self.J_lump_tally.data_ptr()
        struct.E_absorbed_tally = tallies.E_absorbed.data_ptr()
        struct.E_path_absorbed_tally = (self.E_path_absorbed_tally.data_ptr()
                                        if path_absorbed_tally else None)
        struct.E_border_tally = tallies.E_border.data_ptr()
        struct.rates = Pointer(region_tables.rates, tch.float32)
        struct.in_region = Pointer(self.in_region, tch.int8)
        struct.in_lump = Pointer(region_tables.in_lump, tch.int8)
        struct.neighbor = Pointer(region_tables.neighbor, tch.int32)
        struct.border_condition = Pointer(region_tables.border_condition, tch.int32)
        struct.lump_leak_cumulative = Pointer(region_tables.lump_leak_cumulative, tch.float64)
        struct.lump_doppler_cumulative = Pointer(region_tables.lump_doppler_cumulative,
                                                 tch.float64)
        struct.lump_scatter_cumulative = Pointer(region_tables.lump_scatter_cumulative,
                                                 tch.float64)
        struct.emission_cumulative = Pointer(region_tables.emission_cumulative, tch.float64)
        struct.nu_edges = Pointer(mesh.spectrum.nu_edges, tch.float64)
        struct.expansion_rate = Pointer(region_tables.expansion_rate, tch.float32)
        struct.geometry_values_0, struct.geometry_values_1 = (
            Pointer(values, tch.float64) for values in geometry.KernelGeometry(mesh, device))
        struct.n_cells, struct.n_bins = n_cells, n_bins
        struct.n_faces = region_tables.n_faces
        struct.geometry = geometry.GEOMETRY
        struct.homologous = int(uses_velocity)
        struct.r_0_is_zero = int(mesh.flow.r_0 == 0.0)
        # The census moves the packets with the mesh.  This rule uses the flow
        # of the mesh and not the velocity of the frame transforms: a
        # homologous mesh moves also when the transforms use zero velocity
        struct.census_moves = int(mesh.flow.kind == "homologous")
        struct.c_light = cst.c_light
        struct.t_expansion = float(mesh.t)
        struct.r_0 = float(mesh.flow.r_0)
        struct.t_eps = float(t_eps)
        self.struct = struct

    def SpreadLump(self):
        """
        Divide the tally of the lump of each cell between the bins of the
        lump, and add it to the J_nu tally of the step.  The radiation in a
        lump has the spectrum of the source function, so the weights are the
        source fractions of the bins of the lump.  The function then sets
        the lump tally to zero.
        """
        if self.has_lump:
            self.tallies.J_nu.add_(self.J_lump_tally[:, None] * self.lump_weight)
        self.J_lump_tally.zero_()
