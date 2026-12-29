from dataclasses import dataclass
import math
import torch as tch
from ..Mesh import Mesh
from .Spherical_1D import CheckRadialBorders

@dataclass
class Spherical2DGeometry:
    """
    Geometry of a spherical mesh with a radius axis and a polar angle axis.
    The mesh has symmetry about the z axis.

    The cells have a flat index with the radius as the slowest axis:
    cell = i_r * n_phi + i_phi.

    Attributes
    ----------
    r_borders : tch.Tensor
        (n_r + 1,) radii of the shell borders [cm].
    phi_borders : tch.Tensor
        (n_phi + 1,) polar angles of the cone borders [rad], from the +z axis.
    velocity_borders : tch.Tensor
        (n_r + 1,) radial velocity of the shell borders [cm/s].
    volume : tch.Tensor
        (n_cells,) cell volumes [cm^3].
    """
    r_borders: tch.Tensor
    phi_borders: tch.Tensor
    velocity_borders: tch.Tensor
    volume: tch.Tensor

    @property
    def n_r(self):
        return int(self.r_borders.numel()) - 1

    @property
    def n_phi(self):
        return int(self.phi_borders.numel()) - 1

    def CellIndex(self):
        """(i_r, i_phi) axis indices of each flat cell index."""
        cell = tch.arange(self.n_r * self.n_phi, device=self.r_borders.device)
        i_r = cell // self.n_phi
        return i_r, cell - i_r * self.n_phi

    @property
    def r_inner(self):
        """(n_cells,) inner radius of each cell [cm]."""
        return self.r_borders[self.CellIndex()[0]]

    @property
    def r_outer(self):
        """(n_cells,) outer radius of each cell [cm]."""
        return self.r_borders[self.CellIndex()[0] + 1]

    @property
    def phi_low(self):
        """(n_cells,) smaller polar angle of each cell [rad]."""
        return self.phi_borders[self.CellIndex()[1]]

    @property
    def phi_high(self):
        """(n_cells,) larger polar angle of each cell [rad]."""
        return self.phi_borders[self.CellIndex()[1] + 1]

def CheckPolarBorders(phi_borders):
    """Check the polar angles of the cone borders of a spherical mesh."""
    if phi_borders.ndim != 1 or phi_borders.numel() < 2:
        raise ValueError("phi_borders must be a 1D array of two or more angles.")
    if not bool(tch.all(phi_borders[1:] > phi_borders[:-1])):
        raise ValueError("phi_borders must increase.")
    if float(phi_borders[0]) < 0.0 or float(phi_borders[-1]) > math.pi + 1e-12:
        raise ValueError("phi_borders must be in the range [0, pi].")

class Spherical2D(Mesh):
    """
    Spherical mesh with a radius axis and a polar angle axis.

    Parameters
    ----------
    r_borders : array
        (n_r + 1,) radii of the shell borders [cm], in increasing order.
    phi_borders : array
        (n_phi + 1,) polar angles of the cone borders [rad] in [0, pi], in
        increasing order.  phi is the angle from the +z axis.
    flow : str or Flow
        "static" or "homologous".
    t : float, optional
        Time of the mesh state [s].  A homologous mesh needs t > 0.
    r_0 : float
        Radius about which a homologous flow expands [cm].
    device : torch device, optional
        Home device of all fields.

    Notes
    -----
    The borders are:

    - "r_outer"
    - "r_inner" when the first radius is larger than zero
    - "phi_low" and "phi_high" when the polar range does not reach the axis
      on that side
    """

    def __init__(self, r_borders, phi_borders, flow="static", t=None, r_0=0.0,
                 device=None):
        r_borders = tch.as_tensor(r_borders, dtype=tch.float64)
        phi_borders = tch.as_tensor(phi_borders, dtype=tch.float64)
        n_cells = (r_borders.numel() - 1) * (phi_borders.numel() - 1)
        super().__init__(n_cells, flow=flow, t=t, r_0=r_0, device=device)
        r_borders = r_borders.to(device=self.device, dtype=self.dtype).clone()
        phi_borders = phi_borders.to(device=self.device, dtype=self.dtype).clone()
        CheckRadialBorders(r_borders, self.flow)
        CheckPolarBorders(phi_borders)
        self.geometry = Spherical2DGeometry(
            r_borders=r_borders, phi_borders=phi_borders,
            velocity_borders=self.flow.NodeVelocity(r_borders, self.t),
            volume=None)
        self.geometry.volume = self.ComputeVolume()
        self.shape = (self.geometry.n_r, self.geometry.n_phi)
        if float(r_borders[0]) > 0.0:
            self.borders["r_inner"] = "reflect"
        self.borders["r_outer"] = "open"
        if float(phi_borders[0]) > 0.0:
            self.borders["phi_low"] = "reflect"
        if float(phi_borders[-1]) < math.pi - 1e-12:
            self.borders["phi_high"] = "reflect"

    def _CheckBorder(self, name, condition):
        if name == "r_inner" and condition == "open":
            raise ValueError("The border r_inner of a hollow sphere accepts only "
                             "'absorb' or 'reflect'.")

    def ComputeVolume(self):
        geometry = self.geometry
        i_r, i_phi = geometry.CellIndex()
        r_outer = geometry.r_borders[i_r + 1]
        r_inner = geometry.r_borders[i_r]
        cos_borders = tch.cos(geometry.phi_borders)
        cos_difference = cos_borders[i_phi] - cos_borders[i_phi + 1]
        return (2.0 / 3.0) * math.pi * (r_outer ** 3 - r_inner ** 3) * cos_difference

    def MoveNodes(self, t_old, t_new):
        self.geometry.r_borders = self.flow.NodeMap(self.geometry.r_borders, t_old, t_new)
        self.geometry.velocity_borders = self.flow.NodeVelocity(self.geometry.r_borders,
                                                                t_new)
