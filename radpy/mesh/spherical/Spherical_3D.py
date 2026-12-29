from dataclasses import dataclass
import math
import torch as tch
from ..Mesh import Mesh
from .Spherical_1D import CheckRadialBorders
from .Spherical_2D import CheckPolarBorders

# The azimuth range is the full circle when its two ends are this near to
# zero and to 2 pi [rad]
FULL_CIRCLE_TOLERANCE = 1e-12

@dataclass
class Spherical3DGeometry:
    """
    Geometry of a spherical mesh with three axes:

    - radius
    - polar angle
    - azimuth

    The cells have a flat index with the radius as the slowest axis and the
    azimuth as the fastest axis:
    cell = (i_r * n_phi + i_phi) * n_theta + i_theta.

    Attributes
    ----------
    r_borders : tch.Tensor
        (n_r + 1,) radii of the shell borders [cm].
    phi_borders : tch.Tensor
        (n_phi + 1,) polar angles of the cone borders [rad], from the +z axis.
    theta_borders : tch.Tensor
        (n_theta + 1,) azimuths of the half-plane borders [rad], from the +x
        axis in the direction of the +y axis.
    velocity_borders : tch.Tensor
        (n_r + 1,) radial velocity of the shell borders [cm/s].
    volume : tch.Tensor
        (n_cells,) cell volumes [cm^3].
    """
    r_borders: tch.Tensor
    phi_borders: tch.Tensor
    theta_borders: tch.Tensor
    velocity_borders: tch.Tensor
    volume: tch.Tensor

    @property
    def n_r(self):
        return int(self.r_borders.numel()) - 1

    @property
    def n_phi(self):
        return int(self.phi_borders.numel()) - 1

    @property
    def n_theta(self):
        return int(self.theta_borders.numel()) - 1

    def CellIndex(self):
        """(i_r, i_phi, i_theta) axis indices of each flat cell index."""
        cell = tch.arange(self.n_r * self.n_phi * self.n_theta, device=self.r_borders.device)
        i_r = cell // (self.n_phi * self.n_theta)
        cell_in_shell = cell - i_r * (self.n_phi * self.n_theta)
        i_phi = cell_in_shell // self.n_theta
        return i_r, i_phi, cell_in_shell - i_phi * self.n_theta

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

    @property
    def theta_low(self):
        """(n_cells,) smaller azimuth of each cell [rad]."""
        return self.theta_borders[self.CellIndex()[2]]

    @property
    def theta_high(self):
        """(n_cells,) larger azimuth of each cell [rad]."""
        return self.theta_borders[self.CellIndex()[2] + 1]

def CheckAzimuthBorders(theta_borders):
    """Check the azimuths of the half-plane borders of a spherical mesh."""
    if theta_borders.ndim != 1 or theta_borders.numel() < 2:
        raise ValueError("theta_borders must be a 1D array of two or more angles.")
    if not bool(tch.all(theta_borders[1:] > theta_borders[:-1])):
        raise ValueError("theta_borders must increase.")
    if (float(theta_borders[0]) < 0.0
            or float(theta_borders[-1]) > 2.0 * math.pi + FULL_CIRCLE_TOLERANCE):
        raise ValueError("theta_borders must be in the range [0, 2 pi].")

class Spherical3D(Mesh):
    """
    Spherical mesh with three axes:

    - radius
    - polar angle
    - azimuth

    Parameters
    ----------
    r_borders : array
        (n_r + 1,) radii of the shell borders [cm], in increasing order.
    phi_borders : array
        (n_phi + 1,) polar angles of the cone borders [rad] in [0, pi], in
        increasing order.  phi is the angle from the +z axis.
    theta_borders : array
        (n_theta + 1,) azimuths of the half-plane borders [rad] in
        [0, 2 pi], in increasing order.  theta is the angle about the z axis
        from the +x axis in the direction of the +y axis.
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

    When theta_borders goes from 0 to 2 pi, the azimuth cells are a full
    circle: the last azimuth cell is the neighbor of the first, and the mesh
    has no azimuth border.  For all other ranges, the mesh is a wedge with
    the borders "theta_low" and "theta_high".
    """

    def __init__(self, r_borders, phi_borders, theta_borders, flow="static", t=None, r_0=0.0,
                 device=None):
        r_borders = tch.as_tensor(r_borders, dtype=tch.float64)
        phi_borders = tch.as_tensor(phi_borders, dtype=tch.float64)
        theta_borders = tch.as_tensor(theta_borders, dtype=tch.float64)
        n_cells = ((r_borders.numel() - 1) * (phi_borders.numel() - 1)
                   * (theta_borders.numel() - 1))
        super().__init__(n_cells, flow=flow, t=t, r_0=r_0, device=device)
        r_borders = r_borders.to(device=self.device, dtype=self.dtype).clone()
        phi_borders = phi_borders.to(device=self.device, dtype=self.dtype).clone()
        theta_borders = theta_borders.to(device=self.device, dtype=self.dtype).clone()
        CheckRadialBorders(r_borders, self.flow)
        CheckPolarBorders(phi_borders)
        CheckAzimuthBorders(theta_borders)
        self.geometry = Spherical3DGeometry(
            r_borders=r_borders, phi_borders=phi_borders, theta_borders=theta_borders,
            velocity_borders=self.flow.NodeVelocity(r_borders, self.t),
            volume=None)
        self.geometry.volume = self.ComputeVolume()
        self.shape = (self.geometry.n_r, self.geometry.n_phi, self.geometry.n_theta)
        if float(r_borders[0]) > 0.0:
            self.borders["r_inner"] = "reflect"
        self.borders["r_outer"] = "open"
        if float(phi_borders[0]) > 0.0:
            self.borders["phi_low"] = "reflect"
        if float(phi_borders[-1]) < math.pi - 1e-12:
            self.borders["phi_high"] = "reflect"
        is_full_circle = (float(theta_borders[0]) <= FULL_CIRCLE_TOLERANCE
                          and float(theta_borders[-1]) >= 2.0 * math.pi - FULL_CIRCLE_TOLERANCE)
        if not is_full_circle:
            self.borders["theta_low"] = "reflect"
            self.borders["theta_high"] = "reflect"

    def _CheckBorder(self, name, condition):
        if name == "r_inner" and condition == "open":
            raise ValueError("The border r_inner of a hollow sphere accepts only "
                             "'absorb' or 'reflect'.")

    def ComputeVolume(self):
        geometry = self.geometry
        i_r, i_phi, i_theta = geometry.CellIndex()
        r_outer = geometry.r_borders[i_r + 1]
        r_inner = geometry.r_borders[i_r]
        cos_borders = tch.cos(geometry.phi_borders)
        cos_difference = cos_borders[i_phi] - cos_borders[i_phi + 1]
        theta_difference = geometry.theta_borders[i_theta + 1] - geometry.theta_borders[i_theta]
        return (1.0 / 3.0) * (r_outer ** 3 - r_inner ** 3) * cos_difference * theta_difference

    # A radial flow moves no point across a cone or a half-plane of the mesh,
    # so only the shell borders move
    def MoveNodes(self, t_old, t_new):
        self.geometry.r_borders = self.flow.NodeMap(self.geometry.r_borders, t_old, t_new)
        self.geometry.velocity_borders = self.flow.NodeVelocity(self.geometry.r_borders,
                                                                t_new)
