from dataclasses import dataclass
import math
import torch as tch
from ..Mesh import Mesh

@dataclass
class Spherical1DGeometry:
    """
    Geometry of a mesh of concentric spherical shells.

    Attributes
    ----------
    r_borders : tch.Tensor
        (n_cells + 1,) radii of the shell borders [cm].
    velocity_borders : tch.Tensor
        (n_cells + 1,) radial velocity of the shell borders [cm/s].
    volume : tch.Tensor
        (n_cells,) cell volumes [cm^3].
    """
    r_borders: tch.Tensor
    velocity_borders: tch.Tensor
    volume: tch.Tensor

    @property
    def r_inner(self):
        """(n_cells,) inner radius of each cell [cm]."""
        return self.r_borders[:-1]

    @property
    def r_outer(self):
        """(n_cells,) outer radius of each cell [cm]."""
        return self.r_borders[1:]

    @property
    def r_center(self):
        """(n_cells,) radius at the middle of each cell [cm]."""
        return 0.5 * (self.r_borders[:-1] + self.r_borders[1:])

def CheckRadialBorders(r_borders, flow):
    """Check the radii of the shell borders of a spherical mesh."""
    if r_borders.ndim != 1 or r_borders.numel() < 2:
        raise ValueError("r_borders must be a 1D array of two or more radii.")
    if not bool(tch.all(r_borders[1:] > r_borders[:-1])):
        raise ValueError("r_borders must increase.")
    if float(r_borders[0]) < 0.0:
        raise ValueError(f"The first radius must be zero or more, but it is "
                         f"{float(r_borders[0])}.")
    if flow.moves and float(r_borders[0]) < flow.r_0 - 1e-6 * abs(flow.r_0):
        raise ValueError(f"All r_borders must be r_0 ({flow.r_0}) or more, but the "
                         f"first radius is {float(r_borders[0])}.")

class Spherical1D(Mesh):
    """
    Mesh of concentric spherical shells.

    Parameters
    ----------
    r_borders : array
        (n_cells + 1,) radii of the shell borders [cm], in increasing order.
    flow : str or Flow
        "static" or "homologous".
    t : float, optional
        Time of the mesh state [s].  A homologous mesh needs t > 0.
    r_0 : float
        Radius about which a homologous flow expands [cm].
    device : torch device, optional
        Home device of all fields.  The default is the device of
        radpy.settings.

    Notes
    -----
    The borders are "r_outer" and, when the first radius is larger than
    zero, "r_inner".
    """

    def __init__(self, r_borders, flow="static", t=None, r_0=0.0, device=None):
        r_borders = tch.as_tensor(r_borders, dtype=tch.float64)
        super().__init__(r_borders.numel() - 1, flow=flow, t=t, r_0=r_0, device=device)
        r_borders = r_borders.to(device=self.device, dtype=self.dtype).clone()
        CheckRadialBorders(r_borders, self.flow)
        self.geometry = Spherical1DGeometry(
            r_borders=r_borders,
            velocity_borders=self.flow.NodeVelocity(r_borders, self.t),
            volume=None)
        self.geometry.volume = self.ComputeVolume()
        if float(r_borders[0]) > 0.0:
            self.borders["r_inner"] = "reflect"
        self.borders["r_outer"] = "open"

    def _CheckBorder(self, name, condition):
        if name == "r_inner" and condition == "open":
            raise ValueError("The border r_inner of a hollow sphere accepts only "
                             "'absorb' or 'reflect'.")

    def ComputeVolume(self):
        r_outer = self.geometry.r_outer
        r_inner = self.geometry.r_inner
        return (4.0 / 3.0) * math.pi * (r_outer ** 3 - r_inner ** 3)

    def MoveNodes(self, t_old, t_new):
        self.geometry.r_borders = self.flow.NodeMap(self.geometry.r_borders, t_old, t_new)
        self.geometry.velocity_borders = self.flow.NodeVelocity(self.geometry.r_borders,
                                                                t_new)
