from dataclasses import dataclass, fields
import numpy as np
import torch as tch
from ..Mesh import Mesh
from .Tessellation import Tessellation, SeedCells

# Name of each wall of the box.  The position of a name is the number of the
# wall
WALL_BORDERS = ("x_low", "x_high", "y_low", "y_high", "z_low", "z_high")

@dataclass
class VoronoiConnectivity:
    """
    The parts of a Voronoi mesh that do not change when the mesh expands.  A
    homologous expansion about the origin multiplies all positions by the
    same number, so each cell keeps its neighbors and its shape.

    The faces of all cells are in one list, in the sequence of the cells.  A
    cell can have any number of faces.

    Attributes
    ----------
    face_start : tch.Tensor
        (n_cells + 1,) first face of each cell.
    face_neighbor : tch.Tensor
        (n_faces,) cell behind each face.  For a wall of the box, it is
        -1 - (position of the wall in WALL_BORDERS).
    tetrahedron_start : tch.Tensor
        (n_cells + 1,) first tetrahedron of each cell.  The tetrahedra of a
        cell fill the cell.
    tetrahedron_vertices : tch.Tensor
        (n_tetrahedra, 3) the mesh vertices at three corners of each
        tetrahedron.  The fourth corner is the cell center.
    tetrahedron_cumulative : tch.Tensor
        (n_tetrahedra,) index of the cell, plus the volume of this
        tetrahedron and of the tetrahedra of the cell before it as a fraction
        of the cell volume.  The numbers increase across the full list.
    volume_fraction : tch.Tensor
        (n_cells,) cell volume divided by the volume of the box.
    seed_cells : tch.Tensor
        (n_seed_boxes^3,) the cell at the middle of each box of a regular
        grid that divides the mesh box into n_seed_boxes parts along each
        axis.  The z axis is the fastest axis.  A search for the cell of a
        position starts from this cell.
    n_seed_boxes : int
    """
    face_start: tch.Tensor
    face_neighbor: tch.Tensor
    tetrahedron_start: tch.Tensor
    tetrahedron_vertices: tch.Tensor
    tetrahedron_cumulative: tch.Tensor
    volume_fraction: tch.Tensor
    seed_cells: tch.Tensor
    n_seed_boxes: int

    def To(self, device):
        """The same connectivity on `device`."""
        if self.face_start.device == tch.device(device):
            return self
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        return VoronoiConnectivity(**{
            name: value.to(device) if isinstance(value, tch.Tensor) else value
            for name, value in values.items()})

@dataclass
class Voronoi3DGeometry:
    """
    Geometry of a Voronoi mesh in a box.  A position in the box is in the
    cell of the nearest cell center.

    Attributes
    ----------
    cell_centers : tch.Tensor
        (n_cells, 3) positions of the cell centers [cm].
    box_borders : tch.Tensor
        (3, 2) positions of the walls of the box [cm]: the smaller and the
        larger coordinate for each axis.
    vertices : tch.Tensor
        (n_vertices, 3) positions of the corners of the cells [cm].
    volume : tch.Tensor
        (n_cells,) cell volumes [cm^3].
    connectivity : VoronoiConnectivity
        The faces and the tetrahedra of the cells.
    """
    cell_centers: tch.Tensor
    box_borders: tch.Tensor
    vertices: tch.Tensor
    volume: tch.Tensor
    connectivity: VoronoiConnectivity

def CheckCellCenters(cell_centers, box_borders):
    """Check the cell centers and the box of a Voronoi mesh."""
    if box_borders.shape != (3, 2):
        raise ValueError(f"box_borders must have the shape (3, 2), but it has the shape "
                         f"{tuple(box_borders.shape)}.")
    if not np.all(box_borders[:, 1] > box_borders[:, 0]):
        raise ValueError("The second column of box_borders must be larger than the first "
                         "column.")
    if cell_centers.ndim != 2 or cell_centers.shape[1] != 3 or len(cell_centers) == 0:
        raise ValueError(f"cell_centers must have the shape (n_cells, 3), but it has the "
                         f"shape {tuple(cell_centers.shape)}.")
    if not np.all((cell_centers > box_borders[:, 0]) & (cell_centers < box_borders[:, 1])):
        raise ValueError("Each cell center must be in the box.")

class Voronoi3D(Mesh):
    """
    Voronoi mesh in a box.  The user gives the cell centers, and each cell is
    the part of the box that is nearer to its center than to all other
    centers.

    Parameters
    ----------
    cell_centers : array
        (n_cells, 3) positions of the cell centers [cm].  The cells of the
        mesh have the sequence of this array.
    box_borders : array
        (3, 2) positions of the walls of the box [cm]: the smaller and the
        larger coordinate for each axis.
    flow : str or Flow
        "static" or "homologous".  A homologous flow must expand about the
        origin (r_0 = 0).
    t : float, optional
        Time of the mesh state [s].  A homologous mesh needs t > 0.
    device : torch device, optional
        Home device of all fields.

    Notes
    -----
    The borders are the walls of the box, and their default condition is
    "open":

    - "x_low" and "x_high"
    - "y_low" and "y_high"
    - "z_low" and "z_high"
    """

    def __init__(self, cell_centers, box_borders, flow="static", t=None, device=None):
        cell_centers = tch.as_tensor(cell_centers, dtype=tch.float64).cpu().numpy()
        box_borders = tch.as_tensor(box_borders, dtype=tch.float64).cpu().numpy()
        CheckCellCenters(cell_centers, box_borders)
        super().__init__(len(cell_centers), flow=flow, t=t, device=device)
        # Only a flow that multiplies all positions by one number changes the
        # Voronoi cells of the old centers into those of the new centers
        if self.flow.moves and not (self.flow.kind == "homologous" and self.flow.r_0 == 0.0):
            raise ValueError("A Voronoi mesh that moves needs a homologous flow with r_0 = 0.")

        def ToMesh(values):
            return tch.as_tensor(values).to(self.device)

        cells = Tessellation(cell_centers, box_borders)
        n_seed_boxes = max(1, round(self.n_cells ** (1.0 / 3.0)))
        n_tetrahedra = np.diff(cells.tetrahedron_start)
        connectivity = VoronoiConnectivity(
            face_start=ToMesh(cells.face_start),
            face_neighbor=ToMesh(cells.face_neighbor),
            tetrahedron_start=ToMesh(cells.tetrahedron_start),
            tetrahedron_vertices=ToMesh(cells.tetrahedron_vertices),
            tetrahedron_cumulative=ToMesh(np.cumsum(
                cells.tetrahedron_volume / np.repeat(cells.volume, n_tetrahedra))),
            volume_fraction=ToMesh(cells.volume / cells.volume.sum()),
            seed_cells=ToMesh(SeedCells(cell_centers, box_borders, n_seed_boxes)),
            n_seed_boxes=n_seed_boxes)
        self.geometry = Voronoi3DGeometry(
            cell_centers=ToMesh(cell_centers).clone(), box_borders=ToMesh(box_borders).clone(),
            vertices=ToMesh(cells.vertices), volume=None, connectivity=connectivity)
        self.geometry.volume = self.ComputeVolume()
        for name in WALL_BORDERS:
            self.borders[name] = "open"

    def ComputeVolume(self):
        box_borders = self.geometry.box_borders
        box_volume = tch.prod(box_borders[:, 1] - box_borders[:, 0])
        return self.geometry.connectivity.volume_fraction * box_volume

    # With r_0 = 0, the flow multiplies the radius of each node by one number,
    # which is the same as this product for each coordinate
    def MoveNodes(self, t_old, t_new):
        geometry = self.geometry
        geometry.cell_centers = self.flow.NodeMap(geometry.cell_centers, t_old, t_new)
        geometry.box_borders = self.flow.NodeMap(geometry.box_borders, t_old, t_new)
        geometry.vertices = self.flow.NodeMap(geometry.vertices, t_old, t_new)
