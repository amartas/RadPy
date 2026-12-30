import itertools
import numpy as np
from scipy.spatial import Voronoi, cKDTree

# Largest relative difference between the sum of the cell volumes and the
# volume of the box
VOLUME_TOLERANCE = 1e-9

class Tessellation:
    """
    Voronoi tessellation of a box.  Each position in the box is in the cell
    of the nearest cell center.

    Parameters
    ----------
    cell_centers : np.ndarray
        (n_cells, 3) positions of the cell centers in the box.
    box_borders : np.ndarray
        (3, 2) positions of the walls of the box: the smaller and the larger
        coordinate for each axis.

    Attributes
    ----------
    vertices : np.ndarray
        (n_vertices, 3) positions of the corners of the cells.
    face_start : np.ndarray
        (n_cells + 1,) first face of each cell in face_neighbor.
    face_neighbor : np.ndarray
        (n_faces,) cell behind each face.  For a wall of the box, it is
        -1 - (number of the wall).  The walls have the numbers
        2 * axis + side, and the side is 0 for the smaller coordinate and 1
        for the larger coordinate.
    tetrahedron_start : np.ndarray
        (n_cells + 1,) first tetrahedron of each cell.
    tetrahedron_vertices : np.ndarray
        (n_tetrahedra, 3) corners of each tetrahedron.  The fourth corner is
        the cell center.  The tetrahedra of a cell fill the cell.
    tetrahedron_volume : np.ndarray
        (n_tetrahedra,) volume of each tetrahedron.
    volume : np.ndarray
        (n_cells,) volume of each cell.

    Notes
    -----
    Qhull makes the tessellation of all space.  A wall of the box is a plane
    of this tessellation when each cell at the wall has a mirror image of its
    center behind the wall.  A mirror image takes no volume of the box,
    because each position in the box is nearer to the center than to the
    image.
    """

    def __init__(self, cell_centers, box_borders):
        n_cells = len(cell_centers)
        crosses_wall = self._CellsAtWalls(cell_centers, box_borders)
        points = [cell_centers]
        # Wall of each mirror image
        image_wall = []
        for wall in range(6):
            axis, side = divmod(wall, 2)
            images = cell_centers[crosses_wall[:, wall]].copy()
            images[:, axis] = 2.0 * box_borders[axis, side] - images[:, axis]
            points.append(images)
            image_wall.append(np.full(len(images), wall))
        image_wall = np.concatenate(image_wall)
        diagram = Voronoi(np.concatenate(points))
        point_pairs, ridge_start, ridge_vertices = _Ridges(diagram, n_cells)
        if ridge_vertices.min() < 0:
            raise RuntimeError("The Voronoi tessellation has a cell that the box does not "
                               "close.")

        # A ridge is a face of the one or two cells on its sides
        ridge = np.tile(np.arange(len(point_pairs)), 2)
        cell = point_pairs.T.reshape(-1)
        behind = point_pairs[:, ::-1].T.reshape(-1)
        in_mesh = cell < n_cells
        ridge, cell, behind = ridge[in_mesh], cell[in_mesh], behind[in_mesh]
        neighbor = behind.copy()
        is_wall = behind >= n_cells
        neighbor[is_wall] = -1 - image_wall[behind[is_wall] - n_cells]
        # Rounding can give a cell more than one ridge with the same wall
        faces = np.unique(np.stack((cell, neighbor), axis=1), axis=0)
        self.face_neighbor = faces[:, 1]
        self.face_start = _RowStart(faces[:, 0], n_cells)

        # The face with the corners v_0 to v_n is the triangles
        # (v_0, v_k, v_k+1), and each triangle is the base of a tetrahedron
        order = np.argsort(cell, kind="stable")
        ridge, cell = ridge[order], cell[order]
        n_triangles = np.diff(ridge_start)[ridge] - 2
        triangle_cell = np.repeat(cell, n_triangles)
        first_corner = np.repeat(ridge_start[ridge], n_triangles)
        triangle_in_face = (np.arange(n_triangles.sum())
                            - np.repeat(np.cumsum(n_triangles) - n_triangles, n_triangles))
        corners = np.stack((ridge_vertices[first_corner],
                            ridge_vertices[first_corner + triangle_in_face + 1],
                            ridge_vertices[first_corner + triangle_in_face + 2]), axis=1)
        used_vertices, corners = np.unique(corners, return_inverse=True)
        self.vertices = diagram.vertices[used_vertices]
        self.tetrahedron_vertices = corners.reshape(-1, 3)
        self.tetrahedron_start = _RowStart(triangle_cell, n_cells)
        edges = self.vertices[self.tetrahedron_vertices] - cell_centers[triangle_cell][:, None]
        self.tetrahedron_volume = np.abs(np.einsum(
            "ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))) / 6.0
        self.volume = np.bincount(triangle_cell, weights=self.tetrahedron_volume,
                                  minlength=n_cells)
        self._Check(box_borders)

    @staticmethod
    def _CellsAtWalls(cell_centers, box_borders):
        """
        (n_cells, 6) bool.  The cell, in the tessellation without the walls,
        goes through the wall.
        """
        n_cells = len(cell_centers)
        # Eight guard points around the box close all cells.  They are so far
        # away that they take no volume of the box
        middle = box_borders.mean(axis=1)
        diagonal = np.linalg.norm(box_borders[:, 1] - box_borders[:, 0])
        guard_points = middle + 2.0 * diagonal * np.array(
            list(itertools.product((-1.0, 1.0), repeat=3)))
        diagram = Voronoi(np.concatenate((cell_centers, guard_points)))
        point_pairs, ridge_start, ridge_vertices = _Ridges(diagram, n_cells)
        crosses_wall = np.zeros((n_cells, 6), dtype=bool)
        vertex_pairs = np.repeat(point_pairs, np.diff(ridge_start), axis=0)
        vertices = diagram.vertices[ridge_vertices]
        for wall in range(6):
            axis, side = divmod(wall, 2)
            is_behind = (vertices[:, axis] > box_borders[axis, 1] if side == 1
                         else vertices[:, axis] < box_borders[axis, 0])
            cells = np.unique(vertex_pairs[is_behind])
            crosses_wall[cells[cells < n_cells], wall] = True
        return crosses_wall

    def _Check(self, box_borders):
        empty = np.nonzero(~(self.volume > 0.0))[0]
        if len(empty):
            raise ValueError(f"The Voronoi cell {empty[0]} has no volume.  Two cell centers "
                             f"are at the same position or almost at the same position.")
        box_volume = np.prod(box_borders[:, 1] - box_borders[:, 0])
        difference = self.volume.sum() / box_volume - 1.0
        if abs(difference) > VOLUME_TOLERANCE:
            raise RuntimeError(f"The volumes of the Voronoi cells do not add to the volume of "
                               f"the box.  The relative difference is {difference:.3e}.")

def _Ridges(diagram, n_cells):
    """
    The ridges of a scipy Voronoi diagram that are a face of one of the first
    n_cells points.  A ridge is the polygon between two points.

    Returns
    -------
    point_pairs : np.ndarray
        (n_ridges, 2) the two points of each ridge.
    ridge_start : np.ndarray
        (n_ridges + 1,) first entry of each ridge in ridge_vertices.
    ridge_vertices : np.ndarray
        The corners of each ridge, in their sequence around the polygon.
    """
    is_face = (diagram.ridge_points < n_cells).any(axis=1)
    polygons = list(itertools.compress(diagram.ridge_vertices, is_face))
    n_corners = np.fromiter(map(len, polygons), dtype=np.int64, count=len(polygons))
    ridge_vertices = np.fromiter(itertools.chain.from_iterable(polygons), dtype=np.int64,
                                 count=int(n_corners.sum()))
    return (diagram.ridge_points[is_face].astype(np.int64),
            np.concatenate(([0], np.cumsum(n_corners))), ridge_vertices)

def _RowStart(row, n_rows):
    """(n_rows + 1,) first entry of each row, for entries in the sequence of the rows."""
    return np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n_rows))))

def SeedCells(cell_centers, box_borders, n_boxes):
    """
    (n_boxes^3,) the cell at the middle of each box of a regular grid with
    n_boxes boxes along each axis.  The z axis is the fastest axis.
    """
    middle = (np.arange(n_boxes) + 0.5) / n_boxes
    positions = np.stack(np.meshgrid(middle, middle, middle, indexing="ij"),
                         axis=-1).reshape(-1, 3)
    width = box_borders[:, 1] - box_borders[:, 0]
    return cKDTree(cell_centers).query(box_borders[:, 0] + positions * width)[1]
