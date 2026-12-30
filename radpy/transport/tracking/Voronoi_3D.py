import torch as tch
from ...mesh.voronoi.Voronoi_3D import WALL_BORDERS

GEOMETRY = 3
# Faces 0 to 5 are the walls of the box.  The faces between two cells have no
# face number
FACE_BORDERS = WALL_BORDERS
# Largest number of positions for which one search step makes its temporary
# tensors.  Each position needs one row for each face of its cell
N_POSITIONS_PER_SEARCH = 1 << 20

def _NearerNeighbor(geometry, connectivity, X, cell, distance_squared):
    """
    The neighbor cell whose center is nearest to each position.

    Parameters
    ----------
    cell : tch.Tensor
        (N,) a cell for each position.
    distance_squared : tch.Tensor
        (N,) square of the distance to the center of `cell`.

    Returns
    -------
    cell, distance_squared : tch.Tensor
        (N,) the neighbor cell and the square of the distance to its center.
        These are the input values when no neighbor has a nearer center.
    """
    n_positions = int(cell.numel())
    face_start = connectivity.face_start[cell]
    n_faces = connectivity.face_start[cell + 1] - face_start
    # One row for each pair of a position and a face of its cell
    position = tch.repeat_interleave(tch.arange(n_positions, device=X.device), n_faces)
    row_start = tch.cumsum(n_faces, dim=0) - n_faces
    face_in_cell = tch.arange(position.numel(), device=X.device) - row_start[position]
    neighbor = connectivity.face_neighbor[face_start[position] + face_in_cell]
    is_cell = neighbor >= 0
    position, neighbor = position[is_cell], neighbor[is_cell]
    neighbor_distance = ((X[position] - geometry.cell_centers[neighbor]) ** 2).sum(dim=1)
    nearest_distance = distance_squared.scatter_reduce(0, position, neighbor_distance, "amin")
    is_nearest = ((neighbor_distance == nearest_distance[position])
                  & (neighbor_distance < distance_squared[position]))
    nearest_cell = cell.clone()
    nearest_cell[position[is_nearest]] = neighbor[is_nearest]
    # Two neighbors can have the same distance, and each of them is correct
    return nearest_cell, nearest_distance

def _CellOf(mesh, X):
    """
    (N,) cell of positions in the box.

    The search starts from the cell at the middle of the seed box that holds
    the position.  Each step goes to the neighbor cell with the nearest
    center.  When no neighbor has a nearer center, the position is in the
    cell: a cell is the region that the planes to its neighbors limit.
    """
    geometry = mesh.geometry
    connectivity = geometry.connectivity.To(X.device)
    n_boxes = connectivity.n_seed_boxes
    box_low, box_high = geometry.box_borders[:, 0], geometry.box_borders[:, 1]
    seed_box = ((X - box_low) / (box_high - box_low) * n_boxes).long().clamp(0, n_boxes - 1)
    cell = connectivity.seed_cells[(seed_box[:, 0] * n_boxes + seed_box[:, 1]) * n_boxes
                                   + seed_box[:, 2]]
    distance_squared = ((X - geometry.cell_centers[cell]) ** 2).sum(dim=1)
    for start in range(0, X.shape[0], N_POSITIONS_PER_SEARCH):
        rows = tch.arange(start, min(start + N_POSITIONS_PER_SEARCH, X.shape[0]),
                          device=X.device)
        while rows.numel() > 0:
            new_cell, new_distance = _NearerNeighbor(geometry, connectivity, X[rows],
                                                     cell[rows], distance_squared[rows])
            moves = new_cell != cell[rows]
            rows = rows[moves]
            cell[rows] = new_cell[moves]
            distance_squared[rows] = new_distance[moves]
    return cell

def Locate(mesh, X):
    """
    Cell of each position.

    Returns
    -------
    cell : tch.Tensor
        (N,) cell index, or -1 for a position that is not in the box.
    face : tch.Tensor
        (N,) number of the border face that an outside position is behind.
    """
    box_borders = mesh.geometry.box_borders
    # The columns have the sequence of the wall numbers
    behind_wall = tch.stack((X < box_borders[:, 0], X > box_borders[:, 1]),
                            dim=2).reshape(-1, len(WALL_BORDERS))
    face = behind_wall.to(tch.int8).argmax(dim=1)
    cell = _CellOf(mesh, X)
    return tch.where(behind_wall.any(dim=1), tch.full_like(cell, -1), cell), face

def NearestCell(mesh, X):
    """
    (N,) index of the cell that is nearest to each position.  For a position
    that is not in the box, it is the cell at the nearest point of the box.
    """
    box_borders = mesh.geometry.box_borders
    return _CellOf(mesh, tch.minimum(tch.maximum(X, box_borders[:, 0]), box_borders[:, 1]))

def SamplePosition(mesh, cells):
    """(N, 3) random positions, uniform in the volume of each cell of `cells`."""
    geometry = mesh.geometry
    connectivity = geometry.connectivity
    n_samples = int(cells.numel())
    uniform = tch.rand((n_samples, 4), device=mesh.device, dtype=mesh.dtype)
    # A tetrahedron of the cell, with a probability in proportion to its volume
    tetrahedron = tch.searchsorted(connectivity.tetrahedron_cumulative, cells + uniform[:, 0])
    tetrahedron = tch.minimum(tch.maximum(tetrahedron, connectivity.tetrahedron_start[cells]),
                              connectivity.tetrahedron_start[cells + 1] - 1)
    corners = geometry.vertices[connectivity.tetrahedron_vertices[tetrahedron]]
    # The lengths between sorted uniform numbers are the weights of the
    # corners for a position that is uniform in the tetrahedron
    ordered = tch.sort(uniform[:, 1:], dim=1).values
    corner_weights = tch.diff(ordered, dim=1, prepend=tch.zeros_like(ordered[:, :1]))
    center_weight = 1.0 - ordered[:, -1:]
    return (center_weight * geometry.cell_centers[cells]
            + (corner_weights[:, :, None] * corners).sum(dim=1))

def OutwardNormal(mesh, X, face):
    """(N, 3) unit normal of the border face `face` at X, out of the mesh."""
    normal = tch.zeros_like(X)
    sign = tch.where(face % 2 == 0, -1.0, 1.0).to(X.dtype)
    normal[tch.arange(X.shape[0], device=X.device), face // 2] = sign
    return normal

def FacePlanes(mesh):
    """
    (n_faces, 4) plane of each face.  The first three numbers are a normal
    that points out of the cell.  The last number is the dot product of the
    normal with a point of the plane.

    The plane between two cells is at the middle between their centers, and
    the vector between the centers is its normal.
    """
    geometry = mesh.geometry
    connectivity = geometry.connectivity
    neighbor = connectivity.face_neighbor
    n_faces = tch.diff(connectivity.face_start)
    cell = tch.repeat_interleave(tch.arange(mesh.n_cells, device=mesh.device), n_faces)
    is_wall = neighbor < 0
    center = geometry.cell_centers[cell]
    neighbor_center = geometry.cell_centers[neighbor.clamp_min(0)]
    normal = neighbor_center - center
    plane_point = 0.5 * (neighbor_center + center)
    wall = -1 - neighbor[is_wall]
    normal[is_wall] = OutwardNormal(mesh, normal[is_wall], wall)
    plane_point[is_wall] = geometry.box_borders.reshape(-1)[wall][:, None]
    return tch.cat((normal, (normal * plane_point).sum(dim=1, keepdim=True)), dim=1)

def KernelGeometry(mesh, device):
    """
    The geometry arrays of the kernel on `device`.

    Returns
    -------
    arrays : tuple of tch.Tensor
        - geometry_values_0: plane of each face (FacePlanes)
        - geometry_values_1: first face of each cell
        - geometry_values_2: cell behind each face, or -1 - (number of the
          wall) for a wall of the box
    counts : tuple of int
        - geometry_size_0: number of cells
        - geometry_size_1: number of faces
        - geometry_size_2: 1
    """
    connectivity = mesh.geometry.connectivity
    # The kernel reads all geometry arrays as 64-bit floats, which hold these
    # integers exactly
    arrays = (FacePlanes(mesh).to(device), connectivity.face_start.to(device, tch.float64),
              connectivity.face_neighbor.to(device, tch.float64))
    return arrays, (mesh.n_cells, int(connectivity.face_neighbor.numel()), 1)
