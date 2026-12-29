import torch as tch

GEOMETRY = 0
N_FACES = 2
# Face 0 is the inner sphere of a cell and face 1 is the outer sphere
FACE_BORDERS = ("r_inner", "r_outer")

def FaceAreaOverVolume(mesh):
    """
    (n_cells, 2) area of each face divided by the cell volume [cm^-1]:
    3 r_face^2 / (r_outer^3 - r_inner^3).
    """
    geometry = mesh.geometry
    r_faces = tch.stack([geometry.r_inner, geometry.r_outer], dim=1)
    cubes_difference = geometry.r_outer ** 3 - geometry.r_inner ** 3
    return 3.0 * r_faces ** 2 / cubes_difference[:, None]

def FaceWidth(mesh):
    """
    (n_cells, 2) length of the cell along the normal of each face [cm].  The
    two faces of a shell have the radial direction as their normal.
    """
    return RegionWidth(mesh)[:, None].expand(mesh.n_cells, N_FACES)

def Neighbor(mesh):
    """(n_cells, 2) cell behind each face, or -1 for a face with no cell behind it."""
    cells = tch.arange(mesh.n_cells, device=mesh.geometry.r_borders.device)
    outer = tch.where(cells + 1 < mesh.n_cells, cells + 1, tch.full_like(cells, -1))
    return tch.stack([cells - 1, outer], dim=1)

def RegionWidth(mesh):
    """(n_cells,) radial width of each shell [cm]."""
    return mesh.geometry.r_outer - mesh.geometry.r_inner

def ExpansionRate(mesh):
    """
    (n_cells,) (1 / 3) div v of the flow, as the mean of the cell [s^-1].

    Notes
    -----
    The volume integral of div v is the flux of the velocity through the two
    spheres, so the mean of div v in the cell is
    3 (r_outer^2 v_outer - r_inner^2 v_inner) / (r_outer^3 - r_inner^3).
    The function returns one third of this value.  For a homologous flow
    about the center, the rate is 1 / t.
    """
    geometry = mesh.geometry
    if not mesh.flow.moves:
        return tch.zeros_like(geometry.r_inner)
    velocity_inner = geometry.velocity_borders[:-1]
    velocity_outer = geometry.velocity_borders[1:]
    return ((geometry.r_outer ** 2 * velocity_outer - geometry.r_inner ** 2 * velocity_inner)
            / (geometry.r_outer ** 3 - geometry.r_inner ** 3))

def InnerSpeed(mesh):
    """(n_cells,) speed of the inner border of each shell [cm s^-1]."""
    return mesh.geometry.velocity_borders[:-1].abs()

def KernelGeometry(mesh, device):
    """
    The geometry arrays of the kernel on `device`.

    Returns
    -------
    tuple of tch.Tensor
        - geometry_values_0: inner radius of each cell
        - geometry_values_1: outer radius of each cell
    """
    geometry = mesh.geometry
    return (geometry.r_inner.contiguous().to(device), geometry.r_outer.contiguous().to(device))
