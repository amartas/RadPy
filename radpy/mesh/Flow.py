import torch as tch

# The velocity field is a separate object because its physics does not depend
# on the shape of the mesh

class Flow:
    """Base class of the velocity fields of a mesh."""
    kind = None
    # True when the nodes of the mesh move
    moves = False
    # Radius about which the flow expands [cm]
    r_0 = 0.0

    def VelocityAt(self, X, t):
        """(N, 3) velocity [cm/s] at each position `X` at the time `t`."""
        raise NotImplementedError

    def NodeMap(self, nodes, t_old, t_new):
        """
        Move the radial node coordinates of the mesh from `t_old` to `t_new`.

        Parameters
        ----------
        nodes : tch.Tensor
            Node radii [cm].
        t_old, t_new : float
            Times before and after the move [s].
        """
        raise NotImplementedError

    def NodeVelocity(self, nodes, t):
        """Radial velocity [cm/s] of the node radii at the time `t`."""
        raise NotImplementedError

class Static(Flow):
    """A mesh with no motion."""
    kind = "static"
    moves = False

    def VelocityAt(self, X, t):
        return tch.zeros_like(X)

    def NodeMap(self, nodes, t_old, t_new):
        return nodes

    def NodeVelocity(self, nodes, t):
        return tch.zeros_like(nodes)

class Homologous(Flow):
    """
    Homologous expansion about the radius r_0: the radial velocity of a
    point at the radius r is (r - r_0) / t.
    """
    kind = "homologous"
    moves = True

    def __init__(self, r_0=0.0):
        self.r_0 = float(r_0)

    def VelocityAt(self, X, t):
        if self.r_0 == 0.0:
            return X / t
        radius = tch.linalg.vector_norm(X, dim=1, keepdim=True).clamp_min(1e-30)
        return X * ((radius - self.r_0) / (radius * t))

    def NodeMap(self, nodes, t_old, t_new):
        ratio = t_new / t_old
        if self.r_0 == 0.0:
            return nodes * ratio
        return (nodes - self.r_0) * ratio + self.r_0

    def NodeVelocity(self, nodes, t):
        return (nodes - self.r_0) / t

def MakeFlow(flow, r_0=0.0):
    """
    Return a Flow object from a Flow object or from the name "static" or
    "homologous".
    """
    if isinstance(flow, Flow):
        return flow
    if flow == "static":
        return Static()
    if flow == "homologous":
        return Homologous(r_0)
    raise ValueError(f"The flow must be 'static', 'homologous', or a Flow object, "
                     f"but it is {flow!r}.")
