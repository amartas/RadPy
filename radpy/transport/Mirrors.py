import dataclasses
import weakref
import torch as tch

class MeshMirror:
    """
    The parts of a mesh that the tracking modules read, on one device.

    The tracking modules read these parts of a mesh:

    - the geometry
    - the borders
    - the flow
    - the time

    A mirror gives them a copy of the geometry on a transport device, so the
    packets of that device do not move to the home device of the mesh.
    """

    def __init__(self, mesh, device):
        self.device = tch.device(device)
        self.dtype = mesh.dtype
        self.n_cells = mesh.n_cells
        self.borders = mesh.borders
        self.flow = mesh.flow
        self.t = mesh.t
        self.geometry = dataclasses.replace(mesh.geometry, **{
            field.name: getattr(mesh.geometry, field.name).to(self.device)
            for field in dataclasses.fields(mesh.geometry)
            if isinstance(getattr(mesh.geometry, field.name), tch.Tensor)})

class DeviceMirrors:
    """
    Copies of mesh tensors on the transport devices.

    A copy stays valid while its source tensor does not change.  The mirror
    finds a change from the version counter that torch keeps for each
    tensor, so a field that an operator did not write since the last
    transport step is not copied again.

    The mirrors do not keep a source tensor alive.  The transport makes some
    tables again in each step, and the copies of the old tables are deleted.
    """

    def __init__(self):
        self._copies = {}

    def Tensor(self, tensor, device):
        """`tensor` on `device`.  The home device gives the tensor itself."""
        device = tch.device(device)
        if tensor.device == device:
            return tensor
        key = (id(tensor), device)
        entry = self._copies.get(key)
        if entry is not None and entry[0]() is tensor and entry[1] == tensor._version:
            return entry[2]
        # Delete the copies whose source tensor does not exist any more
        self._copies = {key_old: entry for key_old, entry in self._copies.items()
                        if entry[0]() is not None}
        copy = tensor.to(device)
        self._copies[key] = (weakref.ref(tensor), tensor._version, copy)
        return copy

    def Mesh(self, mesh, device):
        """`mesh` for a tracking module on `device`."""
        device = tch.device(device)
        return mesh if mesh.device == device else MeshMirror(mesh, device)
