from dataclasses import dataclass
import contextlib
import time
import torch as tch

@dataclass(frozen=True)
class StoreSpec:
    """
    Definition of a store of the Sim container.

    Attributes
    ----------
    name : str
        Attribute name of the store, for example "packets".
    factory : callable
        factory(sim) makes the store.
    """
    name: str
    factory: callable

def SyncDevices():
    """Wait for all CUDA devices, so a timer measures the complete work."""
    if not tch.cuda.is_available():
        return
    for index in range(tch.cuda.device_count()):
        tch.cuda.synchronize(index)

class Sim:
    """
    Container for the data of a run that has no cell index.

    Operators make stores with Require, with the same rule as the field
    maker of the mesh.  For example, the IMC operator makes sim.packets and
    sim.observer.  The time of a run is mesh.t: Sim has no clock.

    Attributes
    ----------
    mesh : Mesh
    stores : dict
        The stores that operators or the user made, by name.
    stats : dict
        Counters and timers.
    """

    def __init__(self, mesh):
        self.mesh = mesh
        self.stores = {}
        self.stats = {}

    def Require(self, store_spec):
        """Make the store if it does not exist, and return the store."""
        if store_spec.name not in self.stores:
            self.Attach(store_spec.name, store_spec.factory(self))
        return self.stores[store_spec.name]

    def Attach(self, name, store):
        """Set or replace the store `name`."""
        self.stores[name] = store
        return store

    def Has(self, name):
        return name in self.stores

    def __getattr__(self, name):
        stores = self.__dict__.get("stores")
        if stores is not None and name in stores:
            return stores[name]
        raise AttributeError(
            f"The Sim container has no store '{name}'.  An operator makes its "
            f"stores on its first call, or you can attach a store with sim.Attach.")

    def __setattr__(self, name, value):
        if name in ("mesh", "stores", "stats"):
            object.__setattr__(self, name, value)
        else:
            self.Attach(name, value)

    @contextlib.contextmanager
    def Timer(self, name):
        """Add the wall time of the block to stats["t_" + name]."""
        SyncDevices()
        t_start = time.perf_counter()
        try:
            yield
        finally:
            SyncDevices()
            self.Count("t_" + name, time.perf_counter() - t_start)

    def Count(self, key, value):
        self.stats[key] = self.stats.get(key, 0) + value
