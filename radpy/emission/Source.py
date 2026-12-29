from dataclasses import dataclass
from ..Spectrum import SpectrumGrid

PARTICLES = ("photon", "gamma")
EMISSION_TIMES = ("uniform", "start")

@dataclass(frozen=True)
class SourceSpec:
    """
    Definition of a source of radiation on the mesh.

    An emission operator defines its sources with mesh.DefineSource and
    writes the energy of each source for the next transport step.  I note that
    emission sources aren't meant to make packets since this is meant to be
    agnostic to the transport method used.

    A transport operator then does these steps:

    1. It reads mesh.sources.
    2. It emits the energy.
    3. It sets the energy field to zero.

    Attributes
    ----------
    name : str
        Name of the source.  The fields are source.<name>_energy and, with a
        frequency grid, source.<name>_spectrum.
    spectrum : SpectrumGrid, optional
        The frequency grid of the source.  A source without a grid is a
        thermal source: the transport gives its radiation the spectrum of
        opacity.emissivity of the cell.
    particle : str
        "photon" for radiation that uses the opacity of the mesh, or "gamma"
        for gamma rays.
    emission_time : str
        "uniform": the source emits at a constant rate in the time step.
        "start": the source emits all of its energy at the start of the step.
    """
    name: str
    spectrum: SpectrumGrid = None
    particle: str = "photon"
    emission_time: str = "uniform"

    def __post_init__(self):
        if self.particle not in PARTICLES:
            raise ValueError(f"The particle of a source must be one of {PARTICLES}, but "
                             f"it is {self.particle!r}.")
        if self.emission_time not in EMISSION_TIMES:
            raise ValueError(f"The emission time of a source must be one of "
                             f"{EMISSION_TIMES}, but it is {self.emission_time!r}.")
