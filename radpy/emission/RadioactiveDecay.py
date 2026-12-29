import math
import os
import numpy as np
import torch as tch
from .. import constants as cst
from ..Operator import Operator
from ..Spectrum import SpectrumGrid
from ..mesh import StandardFields as fld
from .Source import SourceSpec

# Decay radiation tables from NuDat 3 (https://www.nndc.bnl.gov/nudat3/mird/).
# Each row is one radiation of the decay, with these columns:
# 1. its name
# 2. its number for each decay
# 3. its energy
# 4. the product of the number and the energy
_DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# Half-lives [s] and atomic masses [g] of the chain 56Ni -> 56Co -> 56Fe
NI56_HALF_LIFE = 6.075 * cst.day2s
CO56_HALF_LIFE = 77.23 * cst.day2s
NI56_MASS = 55.94212776 * cst.amu2g
CO56_MASS = 55.93983803 * cst.amu2g
NI56_MEAN_LIFE = NI56_HALF_LIFE / math.log(2.0)
CO56_MEAN_LIFE = CO56_HALF_LIFE / math.log(2.0)
# (Z, A) of the isotope columns of the chain
NI56, CO56, FE56 = (28, 56), (27, 56), (26, 56)

class DecayRadiation:
    """
    The radiation of one decay from a table file.

    Attributes
    ----------
    line_energy_MeV : np.ndarray
        Energies of the photon lines (gamma rays and X-rays) [MeV].
    line_weight : np.ndarray
        Fraction of the photon energy in each line.
    E_decay : float
        Energy of all radiation of one decay [erg].
    lepton_fraction : float
        Fraction of that energy in positrons and Auger electrons.  The gas
        absorbs this energy in the cell of the decay.
    """

    def __init__(self, file_name):
        path = os.path.join(_DATA_DIR, file_name)
        product = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=0, dtype=str)
        energy_MeV, rate_energy_MeV = np.genfromtxt(path, delimiter=",", skip_header=1,
                                                    usecols=(2, 3), unpack=True)
        is_photon = np.array([name.strip().lower().startswith("gamma")
                              or "xray" in name.strip().lower() for name in product])
        self.line_energy_MeV = energy_MeV[is_photon]
        self.line_weight = rate_energy_MeV[is_photon] / rate_energy_MeV[is_photon].sum()
        self.E_decay = float(rate_energy_MeV.sum()) * cst.MeV2erg
        self.lepton_fraction = float(rate_energy_MeV[~is_photon].sum()
                                     / rate_energy_MeV.sum())

    def BinWeights(self, spectrum):
        """
        (n_bins,) fraction of the photon energy in each bin of a frequency
        grid, as a tensor on the device of the grid.
        """
        line_nu = tch.as_tensor(self.line_energy_MeV * cst.MeV2erg / cst.h_planck,
                                device=spectrum.device, dtype=spectrum.dtype)
        bin_index = spectrum.FindBin(line_nu)
        if bool(((bin_index < 0) | (bin_index >= spectrum.n_bins)).any()):
            raise ValueError(
                f"A decay line is outside of the frequency grid of the decay source "
                f"({spectrum.nu_min:.3e} Hz to {spectrum.nu_max:.3e} Hz).  The lines are "
                f"from {float(line_nu.min()):.3e} Hz to {float(line_nu.max()):.3e} Hz.")
        weights = tch.zeros(spectrum.n_bins, device=spectrum.device, dtype=spectrum.dtype)
        weights.index_add_(0, bin_index, tch.as_tensor(self.line_weight,
                                                       device=spectrum.device,
                                                       dtype=spectrum.dtype))
        return weights

NI56_RADIATION = DecayRadiation("ni56_decay_spectrum.csv")
CO56_RADIATION = DecayRadiation("co56_decay_spectrum.csv")

def ChainAfter(X_Ni56, X_Co56, dt):
    """
    Mass fractions of 56Ni and 56Co after the time dt, from the Bateman
    solution of the chain 56Ni -> 56Co -> 56Fe.
    """
    rate_Ni = 1.0 / NI56_MEAN_LIFE
    rate_Co = 1.0 / CO56_MEAN_LIFE
    exp_Ni = math.exp(-rate_Ni * dt)
    exp_Co = math.exp(-rate_Co * dt)
    X_Ni56_new = X_Ni56 * exp_Ni
    X_Co56_new = X_Co56 * exp_Co + X_Ni56 * (rate_Ni / (rate_Co - rate_Ni)) * (exp_Ni - exp_Co)
    return X_Ni56_new, X_Co56_new

def _ChainColumns(mesh, needs_daughters):
    """Isotope columns of the chain 56Ni -> 56Co -> 56Fe in gas.mass_fraction, or None."""
    composition = mesh.composition
    if composition is None:
        raise ValueError("The decay operators need a composition "
                         "(mesh.AttachComposition).")
    columns = [composition.IsotopeIndex(*isotope) if composition.HasIsotope(*isotope) else None
               for isotope in (NI56, CO56, FE56)]
    if needs_daughters and (columns[0] is not None or columns[1] is not None) \
            and (columns[1] is None or columns[2] is None):
        raise ValueError("A composition with 56Ni or 56Co needs columns for the decay "
                         "products 56Co and 56Fe.")
    return columns

class DecayEnergy(Operator):
    """
    Energy of the decay chain 56Ni -> 56Co -> 56Fe for a time step.

    The operator reads the 56Ni and 56Co columns of gas.mass_fraction, which
    hold the abundances at mesh.t, and integrates the decays in the time
    step.  It defines two sources:

    - decay_gamma: the gamma rays and X-rays, as gamma-ray packets with the
      frequency grid of this operator.  The operator puts the energy of each
      line into the bin of the line.
    - decay_lepton: the kinetic energy of the positrons and the Auger
      electrons.  The gas absorbs it in the cell of the decay, so this is a
      thermal source.

    The operator also writes gas.lepton_deposition_rate, the energy of the
    source decay_lepton for each second and each unit of volume.  The
    transport sets the energy of a source to zero, and this field keeps its
    value for the operators that follow the transport.

    Parameters
    ----------
    n_bins : int
        Number of bins of the frequency grid of the gamma-ray source.  A
        packet gets a frequency in the bin of its line, so the bin width is
        the accuracy of the line energy.
    nu_min, nu_max : float
        Range of that grid [Hz].  It must hold all lines (0.8 keV to 3.6 MeV).

    Notes
    -----
    Call form: decay(mesh, dt).
    Reads: gas.density and gas.mass_fraction.

    Writes:

    - source.decay_gamma_energy
    - source.decay_gamma_spectrum
    - source.decay_lepton_energy
    - gas.lepton_deposition_rate
    """
    reads = (fld.DENSITY, fld.MASS_FRACTION)
    writes = (fld.LEPTON_DEPOSITION_RATE,)

    def __init__(self, n_bins=2000, nu_min=1.0e17, nu_max=1.0e21):
        self.spectrum = SpectrumGrid(nu_min, nu_max, n_bins, spacing="log", device="cpu")
        self.gamma_source = SourceSpec("decay_gamma", spectrum=self.spectrum, particle="gamma",
                                       emission_time="uniform")
        self.lepton_source = SourceSpec("decay_lepton", emission_time="uniform")
        self._bin_weights = {}

    def Prepare(self, mesh):
        mesh.DefineSource(self.gamma_source)
        mesh.DefineSource(self.lepton_source)
        super().Prepare(mesh)

    def DecayCounts(self, mesh, dt):
        """
        (n_cells,) number of 56Ni decays and of 56Co decays in each cell in
        the time dt from mesh.t.
        """
        column_Ni, column_Co, _ = _ChainColumns(mesh, needs_daughters=False)
        mass = mesh.gas.density * mesh.geometry.volume
        zeros = tch.zeros_like(mass)
        mass_fraction = mesh.gas.mass_fraction
        N_Ni = mass_fraction[:, column_Ni] * mass / NI56_MASS if column_Ni is not None else zeros
        N_Co = mass_fraction[:, column_Co] * mass / CO56_MASS if column_Co is not None else zeros
        # 1 - exp(-dt / mean life), without the cancellation for a small dt
        decayed_Ni = -math.expm1(-dt / NI56_MEAN_LIFE)
        decayed_Co = -math.expm1(-dt / CO56_MEAN_LIFE)
        decays_Ni = N_Ni * decayed_Ni
        # 56Co decays in dt: the decays of the 56Co at the start, and the
        # decays of the 56Co that the 56Ni makes in the step (the time
        # integral of the Bateman solution)
        from_Ni = (CO56_MEAN_LIFE * decayed_Co - NI56_MEAN_LIFE * decayed_Ni) \
            / (CO56_MEAN_LIFE - NI56_MEAN_LIFE)
        decays_Co = N_Ni * from_Ni + N_Co * decayed_Co
        return decays_Ni, decays_Co

    def __call__(self, mesh, dt):
        """
        Write the decay energy of the time step dt to the two sources.

        Parameters
        ----------
        mesh : Mesh
        dt : float
            Length of the time step [s].
        """
        self.Prepare(mesh)
        decays_Ni, decays_Co = self.DecayCounts(mesh, float(dt))
        E_Ni = decays_Ni * NI56_RADIATION.E_decay
        E_Co = decays_Co * CO56_RADIATION.E_decay
        E_Ni_lepton = E_Ni * NI56_RADIATION.lepton_fraction
        E_Co_lepton = E_Co * CO56_RADIATION.lepton_fraction
        E_Ni_gamma = (E_Ni - E_Ni_lepton).clamp_min(0.0)
        E_Co_gamma = (E_Co - E_Co_lepton).clamp_min(0.0)
        grid = mesh.SourceSpectrumGrid("decay_gamma")
        if mesh.device not in self._bin_weights:
            self._bin_weights[mesh.device] = (NI56_RADIATION.BinWeights(grid),
                                              CO56_RADIATION.BinWeights(grid))
        weights_Ni, weights_Co = self._bin_weights[mesh.device]
        mesh.source.decay_gamma_energy = E_Ni_gamma + E_Co_gamma
        mesh.source.decay_gamma_spectrum = (E_Ni_gamma[:, None] * weights_Ni[None, :]
                                            + E_Co_gamma[:, None] * weights_Co[None, :])
        E_lepton = (E_Ni_lepton + E_Co_lepton).clamp_min(0.0)
        mesh.source.decay_lepton_energy = E_lepton
        mesh.gas.lepton_deposition_rate = E_lepton / (float(dt) * mesh.geometry.volume)

class DecayComposition(Operator):
    """
    Change of the composition by the decay chain 56Ni -> 56Co -> 56Fe.

    The operator moves mass between the isotope columns of gas.mass_fraction
    for the time dt.  A composition without 56Ni and 56Co does not change.

    Notes
    -----
    Call form: decay_composition(mesh, dt).
    Reads and writes: gas.mass_fraction.
    """
    reads = (fld.MASS_FRACTION,)
    writes = (fld.MASS_FRACTION,)

    def __call__(self, mesh, dt):
        self.Prepare(mesh)
        column_Ni, column_Co, column_Fe = _ChainColumns(mesh, needs_daughters=True)
        if column_Ni is None and column_Co is None:
            return
        mass_fraction = mesh.gas.mass_fraction
        X_Ni = mass_fraction[:, column_Ni] if column_Ni is not None \
            else tch.zeros_like(mass_fraction[:, 0])
        X_Co = mass_fraction[:, column_Co]
        X_Ni_new, X_Co_new = ChainAfter(X_Ni, X_Co, float(dt))
        # The mass that leaves 56Ni and 56Co goes to 56Fe
        mass_fraction[:, column_Fe] += (X_Ni - X_Ni_new) + (X_Co - X_Co_new)
        mass_fraction[:, column_Co] = X_Co_new
        if column_Ni is not None:
            mass_fraction[:, column_Ni] = X_Ni_new
