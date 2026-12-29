import torch as tch
from .Fields import FieldSpec

# This file is the catalog of the field definitions that two or more modules
# use.  A module that is the only user of a field defines that field in its
# own file

_CELLS = ("cells",)
_CELLS_BINS = ("cells", "spectrum_bins")

# Gas
DENSITY = FieldSpec("gas", "density", _CELLS, units="g cm^-3", per_volume=True,
                    description="mass density")
MASS_FRACTION = FieldSpec("gas", "mass_fraction", ("cells", "isotopes"),
                          description="mass fraction of each isotope")
T_GAS = FieldSpec("gas", "T_gas", _CELLS, units="K", description="gas temperature")
NUMBER_DENSITY = FieldSpec("gas", "number_density", _CELLS, units="cm^-3",
                           per_volume=True,
                           description="number density of atoms and ions")
N_E = FieldSpec("gas", "n_e", _CELLS, units="cm^-3", per_volume=True,
                description="number density of free electrons")
ION_FRACTION = FieldSpec("gas", "ion_fraction", ("cells", "elements", "ion_stages"),
                         description="fraction of each element in each ion stage")
LEVEL_POPULATION = FieldSpec("gas", "level_population", ("cells", "levels"),
                             description="fraction of each ion in each level")
FLECK_FACTOR = FieldSpec("gas", "fleck_factor", _CELLS,
                         description="fraction of an absorption that heats the gas")
E_OWED = FieldSpec("gas", "E_owed", _CELLS, units="erg",
                   description="energy that the gas released and that no packet "
                               "carries at this time")
E_EMITTED = FieldSpec("gas", "E_emitted", _CELLS, units="erg",
                      description="energy of the thermal emission packets since "
                                  "the last temperature solve")
EMISSION_COEFFICIENT = FieldSpec(
    "gas", "emission_coefficient", _CELLS, units="cm^3 s sr",
    description="fleck_factor * 4 pi * volume * dt of the thermal emission since "
                "the last temperature solve")

# Radiation (the estimators of a transport operator)
J_NU = FieldSpec("radiation", "J_nu", _CELLS_BINS, units="erg s^-1 cm^-2 Hz^-1 sr^-1",
                 description="mean intensity in the comoving frame")
E_ABSORBED = FieldSpec("radiation", "E_absorbed", _CELLS, units="erg",
                       description="energy that the gas absorbed in the last "
                                   "transport step")
E_GAMMA_DEPOSITED = FieldSpec("radiation", "E_gamma_deposited", _CELLS, units="erg",
                              description="energy that gamma-ray packets deposited "
                                          "in the last transport step")
T_RAD = FieldSpec("radiation", "T_rad", _CELLS, units="K",
                  description="radiation temperature from the frequency integral "
                              "of J_nu")
# The bound-bound opacity defines the axis "lines"
J_BLUE = FieldSpec("radiation", "J_blue", ("cells", "lines"),
                   units="erg s^-1 cm^-2 Hz^-1 sr^-1",
                   description="mean intensity in the comoving frame at the blue "
                               "edge of each line")

# Energy that fast particles deposit in the gas.  The gas takes this energy as
# fast electrons, which ionize and excite the atoms before they become
# thermal (the process NonthermalRates of the NLTE operator)
GAMMA_DEPOSITION_RATE = FieldSpec(
    "radiation", "gamma_deposition_rate", _CELLS, units="erg s^-1 cm^-3", per_volume=True,
    description="energy that gamma-ray packets deposited in the last transport "
                "step, for each second and each cm^3")
LEPTON_DEPOSITION_RATE = FieldSpec(
    "gas", "lepton_deposition_rate", _CELLS, units="erg s^-1 cm^-3", per_volume=True,
    description="kinetic energy of the leptons of the radioactive decay that the "
                "gas of the cell absorbs, for each second and each cm^3")

# Opacity
ALPHA_ABS = FieldSpec("opacity", "alpha_abs", _CELLS_BINS, units="cm^-1",
                      description="absorption coefficient")
ALPHA_SCAT = FieldSpec("opacity", "alpha_scat", _CELLS_BINS, units="cm^-1",
                       description="scattering coefficient")
EMISSIVITY = FieldSpec("opacity", "emissivity", _CELLS_BINS,
                       units="erg s^-1 cm^-3 Hz^-1 sr^-1",
                       description="thermal emissivity")
GAMMA_COMPTON_COEFFICIENT = FieldSpec(
    "opacity", "gamma_compton_coefficient", _CELLS, units="cm^-1",
    description="Compton coefficient of gamma rays in the Thomson limit")
GAMMA_PHOTOELECTRIC_COEFFICIENT = FieldSpec(
    "opacity", "gamma_photoelectric_coefficient", _CELLS, units="cm^-1",
    description="photoelectric coefficient of gamma rays at 1 MeV")

# Lines.  The bound-bound opacity writes these fields, and a transport
# operator that moves radiation through each line reads them
ALPHA_ABS_LINE = FieldSpec("opacity", "alpha_abs_line", _CELLS_BINS, units="cm^-1",
                           description="part of alpha_abs that comes from the lines")
ALPHA_SCAT_LINE = FieldSpec("opacity", "alpha_scat_line", _CELLS_BINS, units="cm^-1",
                            description="part of alpha_scat that comes from the lines")
LEVEL_NUMBER_DENSITY = FieldSpec("opacity", "level_number_density", ("cells", "levels"),
                                 dtype=tch.float32, units="cm^-3",
                                 description="number density of the atoms in each level")
LINE_EPSILON = FieldSpec("opacity", "line_epsilon", ("cells", "line_upper_levels"),
                         description="fraction of the interactions with the lines of "
                                     "each upper level that is absorption")

# Transport (the state that the transport operators share)
DIFFUSION_REGION = FieldSpec("transport", "diffusion_region", _CELLS_BINS, dtype=tch.bool,
                             description="True for a (cell, comoving bin) pair that a "
                                         "diffusion method moved in the last transport step")

def SourceEnergy(source_name):
    """Definition of the energy field of the source `source_name`."""
    return FieldSpec("source", f"{source_name}_energy", _CELLS, units="erg",
                     description=f"energy that the source {source_name} emits in "
                                 "the next transport step")

def SourceSpectrum(source_name):
    """Definition of the spectrum field of the source `source_name`."""
    return FieldSpec("source", f"{source_name}_spectrum",
                     ("cells", SourceBinsAxis(source_name)),
                     description=f"relative energy of the source {source_name} in "
                                 "each bin of its frequency grid")

def SourceBinsAxis(source_name):
    """Name of the axis of the frequency bins of the source `source_name`."""
    return f"{source_name}_bins"
