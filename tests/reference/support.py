import importlib.util
import os
import numpy as np
import radpy as rp
from tests.support import AtomicDataPath

# The runs of the SN Ia examples for the tests in this directory, and the
# reference spectra.  make_reference.py writes the reference spectra

HERE = os.path.dirname(os.path.abspath(__file__))
REPOSITORY = os.path.dirname(os.path.dirname(HERE))
DATA_DIR = os.path.join(HERE, "data")
OUTPUT_DIR = os.path.join(HERE, "output")
MODEL_PATH = os.path.join(DATA_DIR, "snia_toy01_model.h5")
DAY = 86400.0
# Packets of the examples/SN_Ia run with its default options
PACKETS_PER_DAY = 1.0e5
THERMAL_PACKETS_PER_STEP = 20000

# The physics options of each reference, as arguments of the function Run of
# examples/SN_Ia
REFERENCE_OPTIONS = {
    # Radiative equilibrium, with all lines in the opacity of the bins
    "radeq": dict(),
    # The gas has a heat capacity (IdealGas and ThermalEmission)
    "ideal_gas": dict(ideal_gas=True),
    # Radiative equilibrium with line resonances and downbranching.  The
    # collision rates give the absorption fraction of the lines
    "lines": dict(line_epsilon="collisional", line_resonance=True, line_downbranching=True),
}

def OutputPath(name):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return os.path.join(OUTPUT_DIR, name)

def ReferencePath(name):
    return os.path.join(DATA_DIR, f"snia_{name}_spectrum.h5")

def LoadExample(example="SN_Ia"):
    path = os.path.join(REPOSITORY, "examples", example, "run.py")
    spec = importlib.util.spec_from_file_location(f"radpy_example_{example.lower()}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def ReadRun(spectrum_path):
    """The data of rp.output.ReadSpectrum and the bolometric light curve `L_bol`."""
    run = rp.output.ReadSpectrum(spectrum_path)
    run["L_bol"] = (run["Lnu"] * np.diff(run["nu_edges"])).sum(axis=1)
    return run

def RunExample(name, use_existing=False, example="SN_Ia", **keywords):
    """
    Run an SN Ia example on the toy01 model and return its results.

    Parameters
    ----------
    name : str
        Directory of the output files in tests/reference/output.
    use_existing : bool
        Read the output files and do not run the example, if the files exist.
    example : str
        Directory of the example script in examples.
    keywords
        Arguments of the function Run of the example.

    Returns
    -------
    dict
        The data of ReadRun, and the paths `spectrum_path` and
        `snapshot_path`.
    """
    output_dir = OutputPath(name)
    paths = dict(spectrum_path=os.path.join(output_dir, "spectrum.h5"),
                 snapshot_path=os.path.join(output_dir, "snapshot.h5"))
    if not (use_existing and all(os.path.exists(path) for path in paths.values())):
        LoadExample(example).Run(MODEL_PATH, AtomicDataPath(), output_dir, verbose=False,
                                 **keywords)
    return ReadRun(paths["spectrum_path"]) | paths
