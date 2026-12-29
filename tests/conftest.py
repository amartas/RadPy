import os
import pytest
import torch as tch

SEED = 242
REFERENCE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")

def pytest_addoption(parser):
    parser.addoption(
        "--reference", action="store_true", default=False,
        help="also run the SN Ia examples in tests/reference and compare them "
             "with the reference spectra (they take minutes)")
    parser.addoption(
        "--skip-run", action="store_true", default=False,
        help="use the results of the long runs that are on disk")

# The default test run does not include the long runs of the SN Ia examples
def pytest_ignore_collect(collection_path, config):
    if config.getoption("--reference"):
        return None
    path = os.path.abspath(str(collection_path))
    return True if path.startswith(REFERENCE_DIR) else None

@pytest.fixture(autouse=True)
def seed_rng():
    tch.manual_seed(SEED)
