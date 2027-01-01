---
layout: page
title: Installation
nav_order: 2
---

# Installation

## Requirements
- Linux
- An NVIDIA GPU and the CUDA toolkit
- `g++` with C++20, CMake 3.22 or later, and `git`
- Python 3.14 or later with `torch` (a CUDA build), `numpy`, `scipy`, `h5py`, `pytest`, and `matplotlib`

## 1. Install the Python package

Run this command in the repository's directory:

```
pip install -e ".[test]"
```

This command installs RadPy in editable mode.

## 2. Build the Kokkos library

```bash
radpy-build
```

The script reads the compute capability of the first GPU from `nvidia-smi` and builds `radpy/kokkos/lib/libradpy.so`.  On the first run, it downloads and builds Kokkos 5.2.2, which can take a few minutes.  The script keeps the Kokkos source and build in `~/.cache/radpy/kokkos` so that subsequent builds are faster.  You can give the architecture:

```
radpy-build sm120
```

The architecture is one of `sm80`, `sm86`, `sm87`, `sm89`, `sm90`, `sm100`, `sm103`, `sm120`, or `sm121`.  These environment variables can change the build:

| Variable | Function | Default |
| --- | --- | --- |
| `CUDA_HOME` | Directory of the CUDA toolkit | `/usr/local/cuda` |
| `NJ` | Number of build jobs | All cores |
| `RADPY_KOKKOS_ROOT` | An installed Kokkos.  The script then does not download or build Kokkos | Not set |
| `RADPY_KOKKOS_CACHE` | Directory for the Kokkos source and the build trees | `~/.cache/radpy/kokkos` |
| `BUILD_DIR` | Build tree of the library | In the cache directory |
| `LIB_DIR` | Output directory of the library | `radpy/kokkos/lib` |

Build the library again after each change to a file in `radpy/kokkos/`.

## 3. Check the installation

Run the following.  The first command prints `True` when the library is in the package, while the second runs the unit tests.  A test that needs the library, a CUDA device, or the atomic database skips itself when that item isn't available.

```
python -c "import radpy as rp; print(rp.kokkos.IsAvailable())"
python -m pytest -q
```

## 4. Runtime settings

| Variable | Function |
| --- | --- |
| `RADPY_DEVICE` | Default device of a new mesh, for example `cuda:1`.  Without the variable, the default is `cuda:0`, or the host when CUDA is not available |
| `RADPY_LIBRARY` | Path of a library to use instead of `radpy/kokkos/lib/libradpy.so` |
| `RADPY_ATOMIC_DATA` | Path of the atomic database for the tests (`rp.settings.ATOMIC_DATA_PATH`).  Without the variable, the default is `examples/atomic_data/atomic_cmfgen.h5` in the repository |

`rp.settings.SetDevice(device)` sets the default device in a script.  Each mesh class also accepts a `device` argument.

## 5. Atomic data

The atomic operators `rp.atomic.LTE`, `rp.opacity.BoundFree`, and `rp.opacity.BoundBound_Sobolev` need an atomic database.  The database is an HDF5 file with one group `Z/stage` for each ion.  RadPy includes the database `examples/atomic_data/atomic_cmfgen.h5`, which is synthesized from the CMFGEN atomic data.  The tests and reference spectra use this data.  You can give the path of a database to `rp.atomic.LoadAtomicData` if you have your own data that you'd like to use.

## 6. Tests

| Command | What it runs |
| --- | --- |
| `python -m pytest` | The unit tests and the static analytic tests |
| `python -m pytest --reference` | Also the long runs of the Type Ia supernova examples in `tests/reference/` |
| `python -m pytest --reference --skip-run` | The same tests, with the results of the long runs that are on disk |

The setting `rp.settings.ATOMIC_DATA_PATH` is the path of the atomic database for these tests.  The default is the database in RadPy, but the environment variable `RADPY_ATOMIC_DATA` can replace it.  If the file doesn't exist, the tests that need the database skip themselves.  Long runs write their results + plots to `tests/reference/output/`.
