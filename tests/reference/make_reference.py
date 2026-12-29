"""
Write the reference files of the tests in this directory.

A reference of the Type Ia supernova tests is a run of the example with more
packets than a test run.  The reference of the ten-group outflow test is a run
with the IMC operator.  Write a reference again only after a change that is
intended to change its results.
"""
import argparse
import datetime
import json
import os
import time
import h5py
import numpy as np
import torch as tch
from radpy import settings
from tests.support import AtomicDataPath
from tests.reference import support

# The seeds of the test runs start at 2
SEED = 242
# Name of the reference of the ten-group outflow test
TEN_GROUP = "ten_group"

def WriteReference(spectrum_path, reference_path, attributes):
    with h5py.File(spectrum_path, "r") as source, h5py.File(reference_path, "w") as target:
        def Copy(name, item):
            if isinstance(item, h5py.Dataset):
                values = item[()]
                if name == "spectrum/Lnu":
                    values = values.astype(np.float32)
                target.create_dataset(name, data=values, compression="gzip",
                                      compression_opts=9, shuffle=True)
        source.visititems(Copy)
        target.attrs.update(source.attrs)
        target.attrs.update(attributes)

def MakeReference(name, packet_factor):
    options = support.REFERENCE_OPTIONS[name]
    packets = dict(packets_per_day=packet_factor * support.PACKETS_PER_DAY,
                   thermal_packets_per_step=int(packet_factor
                                                * support.THERMAL_PACKETS_PER_STEP))
    start = time.time()
    run = support.RunExample(f"reference_{name}", seed=SEED, **options, **packets)
    path = support.ReferencePath(name)
    WriteReference(run["spectrum_path"], path, dict(
        packets, seed=SEED, options=json.dumps(options),
        atomic_data=os.path.basename(AtomicDataPath()),
        date=datetime.date.today().isoformat()))
    print(f"{path}: {time.time() - start:.0f} s, {os.path.getsize(path) / 1e6:.2f} MB, "
          f"largest device memory {tch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB",
          flush=True)
    tch.cuda.reset_peak_memory_stats()

def MakeTenGroupReference():
    # The import is here, because the test file is not necessary for the
    # other references
    from tests.reference import test_ten_group_outflow as ten_group
    run = ten_group.Run("imc", seed=SEED, verbose=True)
    path = ten_group.REFERENCE_PATH
    ten_group.WriteRun(run, path, dict(
        method="imc", seed=SEED, n_source_packets=ten_group.N_SOURCE_PACKETS,
        wall_time=run["wall_time"], date=datetime.date.today().isoformat()))
    print(f"{path}: {run['wall_time']:.0f} s, {os.path.getsize(path) / 1e6:.2f} MB",
          flush=True)

def Main():
    names = list(support.REFERENCE_OPTIONS) + [TEN_GROUP]
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("names", nargs="*", metavar="name",
                        help=f"references to write, from {names} (default: all)")
    parser.add_argument("--packet-factor", type=float, default=20.0,
                        help="number of packets of a supernova reference as a multiple of "
                             "the default number of the example (default: %(default)s)")
    arguments = parser.parse_args()
    unknown_names = set(arguments.names) - set(names)
    if unknown_names:
        parser.error(f"unknown references: {sorted(unknown_names)}")
    selected_names = arguments.names or names
    if AtomicDataPath() is None and set(selected_names) - {TEN_GROUP}:
        parser.error(f"the atomic database {settings.ATOMIC_DATA_PATH} does not exist")
    for name in selected_names:
        if name == TEN_GROUP:
            MakeTenGroupReference()
        else:
            MakeReference(name, arguments.packet_factor)

if __name__ == "__main__":
    Main()
