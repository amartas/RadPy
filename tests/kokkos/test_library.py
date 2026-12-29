import os
import torch as tch
from radpy import kokkos
from radpy.kokkos import Library
from tests.support import needs_library

@needs_library
def test_library_loads_and_initializes():
    library = kokkos.Lib()
    assert os.path.isfile(kokkos.LibraryPath())
    assert library.radpy_work_float_is_f64() in (0, 1)
    assert kokkos.Lib() is library

@needs_library
def test_kernel_stream_gives_the_current_stream():
    device = tch.device("cuda", tch.cuda.current_device())
    with Library.KernelStream(device) as handle:
        assert (handle.value or 0) == tch.cuda.current_stream(device).cuda_stream
    keep = Library.PointerKeeper()
    tensor = tch.arange(6, device=device, dtype=tch.float32).reshape(2, 3)
    assert keep(tensor, tch.float32) == tensor.data_ptr()
    assert keep(tensor, tch.float64) != tensor.data_ptr()
    assert keep(None, tch.float64) is None
    assert len(keep.tensors) == 2
