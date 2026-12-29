import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import fields
from radpy.mesh import CellsPerBlock

DEVICE = "cpu"
N_CELLS = 10

def _Mesh():
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 10.0, N_CELLS + 1), device=DEVICE)
    mesh.AttachSpectrum(rp.SpectrumGrid(1e14, 1e16, 5, device=DEVICE))
    mesh.Require([fields.T_GAS, fields.J_NU])
    mesh.gas.T_gas = np.arange(N_CELLS, dtype=float)
    return mesh

def test_blocks_cover_the_mesh_in_sequence():
    mesh = _Mesh()
    blocks = list(mesh.Blocks(4))
    assert [(block.cell_start, block.cell_stop) for block in blocks] == [(0, 4), (4, 8), (8, 10)]
    assert [block.n_cells for block in blocks] == [4, 4, 2]
    assert len(list(mesh.Blocks())) == 1

def test_block_reads_the_rows_of_its_cells():
    mesh = _Mesh()
    block = list(mesh.Blocks(4))[1]
    assert block.gas.T_gas.tolist() == [4.0, 5.0, 6.0, 7.0]
    assert block.radiation.J_nu.shape == (4, 5)
    assert tch.equal(block.geometry.volume, mesh.geometry.volume[4:8])
    assert block.spectrum is mesh.spectrum and block.t == mesh.t
    assert block.AxisSize("cells") == 4 and block.AxisSize("spectrum_bins") == 5

def test_block_write_changes_only_its_rows():
    mesh = _Mesh()
    block = list(mesh.Blocks(4))[1]
    block.gas.T_gas = tch.full((4,), -1.0, dtype=tch.float64)
    assert mesh.gas.T_gas.tolist() == [0.0, 1.0, 2.0, 3.0, -1.0, -1.0, -1.0, -1.0, 8.0, 9.0]
    block.gas.T_gas = 3.0
    assert mesh.gas.T_gas[4:8].tolist() == [3.0] * 4
    with pytest.raises(ValueError, match="shape"):
        block.gas.T_gas = np.zeros(N_CELLS)

def test_block_require_makes_a_field_for_all_cells():
    mesh = _Mesh()
    block = list(mesh.Blocks(4))[1]
    block.Require(fields.DENSITY)
    assert mesh.gas.density.shape == (N_CELLS,)
    assert block.gas.density.shape == (4,)

def test_blocks_of_a_block():
    mesh = _Mesh()
    block = list(mesh.Blocks(8))[0]
    parts = list(block.Blocks(3))
    assert [(block.cell_start, block.cell_stop) for block in parts] == [(0, 3), (3, 6), (6, 8)]
    assert parts[1].root_mesh is mesh

def test_cells_per_block_on_the_host_is_the_full_mesh():
    mesh = _Mesh()
    assert CellsPerBlock(mesh, 1 << 30) == N_CELLS

@pytest.mark.skipif(not tch.cuda.is_available(), reason="This test needs a CUDA device.")
def test_cells_per_block_uses_the_free_memory():
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 1.0, 100001), device="cuda")
    free, _ = tch.cuda.mem_get_info(mesh.device)
    n_cells = CellsPerBlock(mesh, free // 1000)
    assert 300 < n_cells < 600
    assert CellsPerBlock(mesh, 1) == mesh.n_cells
    assert CellsPerBlock(mesh, free * 10) == 1
