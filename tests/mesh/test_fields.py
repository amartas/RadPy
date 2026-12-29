import numpy as np
import pytest
import torch as tch
import radpy as rp
from radpy import fields
from radpy.mesh import FieldSpec

DEVICE = "cpu"
N_CELLS = 6

def _Mesh():
    mesh = rp.mesh.Spherical1D(np.linspace(1.0, 7.0, N_CELLS + 1), device=DEVICE)
    mesh.AttachSpectrum(rp.SpectrumGrid(1e14, 1e16, 20, device=DEVICE))
    return mesh

def test_a_new_mesh_holds_only_the_geometry():
    mesh = rp.mesh.Spherical1D(np.linspace(1.0, 7.0, N_CELLS + 1), device=DEVICE)
    assert mesh.Fields() == []
    with pytest.raises(AttributeError, match="field group"):
        mesh.gas

def test_require_makes_a_zero_field_on_the_mesh_device():
    mesh = _Mesh()
    mesh.Require([fields.T_GAS, fields.J_NU], owner="module_A")
    assert mesh.gas.T_gas.shape == (N_CELLS,)
    assert mesh.radiation.J_nu.shape == (N_CELLS, 20)
    assert mesh.gas.T_gas.dtype == tch.float64
    assert mesh.gas.T_gas.device == mesh.device
    assert float(mesh.radiation.J_nu.abs().sum()) == 0.0
    assert mesh.Has(fields.T_GAS) and not mesh.Has(fields.DENSITY)

def test_require_does_nothing_for_a_field_that_exists():
    mesh = _Mesh()
    mesh.Require(fields.T_GAS, owner="module_A")
    mesh.gas.T_gas = 5000.0
    tensor = mesh.gas.T_gas
    mesh.Require(fields.T_GAS, owner="module_B", access="read")
    assert mesh.gas.T_gas is tensor
    assert float(mesh.gas.T_gas[0]) == 5000.0

def test_conflict_error_names_the_two_modules():
    mesh = _Mesh()
    mesh.Require(fields.T_GAS, owner="module_A")
    other_axes = FieldSpec("gas", "T_gas", ("cells", "spectrum_bins"))
    with pytest.raises(ValueError, match="module_A.*module_B"):
        mesh.Require(other_axes, owner="module_B")
    other_type = FieldSpec("gas", "T_gas", ("cells",), dtype=tch.float32)
    with pytest.raises(ValueError, match="module_A.*module_B"):
        mesh.Require(other_type, owner="module_B")

def test_field_of_a_new_module_with_a_new_axis():
    mesh = _Mesh()
    mesh.DefineAxis("shape_for_module_A", 7)
    spec = FieldSpec("radiation", "myfield",
                     ("cells", "spectrum_bins", "shape_for_module_A"))
    mesh.Require(spec, owner="module_A")
    assert mesh.radiation.myfield.shape == (N_CELLS, 20, 7)

def test_field_with_an_axis_that_has_no_definition():
    mesh = _Mesh()
    with pytest.raises(KeyError, match="levels"):
        mesh.Require(FieldSpec("gas", "level_population", ("cells", "levels")))

def test_first_axis_must_be_cells():
    with pytest.raises(ValueError, match="cells"):
        FieldSpec("gas", "wrong", ("spectrum_bins",))

def test_axis_size_change():
    mesh = _Mesh()
    mesh.DefineAxis("levels", 4)
    mesh.DefineAxis("levels", 5)
    mesh.Require(FieldSpec("gas", "level_population", ("cells", "levels")))
    mesh.DefineAxis("levels", 5)
    with pytest.raises(ValueError, match="gas.level_population"):
        mesh.DefineAxis("levels", 6)
    with pytest.raises(ValueError, match="cells"):
        mesh.DefineAxis("cells", 3)

def test_group_write_checks_shape_type_and_device():
    mesh = _Mesh()
    mesh.Require(fields.T_GAS)
    mesh.gas.T_gas = np.arange(N_CELLS)
    assert mesh.gas.T_gas.dtype == tch.float64
    assert float(mesh.gas.T_gas[3]) == 3.0
    mesh.gas.T_gas = tch.full((N_CELLS,), 2.0, dtype=tch.float64)
    with pytest.raises(ValueError, match="shape"):
        mesh.gas.T_gas = np.zeros(N_CELLS + 1)
    with pytest.raises(TypeError, match="data type"):
        mesh.gas.T_gas = tch.zeros(N_CELLS, dtype=tch.float32)
    with pytest.raises(AttributeError, match="does not exist"):
        mesh.gas.not_a_field = 1.0
    with pytest.raises(AttributeError, match="does not exist"):
        mesh.gas.not_a_field

@pytest.mark.skipif(not tch.cuda.is_available(), reason="This test needs a CUDA device.")
def test_group_write_rejects_a_tensor_on_a_different_device():
    mesh = _Mesh()
    mesh.Require(fields.T_GAS)
    with pytest.raises(ValueError, match="device"):
        mesh.gas.T_gas = tch.zeros(N_CELLS, dtype=tch.float64, device="cuda")

def test_group_lists_its_fields():
    mesh = _Mesh()
    mesh.Require([fields.T_GAS, fields.DENSITY, fields.J_NU])
    assert [spec.name for spec in mesh.gas.Fields()] == ["T_gas", "density"]
    assert "T_gas" in mesh.gas and "J_nu" not in mesh.gas

def test_describe_shows_readers_and_writers():
    mesh = _Mesh()
    mesh.Require(fields.T_GAS, owner="StateSolve")
    mesh.Require(fields.T_GAS, owner="Opacity", access="read")
    text = mesh.Describe(show=False)
    row = [line for line in text.splitlines() if line.startswith("gas.T_gas")][0]
    assert "(6,)" in row and "K" in row
    assert row.index("Opacity") < row.rindex("StateSolve")

def test_operator_prepare_makes_its_fields():
    class Demo(rp.Operator):
        reads = (fields.T_GAS,)
        writes = (fields.ALPHA_ABS,)

    mesh = _Mesh()
    Demo().Prepare(mesh)
    assert mesh.Has(fields.T_GAS) and mesh.Has(fields.ALPHA_ABS)
    text = mesh.Describe(show=False)
    assert "Demo" in text

def test_attach_spectrum_and_composition():
    mesh = _Mesh()
    composition = rp.Composition(Z=[1, 28, 28], A=[1, 56, 58])
    mesh.AttachComposition(composition)
    assert mesh.spectrum.n_bins == 20 and mesh.composition is composition
    assert mesh.AxisSize("spectrum_bins") == 20
    assert mesh.AxisSize("isotopes") == 3 and mesh.AxisSize("elements") == 2
    assert mesh.axes["spectrum_bins"].coordinate is mesh.spectrum
    assert mesh.gas.mass_fraction.shape == (N_CELLS, 3)

def test_sim_stores():
    mesh = _Mesh()
    sim = rp.Sim(mesh)
    made = []
    spec = rp.StoreSpec("packets", lambda sim: made.append(1) or {"n": 0})
    assert sim.Require(spec) is sim.Require(spec)
    assert made == [1] and sim.packets == {"n": 0}
    sim.observer = "my observer"
    assert sim.Has("observer") and sim.observer == "my observer"
    with pytest.raises(AttributeError, match="store"):
        sim.not_a_store
    with sim.Timer("demo"):
        pass
    assert sim.stats["t_demo"] >= 0.0

# A write copies the values.  The field does not share memory with the tensor
# of the caller or with a second field
def test_a_field_write_copies_the_values():
    import numpy as np
    import torch as tch
    import radpy as rp
    mesh = rp.mesh.Spherical1D(np.linspace(0.0, 1.0, 4), device="cpu")
    mesh.Require([rp.fields.T_GAS, rp.fields.T_RAD])
    values = tch.tensor([1.0, 2.0, 3.0], dtype=tch.float64)
    mesh.gas.T_gas = values
    values[0] = 100.0
    assert mesh.gas.T_gas.tolist() == [1.0, 2.0, 3.0]
    field_tensor = mesh.gas.T_gas
    mesh.radiation.T_rad = mesh.gas.T_gas
    mesh.gas.T_gas = 7.0
    assert mesh.radiation.T_rad.tolist() == [1.0, 2.0, 3.0]
    assert mesh.gas.T_gas is field_tensor
    for block in mesh.Blocks(2):
        block.gas.T_gas = block.gas.T_gas + 1.0
    assert mesh.gas.T_gas.tolist() == [8.0, 8.0, 8.0]
    assert mesh.radiation.T_rad.tolist() == [1.0, 2.0, 3.0]
