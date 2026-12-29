import torch as tch
from radpy.utils.root_solving import Brent, ReportRootSolve, RootIsOk

F64 = tch.float64

def test_roots_of_a_cubic():
    target = tch.logspace(-3, 3, 50, dtype=F64)
    x_root, ok, report = Brent(lambda unknown: unknown ** 3 - target, tch.zeros(50, dtype=F64),
                               tch.full((50,), 20.0, dtype=F64), 100, 1e-12)
    assert bool(ok.all())
    assert tch.allclose(x_root, target ** (1.0 / 3.0), rtol=1e-9)
    assert bool(report.flags[:, 0].bool().all()) and bool(report.flags[:, 1].bool().all())
    assert report.n_iterations < 60
    assert bool(RootIsOk(report.flags).all())
    assert ReportRootSolve("x", [report], 100, 1e-12) is None

def test_rows_without_a_bracket_are_clamped():
    target = tch.tensor([-5.0, 2.0, 50.0], dtype=F64)
    x_low = tch.zeros(3, dtype=F64)
    x_high = tch.full((3,), 10.0, dtype=F64)
    x_root, ok, report = Brent(lambda unknown: unknown - target, x_low, x_high, 100, 1e-12)
    assert bool(ok.all())
    assert float(x_root[0]) == 0.0 and float(x_root[2]) == 10.0
    assert abs(float(x_root[1]) - 2.0) < 1e-9
    flags = report.flags.bool()
    assert flags[:, 4].tolist() == [True, False, False]
    assert flags[:, 5].tolist() == [False, False, True]
    text = ReportRootSolve("x", [report], 100, 1e-12)
    assert "low limit" in text and "high limit" in text

def test_root_at_an_end_of_the_bracket():
    x_root, ok, report = Brent(lambda unknown: unknown - 1.0, tch.ones(1, dtype=F64),
                               tch.full((1,), 4.0, dtype=F64), 100, 1e-12)
    assert bool(ok.all()) and float(x_root[0]) == 1.0
    assert bool(report.flags[0, 2])

def test_iteration_limit_gives_a_row_that_is_not_ok():
    target = tch.tensor([3.0], dtype=F64)
    x_root, ok, report = Brent(lambda unknown: tch.tanh(50.0 * (unknown - target)),
                               tch.zeros(1, dtype=F64), tch.full((1,), 100.0, dtype=F64),
                               2, 1e-14)
    assert not bool(ok.any())
    assert "did not converge" in ReportRootSolve("x", [report], 2, 1e-14)
