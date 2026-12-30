"""HiGHS direct build: the rows are passed one constraint chunk at a time."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import linopy
from linopy.matrices import iter_row_chunks, one_constraint_dominates


@pytest.fixture
def model() -> linopy.Model:
    rng = np.random.default_rng(0)
    m = linopy.Model()
    i = pd.RangeIndex(12, name="i")
    x = m.add_variables(-5, 50, coords=[i], name="x", scaling=10)
    y = m.add_variables(0, coords=[i], name="y")
    mask = pd.Series(i % 3 != 0, i)
    m.add_constraints(2 * x >= rng.uniform(-4, 4, 12), name="masked", mask=mask)
    m.add_constraints(x + y >= rng.uniform(0, 3, 12), name="scaled", scaling=3)
    m.add_constraints(y.isel(i=[1, 4]) == 3, name="fixed")
    m.add_constraints(x.sum() - y.sum() <= 40, name="total")
    m.add_objective((rng.uniform(1, 3, 12) * x).sum() + 2 * y.sum())
    return m


@pytest.mark.parametrize("max_rows", [1, 5, 1000])
def test_chunks_match_matrices(model: linopy.Model, max_rows: int) -> None:
    M = model.matrices
    assert M.A is not None
    chunks = list(iter_row_chunks(model, M.var_scaling, max_rows))
    assert max(len(c.b) for c in chunks) <= max_rows
    A = sp.vstack(
        [
            sp.csr_array((c.data, c.indices, c.indptr), (len(c.b), M.A.shape[1]))
            for c in chunks
        ]
    )
    np.testing.assert_allclose(A.toarray(), M.A.toarray())
    np.testing.assert_allclose(np.concatenate([c.b for c in chunks]), M.b)
    np.testing.assert_array_equal(np.concatenate([c.sense for c in chunks]), M.sense)
    np.testing.assert_array_equal(np.concatenate([c.labels for c in chunks]), M.clabels)


def test_streamed_model_matches_file(model: linopy.Model) -> None:
    pytest.importorskip("highspy")
    solved = []
    for io_api in ("lp", "direct"):
        status, _ = model.solve("highs", io_api=io_api, output_flag=False)
        assert status == "ok"
        assert model.objective.value is not None
        M = model.matrices
        solved.append(np.concatenate([[model.objective.value], M.sol, M.dual]))
    from_file, direct = solved
    np.testing.assert_allclose(direct, from_file, atol=1e-7)


def test_model_without_constraints() -> None:
    pytest.importorskip("highspy")
    m = linopy.Model()
    x = m.add_variables(2, 9, name="x")
    m.add_objective(3 * x)
    m.solve("highs", io_api="direct", output_flag=False)
    assert m.objective.value == pytest.approx(6)


def test_dominating_constraint(model: linopy.Model) -> None:
    assert not one_constraint_dominates(model)
    assert not one_constraint_dominates(linopy.Model())
    x = model.variables["x"]
    model.add_constraints(x.cumsum("i") <= 1000, name="cumulative")
    assert one_constraint_dominates(model)
