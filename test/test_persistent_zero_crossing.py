"""
Persistent coefficient updates must handle zero crossings.

Failure modes: crossing zero causes an unnecessary rebuild, a removed term
remains active in the solver, a restored term is not inserted, same-model
updates miss a dirty coefficient, or a fully zero row retains old coefficients.
Replacing the matrix in bulk (HiGHS) must also keep names, integrality, sense
and basis, and must agree with the entry-wise path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.sparse import csc_array

from linopy import Model
from linopy.persistent import ModelDiff, RebuildReason, RebuildRequiredError
from linopy.solvers import Highs, Solver


@pytest.fixture(params=["entrywise", "bulk"], autouse=True)
def coef_path(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    limit = 0 if request.param == "bulk" else 10**9
    monkeypatch.setattr(Highs, "_MAX_COEF_PATTERN_UPDATES", limit)
    return request.param


def _activation_model(ratio: float, sparse: bool) -> Model:
    model = Model(sparse=sparse)
    activation = model.add_variables(0, 1, name="activation")
    reservation = model.add_variables(0, 1, name="reservation")
    model.add_constraints(activation <= ratio * reservation, name="limit")
    model.add_objective(-activation)
    return model


@pytest.mark.parametrize("ratios", [(1.0, 0.0, 1.0), (0.0, 1.0, 0.0)])
@pytest.mark.parametrize(
    "sparse,same_model", [(False, False), (True, False), (False, True)]
)
def test_zero_crossing_updates_match_fresh_solve(
    ratios: tuple[float, ...],
    sparse: bool,
    same_model: bool,
) -> None:
    solver = Solver.from_name(
        "highs",
        model=_activation_model(ratios[0], sparse),
        io_api="direct",
        track_updates=True,
        set_names=False,
    )
    solver.solve(assign=True)
    for ratio in ratios[1:]:
        if same_model:
            updated = solver.model
            assert updated is not None
            activation = updated.variables["activation"]
            reservation = updated.variables["reservation"]
            updated.constraints["limit"].update(lhs=activation - ratio * reservation)
        else:
            updated = _activation_model(ratio, sparse)
        solver.update(updated)
        solver.solve(assign=True)
        fresh = _activation_model(ratio, sparse)
        fresh.solve(solver_name="highs", io_api="direct")
        updated_value = updated.objective.value
        fresh_value = fresh.objective.value
        assert updated_value is not None
        assert fresh_value is not None
        np.testing.assert_allclose(updated_value, fresh_value)
        np.testing.assert_allclose(updated_value, -ratio)
        assert solver._rebuilds == 0
    solver.close()


@pytest.mark.parametrize("sparse", [False, True])
def test_entire_row_zero_crossing_updates_in_place(sparse: bool) -> None:
    def build(ratio: float) -> Model:
        model = Model(sparse=sparse)
        x = model.add_variables(0, 1, name="x")
        model.add_constraints(ratio * x <= 0, name="limit")
        model.add_objective(-x)
        return model

    solver = Solver.from_name(
        "highs",
        model=build(1.0),
        io_api="direct",
        track_updates=True,
    )
    solver.solve(assign=True)
    for ratio in (0.0, 1.0):
        model = build(ratio)
        solver.solve(model, assign=True)
        value = model.objective.value
        assert value is not None
        np.testing.assert_allclose(value, ratio - 1)
        assert solver._rebuilds == 0
    solver.close()


def _shifted_model(shift: int, factor: float) -> Model:
    model = Model()
    index = [range(20)]
    x = model.add_variables(0, 10, coords=index, name="x")
    y = model.add_variables(0, 10, coords=index, name="y", integer=True)
    model.add_constraints(x + factor * y.roll(dim_0=shift) <= 7.5, name="mixed")
    model.add_constraints(x + y <= 9, name="fixed")
    model.add_objective((x + 1.5 * y).sum(), sense="max")
    return model


def _dense(lp: Any) -> np.ndarray:
    A = lp.a_matrix_
    shape = (lp.num_row_, lp.num_col_)
    return csc_array((A.value_, A.index_, A.start_), shape=shape).toarray()


def test_native_model_matches_fresh_build() -> None:
    solver = Solver.from_name(
        "highs",
        model=_shifted_model(0, 1.0),
        io_api="direct",
        track_updates=True,
        set_names=True,
    )
    solver.solve(assign=True)
    updated = _shifted_model(1, 2.0)
    solver.solve(updated, assign=True, disallow_rebuild=True)

    fresh = _shifted_model(1, 2.0)
    fresh_solver = Solver.from_name(
        "highs", model=fresh, io_api="direct", set_names=True
    )
    fresh_solver.solve(assign=True)

    lp, expected = solver.solver_model.getLp(), fresh_solver.solver_model.getLp()
    np.testing.assert_array_equal(_dense(lp), _dense(expected))
    assert len(lp.a_matrix_.value_) == len(expected.a_matrix_.value_)
    for attr in ("row_lower_", "row_upper_", "col_lower_", "col_upper_", "col_cost_"):
        np.testing.assert_array_equal(getattr(lp, attr), getattr(expected, attr))
    for attr in ("row_names_", "col_names_", "integrality_", "sense_"):
        assert getattr(lp, attr) == getattr(expected, attr)
    assert updated.objective.value == pytest.approx(fresh.objective.value)
    solver.close()
    fresh_solver.close()


def test_rejected_zero_crossing_honors_rebuild_policy(
    coef_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import highspy

    solver = Solver.from_name(
        "highs",
        model=_activation_model(1.0, False),
        io_api="direct",
        track_updates=True,
    )
    solver.solve(assign=True)
    updated = _activation_model(0.0, False)
    method = "passModel" if coef_path == "bulk" else "changeCoeff"
    monkeypatch.setattr(
        solver.solver_model, method, lambda *_: highspy.HighsStatus.kError
    )
    with pytest.raises(RebuildRequiredError, match="HiGHS rejected") as exc:
        solver.solve(updated, disallow_rebuild=True, assign=True)
    assert exc.value.reason is RebuildReason.BACKEND_REJECTED
    assert solver._rebuilds == 0

    # A refused update must leave the change pending for a retry.
    solver.solve(updated, assign=True)
    assert solver._rebuilds == 1
    assert updated.objective.value == pytest.approx(0.0)
    solver.close()


def test_update_keeps_basis() -> None:
    solver = Solver.from_name(
        "highs",
        model=_activation_model(1.0, False),
        io_api="direct",
        track_updates=True,
    )
    solver.solve(assign=True)
    before = solver.solver_model.getBasis()
    assert before.valid
    solver.update(_activation_model(0.0, False))
    after = solver.solver_model.getBasis()
    assert after.valid
    assert after.col_status == before.col_status
    assert after.row_status == before.row_status
    solver.close()


def test_diff_counts_pattern_updates() -> None:
    def build(coeffs: list[float]) -> Model:
        model = Model()
        x = model.add_variables(0, 1, coords=[range(4)], name="x")
        model.add_constraints((np.array(coeffs) * x).sum() <= 1, name="c")
        model.add_objective(x.sum())
        return model

    # one value change, one removal, one insertion, one unchanged entry
    diff = ModelDiff.from_models(build([1, 2, 0, 4]), build([3, 0, 5, 4]))
    assert isinstance(diff, ModelDiff)
    assert diff.n_coef_updates == 3
    assert diff.n_coef_pattern_updates == 2

    diff = ModelDiff.from_models(build([1, 2, 0, 4]), build([3, 2, 0, 4]))
    assert isinstance(diff, ModelDiff)
    assert diff.n_coef_pattern_updates == 0
