#!/usr/bin/env python3
"""
Created on Tue Jan 28 09:03:35 2025.

@author: sid
"""

import sys
from operator import attrgetter
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_io import model  # noqa: F401

from linopy import GREATER_EQUAL, Model, solvers
from linopy.constants import Result, Solution, Status
from linopy.constraints import Constraint
from linopy.solver_capabilities import (
    SOLVER_REGISTRY,
    SolverFeature,
    SolverInfo,
    solver_supports,
)
from linopy.solvers import _installed_version_in


@pytest.fixture
def lp_only_solver() -> str:
    for name in ("glpk", "cbc"):
        if name in solvers.available_solvers:
            return name
    pytest.skip("Need an LP-only solver (glpk or cbc) installed")


@pytest.fixture
def simple_model() -> Model:
    m = Model(chunk=None)
    x = m.add_variables(name="x")
    y = m.add_variables(name="y")
    m.add_constraints(2 * x + 6 * y, GREATER_EQUAL, 10)
    m.add_constraints(4 * x + 2 * y, GREATER_EQUAL, 3)
    m.add_objective(2 * y + x)
    return m


@pytest.mark.parametrize("solver", sorted(set(solvers.licensed_solvers)))
def test_solver_instance_attached_after_solve(simple_model: Model, solver: str) -> None:
    simple_model.solve(solver)
    assert isinstance(simple_model.solver, solvers.Solver)
    assert simple_model.solver.status is not None
    assert simple_model.solver.status.is_ok
    assert simple_model.solver.solution is not None
    assert simple_model.solver_model is simple_model.solver.solver_model
    assert simple_model.solver_name == solver


@pytest.mark.parametrize("solver", sorted(set(solvers.licensed_solvers)))
def test_result_carries_solver_name(simple_model: Model, solver: str) -> None:
    if not solver_supports(solver, SolverFeature.DIRECT_API):
        pytest.skip("Solver does not support direct API.")
    instance = solvers.Solver.from_name(solver, simple_model, io_api="direct")
    result = instance.solve()
    assert result.solver_name == solver


@pytest.mark.parametrize("solver", sorted(set(solvers.licensed_solvers)))
def test_from_name_then_solve(simple_model: Model, solver: str) -> None:
    if not solver_supports(solver, SolverFeature.DIRECT_API):
        pytest.skip("Solver does not support direct API.")
    built = solvers.Solver.from_name(solver, simple_model, io_api="direct")
    assert built.solver_model is not None
    result = built.solve()
    simple_model.assign_result(result)

    reference = Model(chunk=None)
    rx = reference.add_variables(name="x")
    ry = reference.add_variables(name="y")
    reference.add_constraints(2 * rx + 6 * ry, GREATER_EQUAL, 10)
    reference.add_constraints(4 * rx + 2 * ry, GREATER_EQUAL, 3)
    reference.add_objective(2 * ry + rx)
    reference.solve(solver, io_api="direct")

    assert simple_model.status == "ok"
    assert simple_model.objective.value is not None
    assert reference.objective.value is not None
    assert np.isclose(simple_model.objective.value, reference.objective.value)


@pytest.mark.parametrize("solver", sorted(set(solvers.licensed_solvers)))
def test_from_name_set_names_false(simple_model: Model, solver: str) -> None:
    if not solver_supports(solver, SolverFeature.DIRECT_API):
        pytest.skip("Solver does not support direct API.")
    built = solvers.Solver.from_name(
        solver, simple_model, io_api="direct", set_names=False
    )
    result = built.solve()
    status, condition = simple_model.assign_result(result)

    assert status == "ok"
    assert condition == "optimal"
    assert simple_model.objective.value == pytest.approx(3.3)
    assert float(simple_model.variables["x"].solution) == pytest.approx(-0.1)
    assert float(simple_model.variables["y"].solution) == pytest.approx(1.7)


def test_from_name_unknown_solver_raises(simple_model: Model) -> None:
    with pytest.raises(ValueError, match="unknown solver"):
        solvers.Solver.from_name("not_a_real_solver", simple_model, io_api="direct")


@pytest.mark.skipif(
    "highs" not in set(solvers.licensed_solvers), reason="HiGHS is not installed"
)
@pytest.mark.parametrize("integer", [False, True], ids=["lp", "milp"])
@pytest.mark.parametrize("io_api", ["direct", "lp"])
@pytest.mark.parametrize("time_limit", [0.0, None], ids=["timeout", "optimal"])
def test_highs_primal_feasibility_after_time_limit(
    integer: bool, io_api: str, time_limit: float | None
) -> None:
    """Only import HiGHS solutions with feasible primal values."""
    m = Model()
    if integer:
        x = m.add_variables(binary=True, coords=[range(100)], name="x")
    else:
        x = m.add_variables(lower=0, upper=1, coords=[range(100)], name="x")

    m.add_constraints(x.sum() >= 50)
    m.add_objective(x.sum())

    options: dict[str, Any] = {
        "presolve": "off",
        "output_flag": False,
    }
    if time_limit is not None:
        options["time_limit"] = time_limit

    status, condition = m.solve(solver_name="highs", io_api=io_api, **options)

    assert status == "ok"

    if time_limit is not None:
        assert condition == "time_limit"
        objective = m.objective.value
        assert objective is not None
        assert np.isnan(objective)
        assert m.solver is not None
        assert m.solver.solution is not None
        assert m.solver.solution.primal.size == 0
    else:
        assert condition == "optimal"
        assert m.objective.value == pytest.approx(50.0)


@pytest.mark.skipif(
    "highs" not in set(solvers.licensed_solvers), reason="HiGHS is not installed"
)
def test_highs_time_limit_preserves_feasible_incumbent(
    simple_model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve a feasible HiGHS incumbent when termination is a time limit."""
    import highspy

    solver = solvers.Solver.from_name(
        "highs",
        simple_model,
        io_api="direct",
        options={"output_flag": False},
    )
    assert isinstance(solver, solvers.Highs)
    optimal = solver.solve()

    assert optimal.solution is not None
    assert optimal.status.termination_condition.value == "optimal"

    native = solver.solver_model
    assert native is not None
    assert (
        native.getInfo().primal_solution_status
        == highspy.SolutionStatus.kSolutionStatusFeasible
    )

    # Reuse a genuine feasible solution while simulating time-limit termination.
    monkeypatch.setattr(solvers, "_run_highs_with_keyboard_interrupt", lambda _: None)
    limited_native = MagicMock(wraps=native)
    limited_native.getModelStatus.return_value = highspy.HighsModelStatus.kTimeLimit

    result = solver._solve(limited_native, io_api="direct", sense="min")

    assert result.status.termination_condition.value == "time_limit"
    assert result.solution is not None
    assert result.solution.objective == pytest.approx(optimal.solution.objective)
    np.testing.assert_allclose(result.solution.primal, optimal.solution.primal)


@pytest.mark.skipif(
    "highs" not in set(solvers.licensed_solvers), reason="HiGHS is not installed"
)
def test_from_name_applies_solver_options(simple_model: Model) -> None:
    built = solvers.Solver.from_name(
        "highs", simple_model, io_api="direct", options={"time_limit": 123}
    )
    option_status, time_limit = built.solver_model.getOptionValue("time_limit")
    assert str(option_status) == "HighsStatus.kOk"
    assert time_limit == 123


@pytest.mark.skipif(
    "scip" not in set(solvers.licensed_solvers), reason="SCIP is not installed"
)
@pytest.mark.parametrize("integer", [False, True], ids=["lp", "milp"])
@pytest.mark.parametrize("timeout", [False, True], ids=["optimal", "timeout"])
def test_scip_solution_availability(
    integer: bool, timeout: bool, tmp_path: Path
) -> None:
    """Only extract or write SCIP solutions when an incumbent exists."""
    m = Model()

    if integer:
        x = m.add_variables(binary=True, coords=[range(20)], name="x")
    else:
        x = m.add_variables(lower=0, upper=1, coords=[range(20)], name="x")

    m.add_constraints(x.sum() >= 10)
    m.add_objective(x.sum())

    solution_fn = tmp_path / "scip.sol"
    options: dict[str, Any] = {"display/verblevel": 0}
    if timeout:
        options["limits/time"] = 0.0

    status, condition = m.solve(
        solver_name="scip",
        io_api="lp",
        problem_fn=tmp_path / "scip.lp",
        solution_fn=solution_fn,
        keep_files=True,
        **options,
    )

    assert status == "ok"
    assert m.solver_model is not None

    if timeout:
        assert condition == "time_limit"
        assert m.solver_model.getNSols() == 0
        objective = m.objective.value
        assert objective is not None
        assert np.isnan(objective)
        assert not solution_fn.exists()
    else:
        assert condition == "optimal"
        assert m.solver_model.getNSols() > 0
        assert m.objective.value == pytest.approx(10.0)
        assert solution_fn.exists()


@pytest.mark.skipif(
    "scip" not in set(solvers.licensed_solvers), reason="SCIP is not installed"
)
def test_scip_solution_limit_preserves_feasible_incumbent(tmp_path: Path) -> None:
    """Preserve a feasible SCIP incumbent when a solution limit is reached."""
    m = Model()

    x = m.add_variables(binary=True, coords=[range(50)], name="x")
    m.add_constraints(x.sum() >= 25)
    m.add_objective(x.sum())

    solution_fn = tmp_path / "scip.sol"

    options: dict[str, Any] = {
        "limits/solutions": 1,
        "presolving/maxrounds": 0,
        "display/verblevel": 0,
    }

    status, condition = m.solve(
        solver_name="scip",
        io_api="lp",
        problem_fn=tmp_path / "scip.lp",
        solution_fn=solution_fn,
        keep_files=True,
        **options,
    )

    assert status == "ok"
    assert condition == "terminated_by_limit"
    assert m.solver_model is not None
    assert m.solver_model.getNSols() > 0

    objective = m.objective.value
    assert objective is not None
    assert np.isfinite(objective)
    assert objective >= 25

    assert solution_fn.exists()


@pytest.mark.skipif(
    "scip" not in set(solvers.licensed_solvers), reason="SCIP is not installed"
)
def test_scip_quiet_model_solve(
    simple_model: Model, capfd: pytest.CaptureFixture[str]
) -> None:
    solver_options: dict[str, Any] = {"display/verblevel": 0}
    status, condition = simple_model.solve("scip", **solver_options)
    assert (status, condition) == ("ok", "optimal")
    assert capfd.readouterr() == ("", "")


@pytest.mark.skipif(
    "highs" not in set(solvers.licensed_solvers), reason="HiGHS is not installed"
)
def test_solver_state_compatibility_setters(simple_model: Model) -> None:
    simple_model.solver = solvers.Solver.from_name(
        "highs", simple_model, io_api="direct"
    )
    simple_model.solver_model = None
    assert simple_model.solver is None
    assert simple_model.solver_model is None
    assert simple_model.solver_name is None

    simple_model.solver = solvers.Solver.from_name(
        "highs", simple_model, io_api="direct"
    )
    simple_model.solver_name = None
    assert simple_model.solver is None
    assert simple_model.solver_model is None
    assert simple_model.solver_name is None

    with pytest.raises(AttributeError, match="managed via model.solver"):
        simple_model.solver_model = object()
    with pytest.raises(AttributeError, match="managed via model.solver"):
        simple_model.solver_name = "highs"


def test_assign_result_explicit(simple_model: Model) -> None:
    x_labels = simple_model.variables["x"].labels.values
    y_labels = simple_model.variables["y"].labels.values
    primal = np.full(simple_model._xCounter, np.nan)
    primal[int(x_labels)] = 1.5
    primal[int(y_labels)] = 2.0
    solution = Solution(primal=primal, objective=5.5)
    result = Result(
        status=Status.from_termination_condition("optimal"),
        solution=solution,
        solver_name="mock",
    )
    simple_model.solver = None
    simple_model.assign_result(result)
    assert simple_model.status == "ok"
    assert simple_model.termination_condition == "optimal"
    assert simple_model.objective.value == 5.5
    assert float(simple_model.variables["x"].solution) == 1.5
    assert float(simple_model.variables["y"].solution) == 2.0


def test_assign_result_with_sparse_constraints_avoids_data_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    m = Model(sparse=True)
    x = m.add_variables(coords=[range(3)], name="x")
    m.add_constraints(x >= 0, name="c")
    con = m.constraints["c"]
    assert con.lhs.is_sparse

    primal = np.arange(m._xCounter, dtype=float)
    dual = np.arange(m._cCounter, dtype=float) + 10
    result = Result(
        status=Status.from_termination_condition("optimal"),
        solution=Solution(primal=primal, dual=dual, objective=1.0),
        solver_name="mock",
    )

    def fail_data(self: Constraint) -> None:
        raise AssertionError("Constraint.data was accessed")

    monkeypatch.setattr(Constraint, "data", property(fail_data))
    m.assign_result(result)

    np.testing.assert_array_equal(m.variables["x"].solution.values, primal)
    np.testing.assert_array_equal(m.constraints["c"].dual.values, dual)


@pytest.mark.skipif(
    "gurobi" not in set(solvers.licensed_solvers), reason="Gurobi is not installed"
)
def test_gurobi_env_persists_after_solve(simple_model: Model) -> None:
    simple_model.solve("gurobi", io_api="direct")
    assert simple_model.solver is not None
    assert simple_model.solver.env is not None
    assert isinstance(simple_model.solver_model.NumVars, int)


@pytest.mark.skipif(
    "copt" not in set(solvers.licensed_solvers), reason="COPT is not installed"
)
def test_copt_closes_env_per_solve(
    simple_model: Model, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The file interface closes its environment before returning, so it must not
    hand back a solver model that outlives it. Holding the environment open
    instead would leak it: nothing closes a solver that is merely dropped.
    """
    import coptpy

    closes: list[object] = []
    original = coptpy.Envr.close

    def close(self: Any) -> None:
        closes.append(self)
        original(self)

    monkeypatch.setattr(coptpy.Envr, "close", close)

    simple_model.solve("copt")

    assert simple_model.solver_model is None
    assert closes


def test_solver_defines_no_finalizer() -> None:
    """
    A solver is only reachable in a Model/Solver reference cycle, so a
    finalizer would tear down native handles mid-collection.
    """
    assert not hasattr(solvers.Solver, "__del__")


@pytest.mark.parametrize("solver", sorted(set(solvers.licensed_solvers)))
def test_solver_close_releases_state(simple_model: Model, solver: str) -> None:
    simple_model.solve(solver)
    solver_instance = simple_model.solver
    assert solver_instance is not None
    solver_instance.close()
    assert solver_instance.solver_model is None
    assert solver_instance.env is None


@pytest.mark.skipif(
    "gurobi" not in set(solvers.licensed_solvers), reason="Gurobi is not installed"
)
@pytest.mark.parametrize("io_api", ["direct", "lp"])
def test_gurobi_close_disposes_held_solver_model(
    simple_model: Model, io_api: str
) -> None:
    """
    close() must dispose the gurobipy model even while a reference to it is
    held: a merely dereferenced model keeps the underlying env — and with it
    the license — acquired until garbage collection.
    """
    import gurobipy

    simple_model.solve("gurobi", io_api=io_api)
    held = simple_model.solver_model
    assert isinstance(held.NumVars, int)

    simple_model.solver = None

    with pytest.raises(gurobipy.GurobiError, match="freed"):
        _ = held.NumVars


free_mps_problem = """NAME               sample_mip
ROWS
 N  obj
 G  c1
 L  c2
 E  c3
COLUMNS
    col1        obj       5
    col1        c1        2
    col1        c2        4
    col1        c3        1
    MARK0000  'MARKER'                 'INTORG'
    colu2        obj       3
    colu2        c1        3
    colu2        c2        2
    colu2        c3        1
    col3        obj       7
    col3        c1        4
    col3        c2        3
    col3        c3        1
    MARK0001  'MARKER'                 'INTEND'
RHS
    RHS_V     c1        12
    RHS_V     c2        15
    RHS_V     c3        6
BOUNDS
 UP BOUND     col1        4
 UI BOUND     colu2        3
 UI BOUND     col3        5
ENDATA
"""

free_lp_problem = """
Maximize
    z: 3 x + 4 y
Subject To
    c1: 2 x + y <= 10
    c2: x + 2 y <= 12
Bounds
    0 <= x
    0 <= y
End
"""


@pytest.mark.parametrize("solver", set(solvers.licensed_solvers))
def test_free_mps_solution_parsing(solver: str, tmp_path: Path) -> None:
    try:
        solver_enum = solvers.SolverName(solver.lower())
        solver_class = getattr(solvers, solver_enum.name)
    except ValueError:
        raise ValueError(f"Solver '{solver}' is not recognized")

    if not solver_supports(solver, SolverFeature.READ_MODEL_FROM_FILE):
        pytest.skip("Solver does not support reading model from file.")

    # Write the MPS file to the temporary directory
    mps_file = tmp_path / "problem.mps"
    mps_file.write_text(free_mps_problem)

    # Create a solution file path in the temporary directory
    sol_file = tmp_path / "solution.sol"

    s = solver_class()
    result = s.solve_problem(problem_fn=mps_file, solution_fn=sol_file)

    assert result.status.is_ok
    assert result.solution.objective == 30.0


@pytest.mark.skipif(
    "scip" not in set(solvers.licensed_solvers), reason="SCIP is not installed"
)
def test_scip_lp_returns_duals() -> None:
    m = Model()
    x = m.add_variables(lower=0, name="x")
    y = m.add_variables(lower=0, name="y")
    m.add_constraints(x + y >= 4, name="c1")
    m.add_constraints(x + 3 * y >= 6, name="c2")
    m.add_objective(2 * x + 3 * y)
    status, _ = m.solve("scip")

    assert status == "ok"
    assert m.objective.value == pytest.approx(9)
    assert m.constraints["c1"].dual.item() == pytest.approx(1.5)
    assert m.constraints["c2"].dual.item() == pytest.approx(0.5)


@pytest.mark.skipif(
    "scip" not in set(solvers.licensed_solvers), reason="SCIP is not installed"
)
def test_scip_milp_returns_no_duals() -> None:
    m = Model()
    x = m.add_variables(lower=0, integer=True, name="x")
    y = m.add_variables(lower=0, name="y")
    m.add_constraints(x + y >= 4.5, name="c1")
    m.add_constraints(x + 3 * y >= 6, name="c2")
    m.add_constraints(x <= 3.5, name="c3")
    m.add_objective(2 * x + 3 * y)
    status, _ = m.solve("scip")

    assert status == "ok"
    assert m.objective.value == pytest.approx(10.5)
    with pytest.raises(AttributeError, match="dual"):
        _ = m.constraints["c1"].dual


@pytest.mark.skipif(
    "knitro" not in set(solvers.licensed_solvers), reason="Knitro is not installed"
)
def test_knitro_solver_mps(tmp_path: Path) -> None:
    """Test Knitro solver with a simple MPS problem."""
    knitro = solvers.Knitro()

    mps_file = tmp_path / "problem.mps"
    mps_file.write_text(free_mps_problem)
    sol_file = tmp_path / "solution.sol"

    result = knitro.solve_problem(problem_fn=mps_file, solution_fn=sol_file)

    assert result.status.is_ok
    assert result.solution is not None
    assert result.solution.objective == 30.0


@pytest.mark.skipif(
    "knitro" not in set(solvers.licensed_solvers), reason="Knitro is not installed"
)
def test_knitro_solver_for_lp(tmp_path: Path) -> None:
    """Test Knitro solver with a simple LP problem."""
    knitro = solvers.Knitro()

    lp_file = tmp_path / "problem.lp"
    lp_file.write_text(free_lp_problem)
    sol_file = tmp_path / "solution.sol"

    result = knitro.solve_problem(problem_fn=lp_file, solution_fn=sol_file)

    assert result.status.is_ok
    assert result.solution is not None
    assert result.solution.objective == pytest.approx(26.666, abs=1e-3)


@pytest.mark.skipif(
    "knitro" not in set(solvers.licensed_solvers), reason="Knitro is not installed"
)
def test_knitro_solver_with_options(tmp_path: Path) -> None:
    """Test Knitro solver with custom options."""
    knitro = solvers.Knitro(options={"maxit": 100, "feastol": 1e-6})

    mps_file = tmp_path / "problem.mps"
    mps_file.write_text(free_mps_problem)
    sol_file = tmp_path / "solution.sol"
    log_file = tmp_path / "knitro.log"

    result = knitro.solve_problem(
        problem_fn=mps_file, solution_fn=sol_file, log_fn=log_file
    )
    assert result.status.is_ok


@pytest.mark.skipif(
    "knitro" not in set(solvers.licensed_solvers), reason="Knitro is not installed"
)
def test_knitro_solver_with_model_raises_error(model: Model) -> None:  # noqa: F811
    """Test Knitro solver raises NotImplementedError for model-based solving."""
    knitro = solvers.Knitro()
    with pytest.raises(
        NotImplementedError, match="Direct API not implemented for knitro"
    ):
        knitro.solve_problem(model=model)


@pytest.mark.skipif(
    "knitro" not in set(solvers.licensed_solvers), reason="Knitro is not installed"
)
def test_knitro_solver_no_log(tmp_path: Path) -> None:
    """Test Knitro solver without log file."""
    knitro = solvers.Knitro(options={"outlev": 0})

    mps_file = tmp_path / "problem.mps"
    mps_file.write_text(free_mps_problem)
    sol_file = tmp_path / "solution.sol"

    result = knitro.solve_problem(problem_fn=mps_file, solution_fn=sol_file)

    assert result.status.is_ok


@pytest.mark.skipif(
    "gurobi" not in set(solvers.licensed_solvers), reason="Gurobi is not installed"
)
def test_gurobi_environment_with_dict(model: Model, tmp_path: Path) -> None:  # noqa: F811
    gurobi = solvers.Gurobi()

    mps_file = tmp_path / "problem.mps"
    mps_file.write_text(free_mps_problem)
    sol_file = tmp_path / "solution.sol"

    log1_file = tmp_path / "gurobi1.log"
    result = gurobi.solve_problem(
        problem_fn=mps_file, solution_fn=sol_file, env={"LogFile": str(log1_file)}
    )

    assert result.status.is_ok
    assert log1_file.exists()

    log2_file = tmp_path / "gurobi2.log"
    gurobi.solve_problem(
        model=model, solution_fn=sol_file, env={"LogFile": str(log2_file)}
    )
    assert result.status.is_ok
    assert log2_file.exists()


@pytest.mark.skipif(
    "gurobi" not in set(solvers.licensed_solvers), reason="Gurobi is not installed"
)
def test_gurobi_environment_with_gurobi_env(model: Model, tmp_path: Path) -> None:  # noqa: F811
    import gurobipy as gp

    gurobi = solvers.Gurobi()

    mps_file = tmp_path / "problem.mps"
    mps_file.write_text(free_mps_problem)
    sol_file = tmp_path / "solution.sol"

    log1_file = tmp_path / "gurobi1.log"

    with gp.Env(params={"LogFile": str(log1_file)}) as env:
        result = gurobi.solve_problem(
            problem_fn=mps_file, solution_fn=sol_file, env=env
        )

    assert result.status.is_ok
    assert log1_file.exists()

    log2_file = tmp_path / "gurobi2.log"
    with gp.Env(params={"LogFile": str(log2_file)}) as env:
        gurobi.solve_problem(model=model, solution_fn=sol_file, env=env)
    assert result.status.is_ok
    assert log2_file.exists()


@pytest.mark.parametrize(
    "solver_cls, feature, expected",
    [
        (solvers.Gurobi, SolverFeature.SOS_CONSTRAINTS, True),
        (solvers.Gurobi, SolverFeature.GPU_ACCELERATION, False),
        (solvers.Highs, SolverFeature.SOS_CONSTRAINTS, False),
        (solvers.Highs, SolverFeature.SEMI_CONTINUOUS_VARIABLES, True),
        (solvers.CBC, SolverFeature.LP_FILE_NAMES, False),
        (solvers.CBC, SolverFeature.INTEGER_VARIABLES, True),
        (solvers.cuPDLPx, SolverFeature.DIRECT_API, True),
        (solvers.cuPDLPx, SolverFeature.GPU_ACCELERATION, True),
        (solvers.cuPDLPx, SolverFeature.GPU_ONLY, True),
        (solvers.cuPDLPx, SolverFeature.QUADRATIC_OBJECTIVE, False),
        (solvers.cuOpt, SolverFeature.DIRECT_API, True),
        (solvers.cuOpt, SolverFeature.GPU_ACCELERATION, True),
        (solvers.cuOpt, SolverFeature.GPU_ONLY, True),
        (solvers.cuOpt, SolverFeature.INTEGER_VARIABLES, True),
        (solvers.cuOpt, SolverFeature.SEMI_CONTINUOUS_VARIABLES, True),
        (solvers.cuOpt, SolverFeature.QUADRATIC_OBJECTIVE, True),
        (solvers.cuOpt, SolverFeature.SOS_CONSTRAINTS, False),
        (solvers.Gurobi, SolverFeature.GPU_ONLY, False),
        (solvers.Xpress, SolverFeature.GPU_ONLY, False),
        (solvers.PIPS, SolverFeature.INTEGER_VARIABLES, False),
    ],
)
def test_solver_class_supports_feature(
    solver_cls: type[solvers.Solver], feature: SolverFeature, expected: bool
) -> None:
    assert solver_cls.supports(feature) is expected


def test_solver_instance_supports_matches_class() -> None:
    feature = SolverFeature.QUADRATIC_OBJECTIVE
    assert solvers.Gurobi.supports(feature) is True
    if "gurobi" in solvers.licensed_solvers:
        assert solvers.Gurobi().supports(feature) is True


@pytest.mark.parametrize("solver_name", [n.value for n in solvers.SolverName])
def test_capability_shim_round_trips(solver_name: str) -> None:
    solver_cls = getattr(solvers, solvers.SolverName(solver_name).name)
    for feature in SolverFeature:
        assert solver_supports(solver_name, feature) == solver_cls.supports(feature)


@pytest.mark.parametrize("solver_name", [n.value for n in solvers.SolverName])
def test_iis_feature_matches_override(solver_name: str) -> None:
    solver_cls = getattr(solvers, solvers.SolverName(solver_name).name)
    overridden = (
        solver_cls.compute_infeasibilities is not solvers.Solver.compute_infeasibilities
    )
    assert solver_cls.supports(SolverFeature.IIS_COMPUTATION) == overridden


def test_solver_registry_iter_and_index() -> None:
    names = list(SOLVER_REGISTRY)
    assert "gurobi" in names
    for name in names:
        info = SOLVER_REGISTRY[name]
        assert isinstance(info, SolverInfo)
        assert isinstance(info.features, frozenset)
        assert info.name == name


@pytest.mark.skipif(
    "xpress" not in set(solvers.licensed_solvers), reason="Xpress is not installed"
)
def test_xpress_gpu_feature_reflects_installed_version() -> None:
    assert solvers.Xpress.supports(
        SolverFeature.GPU_ACCELERATION
    ) == _installed_version_in("xpress", ">=9.8.0")


@pytest.mark.skipif(
    "xpress" not in set(solvers.licensed_solvers), reason="Xpress is not installed"
)
def test_xpress_direct_maximize() -> None:
    m = Model()
    x = m.add_variables(lower=0, upper=10, name="x")
    m.add_objective(x, sense="max")

    m.solve(solver_name="xpress", io_api="direct")

    assert np.isclose(x.solution.values, 10)


class TestValidateModelOnBuild:
    """Solver._build() runs solver-feature checks regardless of entry point."""

    def test_quadratic_without_qp_support_raises(self, lp_only_solver: str) -> None:
        m = Model()
        x = m.add_variables(name="x", lower=0, upper=10)
        m.add_objective(x * x, sense="min")

        with pytest.raises(ValueError, match="does not support quadratic"):
            solvers.Solver.from_name(lp_only_solver, m, io_api="lp")

    def test_semi_continuous_without_support_raises(self, lp_only_solver: str) -> None:
        m = Model()
        x = m.add_variables(name="x", lower=1, upper=10, semi_continuous=True)
        m.add_objective(x)

        with pytest.raises(ValueError, match="does not support semi-continuous"):
            solvers.Solver.from_name(lp_only_solver, m, io_api="lp")

    @pytest.mark.skipif(
        "highs" not in solvers.licensed_solvers, reason="HiGHS not installed"
    )
    def test_solve_without_objective_raises(self) -> None:
        m = Model()
        m.add_variables(name="x", lower=0, upper=10)
        # No objective added — both entry points should raise the same error.
        with pytest.raises(ValueError, match="No objective has been set"):
            solvers.Solver.from_name("highs", m, io_api="lp").solve()
        with pytest.raises(ValueError, match="No objective has been set"):
            m.solve("highs")


class TestSolverDoesNotMutateModel:
    """Solver.from_model() must not mutate model state (sanitize stays Model-level)."""

    @pytest.mark.skipif(
        "highs" not in solvers.licensed_solvers, reason="HiGHS not installed"
    )
    def test_from_model_leaves_constraints_untouched(self) -> None:
        m = Model()
        x = m.add_variables(name="x", lower=0, upper=10)
        # Constraint with a near-zero coefficient — would be sanitized away if
        # the Solver path were sanitizing on build.
        m.add_constraints(1e-12 * x + x >= 0, name="c")
        m.add_objective(x)

        before = m.constraints["c"].coeffs.values.copy()
        solvers.Solver.from_name("highs", m, io_api="lp")
        after = m.constraints["c"].coeffs.values

        assert np.allclose(before, after, equal_nan=True), (
            "Solver.from_model() must not mutate model constraints. "
            "Sanitization is a Model-level primitive; call "
            "model.constraints.sanitize_infinities() "
            "explicitly before building."
        )


class TestAssignResultWiring:
    """assign_result(result, solver=...) populates model.solver."""

    @pytest.mark.skipif(
        "highs" not in solvers.licensed_solvers, reason="HiGHS not installed"
    )
    def test_assign_result_with_solver_wires_model_solver(self) -> None:
        m = Model()
        x = m.add_variables(name="x", lower=0, upper=10)
        m.add_objective(x, sense="min")

        assert m.solver is None
        solver = solvers.Solver.from_name("highs", m, io_api="lp")
        result = solver.solve()
        m.assign_result(result, solver=solver)

        assert m.solver is solver
        assert m.solver_model is solver.solver_model

    @pytest.mark.skipif(
        "highs" not in solvers.licensed_solvers, reason="HiGHS not installed"
    )
    def test_assign_result_without_solver_kwarg_leaves_solver_unset(self) -> None:
        m = Model()
        x = m.add_variables(name="x", lower=0, upper=10)
        m.add_objective(x, sense="min")

        solver = solvers.Solver.from_name("highs", m, io_api="lp")
        result = solver.solve()
        m.assign_result(result)  # no solver kwarg

        assert m.solver is None


@pytest.mark.parametrize(
    "objective_text, expected",
    [
        (" obj = 1234.56 (MINimum)", 1234.56),
        (" obj = 0 (MINimum)", 0.0),
        (" obj = -3.5 (MAXimum)", -3.5),
        (" obj = +42 (MINimum)", 42.0),
        (" obj = .5 (MINimum)", 0.5),
        (" obj = 1.5e+06 (MAXimum)", 1.5e6),
        (" obj = -2E-3 (MINimum)", -2e-3),
        (" net_present_value = 1234.5 (MINimum)", 1234.5),
        (" obj1 = 1234.56 (MINimum)", 1234.56),
        (" c2e = -7.5e2 (MAXimum)", -750.0),
        ("  3.5 (MINimum)", 3.5),
        ("  -1.5e3 (MAXimum)", -1500.0),
        ("  0 (MINimum)", 0.0),
    ],
)
def test_parse_glpk_objective(objective_text: str, expected: float) -> None:
    assert solvers.GLPK._parse_objective(objective_text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "objective_text",
    [
        " obj = (MINimum)",
        " unbounded",
        "",
    ],
)
def test_parse_glpk_objective_no_value_raises(objective_text: str) -> None:
    with pytest.raises(ValueError, match="Could not parse objective value"):
        solvers.GLPK._parse_objective(objective_text)


class TestMosekChooseSolution:
    @pytest.mark.parametrize(
        "solstas, expected",
        [
            pytest.param(
                {"bas": "optimal", "itr": "dual_infeas_cer"},
                "bas",
                id="prefers_bas_when_itr_is_farkas",
            ),
            pytest.param(
                {"bas": "optimal", "itr": "optimal"}, "itr", id="prefers_itr_on_tie"
            ),
            pytest.param({"itr": "optimal"}, "itr", id="only_itr_defined"),
            pytest.param({"bas": "optimal"}, "bas", id="only_bas_defined"),
            pytest.param({}, None, id="nothing_defined"),
            pytest.param({"itg": "integer_optimal"}, "itg", id="itg_for_mip"),
            pytest.param(
                {"bas": "optimal", "itr": "optimal", "itg": "integer_optimal"},
                "itg",
                id="itg_wins_over_bas_itr",
            ),
            pytest.param(
                {"bas": "unknown", "itr": "optimal"},
                "itr",
                id="optimal_itr_over_unknown_bas",
            ),
            pytest.param(
                {"bas": "optimal", "itr": "unknown"},
                "bas",
                id="optimal_bas_over_unknown_itr",
            ),
            pytest.param(
                {"bas": "prim_infeas_cer", "itr": "dual_infeas_cer"},
                "itr",
                id="falls_back_to_itr_when_both_non_optimal",
            ),
        ],
    )
    def test_choose_solution(
        self, solstas: dict[str, str], expected: str | None
    ) -> None:
        mosek = pytest.importorskip("mosek", reason="Mosek is not installed")
        defined = {
            attrgetter(soltype)(mosek.soltype): attrgetter(solsta)(mosek.solsta)
            for soltype, solsta in solstas.items()
        }
        task = MagicMock()
        task.solutiondef.side_effect = lambda st: st in defined
        task.getsolsta.side_effect = defined.get
        chosen = solvers.Mosek._choose_solution(task)
        if expected is None:
            assert chosen is None
        else:
            assert chosen is attrgetter(expected)(mosek.soltype)

    @pytest.mark.parametrize("log_fn", [None, Path("mosek.log")])
    def test_log_stream_console_and_file(
        self, log_fn: Path | None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Mocked task and module: runs without an installed or licensed Mosek.
        fake_mosek = MagicMock()
        monkeypatch.setattr(solvers, "mosek", fake_mosek)
        monkeypatch.setattr(
            solvers.Mosek, "is_available", classmethod(lambda cls: True)
        )
        task = MagicMock()
        solver = solvers.Mosek()
        # Only the stream setup matters; the rest of the solve runs on mocks.
        solver._solve(task, None, log_fn, None, None, "direct", "min")

        log = fake_mosek.streamtype.log
        task.set_Stream.assert_called_once_with(log, sys.stdout.write)
        if log_fn is None:
            task.linkfiletostream.assert_not_called()
        else:
            task.linkfiletostream.assert_called_once_with(
                log, solvers.path_to_string(log_fn), 0
            )

    @pytest.mark.skipif(
        "mosek" not in set(solvers.licensed_solvers),
        reason="Mosek is not licensed",
    )
    def test_smoke_lp(self) -> None:
        import math

        m = Model()
        x = m.add_variables(name="x", lower=0)
        m.add_constraints(2 * x >= 10, name="c1")
        m.add_objective(x)

        result = solvers.Solver.from_name("mosek", m).solve()

        assert result.status.is_ok
        assert result.solution is not None
        assert math.isfinite(result.solution.objective)
        assert result.solution.objective == pytest.approx(5.0, abs=1e-3)


def test_cplex_unscaled_infeasibilities_is_imprecise_but_ok() -> None:
    """CPLEX 'optimal with unscaled infeasibilities' must keep its solution (#368)."""
    condition = "optimal with unscaled infeasibilities"
    tc = solvers.Cplex.CONDITION_MAP[condition]
    status = Status.from_termination_condition(tc)
    assert status.termination_condition == "imprecise"
    assert status.is_ok
