"""
Building declarations from mathspec programs: variables, constraints, the
objective, SOS-constrained curves, coverage refusals, side-swapped
expressions and the assumptions checked against the data.
"""

from __future__ import annotations

import glob
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xarray as xr

pytest.importorskip("mathspec")
pytest.importorskip("highspy")
yaml = pytest.importorskip("yaml")

from mathspec.errors import LanguageError  # noqa: E402
from spec_helpers import (  # noqa: E402
    CURVE_DATA,
    CURVE_SPEC,
    DISPATCH_DATA,
    DISPATCH_P,
    EXAMPLE_DISPATCH,
    EXAMPLES_DIR,
    FULL_X,
    FULL_Y,
    GENERATOR,
    MASKED_CURVE_SPEC,
    RAGGED_X,
    RAGGED_Y,
    UNITS,
    curve,
    eager,
    mapped,
    needs_examples,
    solved,
    with_,
    yaml_dict,
)

import linopy  # noqa: E402
from linopy import Model  # noqa: E402
from linopy.constants import TERM_DIM  # noqa: E402
from linopy.spec import SpecDataError, evaluate  # noqa: E402
from linopy.spec.api import lower  # noqa: E402
from linopy.testing import (  # noqa: E402
    assert_conequal,
    assert_linequal,
    assert_model_equal,
    assert_quadequal,
    synthetic_sources,
)

REFUSED: dict[str, tuple[type[Exception], str]] = {
    "operators/shift_by_parameter.yaml": (
        SpecDataError,
        "the synthetic data leaves a 0 >= demand row",
    ),
    "pypsa.yaml": (
        SpecDataError,
        "the synthetic data breaks Generator_marginal_cost_curve_on_a_fixed_build",
    ),
}


def example(path: str) -> Any:
    """*path* as a sweep case, expected to raise where :data:`REFUSED` names it."""
    name = Path(path).relative_to(EXAMPLES_DIR or "").as_posix()
    marks = []
    if name in REFUSED:
        raises, reason = REFUSED[name]
        marks = [pytest.mark.xfail(strict=True, raises=raises, reason=reason)]
    return pytest.param(Path(path), id=name, marks=marks)


EXAMPLES = (
    sorted(
        glob.glob(f"{EXAMPLES_DIR}/*.yaml")
        + glob.glob(f"{EXAMPLES_DIR}/operators/*.yaml")
        + glob.glob(f"{EXAMPLES_DIR}/ports/*.yaml")
        + glob.glob(f"{EXAMPLES_DIR}/times/*.yaml")
    )
    if EXAMPLES_DIR
    else []
)


@needs_examples
@pytest.mark.parametrize("path", [example(p) for p in EXAMPLES])
def test_every_mathspec_example_builds_and_solves(path: Path) -> None:
    """Every whole mathspec example builds and solves on synthetic data, bar the ones :data:`REFUSED` names, which are refused."""
    program = lower(path)
    m = solved(path, synthetic_sources(path), store=False)
    assert set(m.variables) == set(program.variables)
    assert m.termination_condition in ("optimal", "infeasible")


UNIT = pd.Index(["u1", "u2"], name="unit")
PORT = pd.Index(["p1", "p2"], name="port")
BUSES = pd.Index(["b1", "b2"], name="bus")
PERIOD = pd.Index([0, 1, 2], name="period")
CONNECTION = pd.DataFrame(
    {"unit": ["u1", "u1", "u2"], "port": ["p1", "p2", "p1"], "bus": ["b1", "b2", "b2"]}
)
ACTIVE = pd.DataFrame(
    {"unit": ["u1", "u1", "u1", "u2", "u2"], "period": [0, 1, 2, 1, 2]}
)
CAPACITY = xr.DataArray([4.0, 3.0], coords=[UNIT])
RAMP = xr.DataArray([3.0, 3.0], coords=[UNIT])
LOAD = xr.DataArray([[1.0, 2.0, 2.0], [1.0, 1.0, 2.0]], coords=[BUSES, PERIOD])
HALF = pd.DataFrame({"unit": "u1", "port": "p2", "period": PERIOD, "efficiency": 0.5})


def _flags(rows: pd.DataFrame, *coords: pd.Index) -> xr.DataArray:
    """True at the combinations *rows* lists, false elsewhere on *coords*."""
    names = [c.name for c in coords]
    listed = pd.MultiIndex.from_frame(rows[names])
    full = pd.MultiIndex.from_product(coords)
    return xr.DataArray(
        full.isin(listed).reshape([len(c) for c in coords]), coords=coords
    )


def _plain_sparse() -> Model:
    """``sparse.yaml`` written by hand in linopy."""
    m = Model()
    linked = _flags(CONNECTION, UNIT, PORT)
    output = m.add_variables(
        0, coords=[UNIT, PERIOD], name="output", mask=_flags(ACTIVE, UNIT, PERIOD)
    )
    flow = m.add_variables(0, coords=[UNIT, PORT, PERIOD], name="flow", mask=linked)
    m.add_constraints(flow <= CAPACITY, name="port_limit")
    m.add_constraints(flow.sum("port") == output, name="split")
    m.add_constraints(output - output.shift(period=1) <= RAMP, name="ramp_up")
    feeds = xr.concat(
        [_flags(CONNECTION[CONNECTION.bus == b], UNIT, PORT) for b in BUSES], BUSES
    )
    efficiency = xr.where(
        (flow.coords["unit"] == "u1") & (flow.coords["port"] == "p2"), 0.5, 1.0
    )
    delivered = (feeds * efficiency * flow).sum(["unit", "port"])
    m.add_constraints(delivered >= LOAD, name="balance")
    m.add_objective(output.sum())
    return m


@needs_examples
def test_the_sparse_example_solves_to_its_plain_linopy_model() -> None:
    data = {
        "unit": UNIT,
        "port": PORT,
        "bus": BUSES,
        "period": PERIOD,
        "connection": CONNECTION[["unit", "port"]],
        "connection.bus": CONNECTION,
        "active": ACTIVE,
        "efficiency": HALF,
        "capacity": CAPACITY,
        "ramp": RAMP,
        "load": LOAD,
    }
    m = solved(Path(EXAMPLES_DIR or "", "sparse.yaml"), data)
    plain = _plain_sparse()
    plain.solve(solver_name="highs", output_flag=False)
    assert m.objective.value == pytest.approx(plain.objective.value) == 8.0
    xr.testing.assert_allclose(m.solution["output"], plain.solution["output"].T)


def maintenance_spec() -> dict[str, Any]:
    """``pypsa/generator_maintenance.yaml`` with what it reads under ``given:`` declared, its build cap ``missing: absent`` as ``pypsa/generator.yaml`` declares it, and an objective."""
    raw = yaml.safe_load(
        Path(EXAMPLES_DIR or "", "pypsa/generator_maintenance.yaml").read_text()
    )
    given = raw.pop("given")
    raw["parameters"].update(given["parameters"])
    raw["parameters"]["Generator_p_nom_max"]["missing"] = "absent"
    bounded = {"bounds": {"lower": 0, "upper": 10}}
    raw["variables"].update(
        {k: {**v, **bounded} for k, v in given["variables"].items()}
    )
    committed = {"condition": "Generator_committable AND Generator_active"}
    raw["conditions"]["Generator_committed"] = committed
    raw["objective"] = {
        "sense": "minimize",
        "expression": "sum(Generator_maintenance_capacity)",
    }
    return raw


def maintenance_data() -> dict[str, Any]:
    """One maintainable generator ``g1`` beside one that is not, an event of two snapshots due."""
    snapshot = pd.date_range("2030-01-01", periods=4, freq="h", name="snapshot")
    generator = pd.Index(["g1", "g2"], name="generator")
    scenario = pd.Index(["s"], name="scenario")
    starts = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3), (3, 3)]
    cover = pd.DataFrame(
        {
            "scenario": "s",
            "generator": "g1",
            "start": snapshot[[a for a, _ in starts]],
            "snapshot": snapshot[[b for _, b in starts]],
        }
    )
    by_generator = {
        "Generator_maintainable": [True, False],
        "Generator_p_nom_extendable": [True, False],
        "Generator_committable": [False, False],
        "Generator_p_nom_mod": [0.0, 0.0],
    }
    over_scenario = {
        "Generator_maintenance_pu": 1.0,
        "Generator_maintenance_events": 1,
        "Generator_maintenance_duration": 2.0,
        "Generator_modules_installed": 0.0,
        "Generator_p_nom_min": 1.0,
        "Generator_p_nom_max": 5.0,
    }
    blocked = xr.DataArray(
        [[[False, False, False, True]] * 2], coords=[scenario, generator, snapshot]
    )
    return {
        "scenario": scenario,
        "snapshot": snapshot,
        "generator": generator,
        "Generator_maintenance_cover": cover,
        **{k: xr.DataArray(v, coords=[generator]) for k, v in by_generator.items()},
        **{
            k: xr.DataArray([[v] * 2], coords=[scenario, generator])
            for k, v in over_scenario.items()
        },
        "Generator_maintenance_start_blocked": blocked,
        "Generator_active": xr.DataArray(
            np.ones((4, 2), bool), coords=[snapshot, generator]
        ),
        "snapshot_weightings_generators": xr.DataArray(np.ones(4), coords=[snapshot]),
    }


@needs_examples
def test_the_generator_maintenance_example_takes_one_event_off_its_build() -> None:
    spec = maintenance_spec()
    built = Model.from_spec(spec, maintenance_data(), store=True)
    assert_model_equal(Model.from_spec(spec, built.parameters, store=True), built)
    m = solved(spec, maintenance_data())
    assert m.objective.value == pytest.approx(2.0), (
        "two snapshots in maintenance, the floor of 1 off each"
    )
    maintained = m.solution["Generator_maintenance"].sel(scenario="s", generator="g1")
    assert maintained.values.tolist() in ([1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1])


def test_the_dispatch_example_solves_and_its_expressions_fold() -> None:
    m = solved(yaml_dict(), DISPATCH_DATA)
    assert m.objective.value == pytest.approx(2500.0)
    xr.testing.assert_allclose(m.solution["p"], DISPATCH_P.T)
    folded = evaluate(yaml_dict(), m)
    assert list(folded) == ["spend", "usage"]
    xr.testing.assert_allclose(
        folded["spend"], (DISPATCH_P * [0.0, 50.0]).sum("generator").rename("spend")
    )
    xr.testing.assert_allclose(
        folded["usage"], (DISPATCH_P / [100.0, 200.0]).T.rename("usage")
    )
    assert set(m.parameters.data_vars) == set(lower(yaml_dict()).parameters)
    assert m.parameters.indexes["generator"].equals(GENERATOR)


# ---------------------------------------------------------------------------
# absence: a missing row by position
# ---------------------------------------------------------------------------

T = pd.Index([0, 1, 2], name="t")
SPARSE_SPEC: dict[str, Any] = {
    "dimensions": {"t": {"dtype": "int", "ordered": True}},
    "parameters": {"c": {"dims": ["t"]}, "w": {"dims": ["t"]}},
    "variables": {"x": {"dims": ["t"], "bounds": {"lower": 0, "upper": 10}}},
    "constraints": {"cap": {"dims": ["t"], "expression": "w * x <= c"}},
    "objective": {"sense": "maximize", "expression": "sum(x, over=t)"},
}
FULL_W = xr.DataArray([1.0, 1.0, 1.0], coords=[T])
FULL_C = xr.DataArray([0.0, 4.0, 5.0], coords=[T])
HOLE_AT_0 = xr.DataArray([4.0, 5.0], coords=[T[1:]])
W_HOLE_AT_0 = xr.DataArray([1.0, 1.0], coords=[T[1:]])


C_HOLE_AT_2 = FULL_C[:2]
LATER = {"dims": ["t"], "where": "t > 0"}
X_LATER = {**LATER, "bounds": {"lower": 0, "upper": 10}}
CAP_LATER = with_(
    SPARSE_SPEC, constraints={"cap": {**LATER, "expression": "w * x <= c"}}
)
SHIFTED = with_(
    SPARSE_SPEC,
    constraints={
        "cap": {**LATER, "expression": "x <= shift(c, along=t, offset=1, edge=0)"}
    },
)
BOUND_LATER = with_(
    CAP_LATER,
    variables={"x": {**LATER, "bounds": {"lower": 0, "upper": "c"}}},
)
OBJECTIVE_READS_W = with_(
    CAP_LATER, objective={"sense": "maximize", "expression": "sum(w * x, over=t)"}
)
BESIDE_A_VACATED_SHIFT = with_(
    SPARSE_SPEC,
    constraints={
        "cap": {
            "dims": ["t"],
            "expression": "w * x + shift(x, along=t, offset=1) <= c",
        }
    },
)
NAMED_WX = with_(
    SPARSE_SPEC,
    variables={"x": X_LATER},
    constraints={"cap": {**LATER, "expression": "wx <= c"}},
    expressions={"wx": "w * x"},
)


def windowed(where: str) -> dict[str, Any]:
    cap = {
        "dims": ["t"],
        "where": where,
        "expression": "x <= sum_back(c, along=t, window=2)",
    }
    return with_(SPARSE_SPEC, constraints={"cap": cap})


def in_region(when: str) -> dict[str, Any]:
    region = {
        "dims": ["t"],
        "cases": {"on": {"when": when, "expression": "c"}},
        "otherwise": 0,
    }
    return with_(CAP_LATER, expressions={"region": region})


@pytest.mark.parametrize(
    ("spec", "data", "match"),
    [
        pytest.param(
            SPARSE_SPEC,
            {"w": W_HOLE_AT_0, "c": FULL_C},
            "constraint 'cap' reads parameter 'w' at t=0",
            id="coefficient",
        ),
        pytest.param(
            SPARSE_SPEC,
            {"w": FULL_W, "c": HOLE_AT_0},
            "constraint 'cap' reads parameter 'c' at t=0",
            id="constant-side",
        ),
        pytest.param(
            SHIFTED,
            {"w": FULL_W, "c": HOLE_AT_0},
            "constraint 'cap' reads parameter 'c' at t=0",
            id="shifted-onto-a-live-row",
        ),
        pytest.param(
            OBJECTIVE_READS_W,
            {"w": W_HOLE_AT_0, "c": FULL_C},
            "the objective reads parameter 'w' at t=0",
            id="objective",
        ),
        pytest.param(
            windowed("t > 0"),
            {"w": FULL_W, "c": HOLE_AT_0},
            "constraint 'cap' reads parameter 'c' at t=0",
            id="window",
        ),
        pytest.param(
            in_region("t >= 0"),
            {"w": FULL_W, "c": FULL_C[1:]},
            "expression 'region' reads parameter 'c' at t=0",
            id="cases-region",
        ),
    ],
)
def test_a_refused_row_a_live_row_reads_is_refused(
    spec: dict[str, Any], data: dict[str, Any], match: str
) -> None:
    with pytest.raises(SpecDataError, match=rf"{match}, where it has no row"):
        Model.from_spec(spec, {"t": T, **data})


@pytest.mark.parametrize(
    ("spec", "data", "name", "hole"),
    [
        pytest.param(
            CAP_LATER, {"w": W_HOLE_AT_0, "c": HOLE_AT_0}, "w", 0, id="masked-row"
        ),
        pytest.param(
            SHIFTED, {"w": FULL_W, "c": C_HOLE_AT_2}, "c", 2, id="shifted-past-the-end"
        ),
        pytest.param(
            BOUND_LATER, {"w": FULL_W, "c": HOLE_AT_0}, "c", 0, id="masked-bound"
        ),
        pytest.param(
            BESIDE_A_VACATED_SHIFT,
            {"w": W_HOLE_AT_0, "c": FULL_C},
            "w",
            0,
            id="beside-a-vacated-shift",
        ),
        pytest.param(
            with_(OBJECTIVE_READS_W, variables={"x": X_LATER}),
            {"w": W_HOLE_AT_0, "c": FULL_C},
            "w",
            0,
            id="objective-over-a-masked-variable",
        ),
        pytest.param(
            NAMED_WX,
            {"w": W_HOLE_AT_0, "c": FULL_C},
            "w",
            0,
            id="named-expression-over-a-masked-variable",
        ),
        pytest.param(
            with_(
                SPARSE_SPEC,
                parameters={"p": {"dims": ["t"], "missing": "absent"}},
                constraints={"cap": {"dims": ["t"], "expression": "w * p * x <= c"}},
            ),
            {"w": W_HOLE_AT_0, "p": W_HOLE_AT_0, "c": FULL_C},
            "w",
            0,
            id="beside-an-absent-row",
        ),
        pytest.param(
            windowed("t < 2"), {"w": FULL_W, "c": C_HOLE_AT_2}, "c", 2, id="window"
        ),
        pytest.param(
            in_region("t > 0"),
            {"w": FULL_W, "c": FULL_C[1:]},
            "c",
            0,
            id="cases-region",
        ),
    ],
)
def test_a_refused_row_no_live_row_reads_builds_and_stays_a_hole(
    spec: dict[str, Any], data: dict[str, Any], name: str, hole: int
) -> None:
    m = Model.from_spec(spec, {"t": T, **data}, store=True)
    assert m.parameters[name].isnull().values.tolist() == [t == hole for t in T]


def test_a_named_expression_reading_a_refused_row_is_refused_by_build_and_evaluate() -> (
    None
):
    data = {"t": T, "w": W_HOLE_AT_0, "c": FULL_C}
    m = Model.from_spec(CAP_LATER, data, store=True)
    spec = with_(CAP_LATER, expressions={"weighted": "w * c"})
    match = "expression 'weighted' reads parameter 'w' at t=0, where it has no row"
    with pytest.raises(SpecDataError, match=match):
        evaluate(spec, m, "weighted")
    with pytest.raises(SpecDataError, match=match):
        Model.from_spec(spec, data)
    assert m.parameters["w"].isnull().values.tolist() == [True, False, False]


GROUPS = pd.Index(["p", "q"], name="s")
ABSENT_SPEC: dict[str, Any] = {
    "dimensions": {"t": {"dtype": "int", "ordered": True}, "s": {"dtype": "str"}},
    "mappings": {"t": {"s": {"dim": "s"}}},
    "parameters": {
        "a": {"dims": ["t"], "missing": "absent"},
        "z": {"dims": ["s"], "missing": "absent"},
    },
    "variables": {"x": {"dims": ["t"], "bounds": {"lower": 0, "upper": 10}}},
    "objective": {"sense": "maximize", "expression": "sum(x)"},
}
ABSENT_DATA: dict[str, Any] = {
    **mapped(T, s=["p", "p", "q"]),
    "s": GROUPS,
    "a": xr.DataArray([2.0, 3.0], coords=[T[1:]]),
    "z": xr.DataArray([5.0], coords=[GROUPS[1:]]),
}


def absent_row(expression: str) -> dict[str, Any]:
    return with_(
        ABSENT_SPEC, constraints={"row": {"dims": ["t"], "expression": expression}}
    )


@pytest.mark.parametrize(
    ("expression", "kept"),
    [
        pytest.param("x + a <= 10", [1, 2], id="added"),
        pytest.param("a * x <= 4", [1, 2], id="multiplied"),
        pytest.param("x / a <= 1", [1, 2], id="divisor"),
        pytest.param("x <= a", [1, 2], id="constant-side"),
        pytest.param("x <= shift(a, along=t, offset=1, edge=0)", [0, 2], id="shift"),
        pytest.param("x <= at(z, by=t[s])", [2], id="at"),
    ],
)
def test_an_absent_row_masks_the_row_it_reaches(
    expression: str, kept: list[int]
) -> None:
    row = Model.from_spec(absent_row(expression), ABSENT_DATA).constraints["row"]
    assert T[(row.labels != -1).to_numpy()].tolist() == kept


def test_a_row_of_nothing_but_an_absent_window_is_refused_like_sum() -> None:
    spec = absent_row("sum_back(a * x, along=t, window=2) >= 4")
    with pytest.raises(SpecDataError, match="1 row.*do not hold.*at t=0.*0 >= 4"):
        Model.from_spec(spec, ABSENT_DATA)


def test_a_row_of_nothing_but_an_absent_window_is_kept_where_it_holds() -> None:
    spec = absent_row("sum_back(a * x, along=t, window=2) <= 4")
    row = Model.from_spec(spec, ABSENT_DATA).constraints["row"]
    assert (row.labels != -1).values.tolist() == [True, True, True]
    assert row.lhs.has_terms.values.tolist() == [False, True, True]


def test_an_absent_summand_is_dropped() -> None:
    spec = with_(
        ABSENT_SPEC,
        constraints={"row": {"dims": [], "expression": "sum(a * x, over=t) <= 4"}},
    )
    m = solved(spec, ABSENT_DATA)
    assert m.objective.value == pytest.approx(12.0)


def test_an_absent_bound_leaves_its_side_open() -> None:
    spec = with_(
        ABSENT_SPEC,
        variables={"x": {"dims": ["t"], "bounds": {"lower": 0, "upper": "a"}}},
    )
    upper = Model.from_spec(spec, ABSENT_DATA).variables["x"].upper
    assert upper.values.tolist() == [np.inf, 2.0, 3.0]


def test_a_masked_variable_bound_needs_no_row_where_it_is_masked() -> None:
    spec = with_(
        SPARSE_SPEC,
        parameters={
            "c": {"dims": ["t"], "missing": "absent"},
            "live": {"dims": ["t"], "dtype": "bool", "missing": "absent"},
        },
        variables={
            "x": {
                "dims": ["t"],
                "where": "live",
                "bounds": {"lower": 0, "upper": "c"},
            }
        },
        constraints={
            "cap": {"dims": ["t"], "where": "live", "expression": "w * x <= c"}
        },
    )
    live = xr.DataArray([True, True], coords=[T[1:]])
    m = Model.from_spec(spec, {"t": T, "w": FULL_W, "c": HOLE_AT_0, "live": live})
    assert int(m.variables["x"].labels.count()) == 3
    assert int((m.variables["x"].labels != -1).sum()) == 2


WHERE_MASKS = with_(
    SPARSE_SPEC,
    parameters={"c": {"dims": ["t"]}, "w": {"dims": ["t"], "missing": "absent"}},
    constraints={"cap": {**SPARSE_SPEC["constraints"]["cap"], "where": "w"}},
)


@pytest.mark.parametrize(
    ("spec", "data", "objective"),
    [
        pytest.param(SPARSE_SPEC, {"w": FULL_W, "c": FULL_C}, 9.0, id="fully-covered"),
        pytest.param(
            WHERE_MASKS,
            {"w": W_HOLE_AT_0, "c": FULL_C},
            19.0,
            id="a-where-masks-a-coefficient-hole",
        ),
        pytest.param(
            with_(
                SPARSE_SPEC,
                parameters={
                    "c": {"dims": ["t"], "missing": "absent"},
                    "w": {"dims": ["t"]},
                },
                constraints={
                    "cap": {**SPARSE_SPEC["constraints"]["cap"], "where": "c"}
                },
            ),
            {"w": FULL_W, "c": HOLE_AT_0},
            19.0,
            id="a-where-masks-a-constant-side-hole",
        ),
    ],
)
def test_a_covered_or_masked_row_builds(
    spec: dict[str, Any], data: dict[str, Any], objective: float
) -> None:
    m = solved(spec, {"t": T, **data})
    assert m.objective.value == pytest.approx(objective)


F = pd.Index(["a", "b"], name="f")
ENVELOPE_SPEC: dict[str, Any] = {
    "dimensions": {"f": {"dtype": "str"}},
    "parameters": {
        "gate": {"dims": ["f"], "dtype": "bool", "missing": "absent"},
        "relmax": {"dims": ["f"]},
    },
    "variables": {
        "x": {"dims": ["f"], "bounds": {"lower": 0, "upper": 100}},
        "size": {
            "dims": ["f"],
            "where": "gate",
            "bounds": {"lower": 0, "upper": 50},
        },
    },
    "constraints": {
        "envelope": {"dims": ["f"], "expression": "x - relmax * size <= 0"}
    },
    "objective": {"sense": "maximize", "expression": "sum(x, over=f)"},
}
ENVELOPE_DATA: dict[str, Any] = {
    "f": F,
    "gate": xr.DataArray([True], coords=[F[:1]]),
    "relmax": xr.DataArray([0.5, 0.5], coords=[F]),
}
DEFINED_SPEC = with_(
    ENVELOPE_SPEC,
    constraints={
        "envelope": {
            "dims": ["f"],
            "where": "size",
            "expression": "x - relmax * size <= 0",
        },
        "pinned": {"dims": ["f"], "where": "NOT size", "expression": "x <= 0"},
    },
)


def sized(missing: Any, expression: str) -> dict[str, Any]:
    """:data:`ENVELOPE_SPEC` with a row over ``size`` alone, which the data empties at ``f='b'``."""
    spec = with_(
        ENVELOPE_SPEC,
        variables={"size": {**ENVELOPE_SPEC["variables"]["size"], "missing": missing}},
    )
    spec["constraints"] = {"sized": {"dims": ["f"], "expression": expression}}
    return spec


def test_a_bare_variable_in_a_where_asks_whether_it_exists() -> None:
    m = solved(DEFINED_SPEC, ENVELOPE_DATA)
    x = m.solution["x"]
    assert float(x.sel(f="a")) == pytest.approx(25.0)
    assert float(x.sel(f="b")) == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("spec", "name"),
    [
        pytest.param(ENVELOPE_SPEC, "envelope", id="an-absent-term"),
        pytest.param(
            sized("absent", "size <= relmax"), "sized", id="an-absent-variable"
        ),
    ],
)
def test_absence_takes_the_row_with_it(spec: dict[str, Any], name: str) -> None:
    m = Model.from_spec(spec, ENVELOPE_DATA)
    assert int(m.constraints[name].labels.sel(f="b")) == -1


def ramp(expression: str, where: str | None = None) -> dict[str, Any]:
    """One row per ``s`` reading ``p`` and ``q``, as the holes section of the spec-data docs writes it."""
    row: dict[str, Any] = {"dims": ["s"], "expression": expression}
    return {
        "dimensions": {"s": {"dtype": "int", "ordered": True}},
        "variables": {
            v: {"dims": ["s"], "bounds": {"lower": 0, "upper": 1}} for v in "pq"
        },
        "constraints": {"ramp": row if where is None else {**row, "where": where}},
        "objective": {"sense": "minimize", "expression": "sum(p, over=s)"},
    }


S = {"s": pd.Index([0, 1, 2, 3], name="s")}


@pytest.mark.parametrize(
    ("expression", "where", "dropped"),
    [
        pytest.param("p <= shift(p, along=s, offset=1)", None, [0], id="shift"),
        pytest.param("p <= shift(p, along=s, offset=2)", None, [0, 1], id="offset-2"),
        pytest.param(
            "p + q <= shift(p, along=s, offset=1)", None, [0], id="beside-a-term"
        ),
        pytest.param(
            "p <= shift(p, along=s, offset=1)", "position(s) > 0", [0], id="where"
        ),
        pytest.param("p <= shift(p, along=s, offset=1, edge=0)", None, [], id="edge"),
        pytest.param(
            "p <= shift(p, along=s, offset=1, edge='wrap')", None, [], id="wrap"
        ),
        pytest.param(
            "p <= sum(shift(q, along=s, offset=1), over=s)", None, [], id="in-a-sum"
        ),
        pytest.param("sum_back(p, along=s, window=3) <= q", None, [], id="sum-back"),
    ],
)
def test_the_rows_an_operator_vacates_are_dropped_as_documented(
    expression: str, where: str | None, dropped: list[int]
) -> None:
    """The cases ``doc/spec-data.rst`` lists under holes that operators create."""
    labels = Model.from_spec(ramp(expression, where), S).constraints["ramp"].labels
    assert labels.s[labels == -1].values.tolist() == dropped


def test_an_edge_value_stands_in_for_the_vacated_row() -> None:
    m = Model.from_spec(ramp("p <= shift(p, along=s, offset=1, edge=0)"), S)
    first = m.constraints["ramp"].sel(s=0)
    assert (first.vars == m.variables["p"].labels.sel(s=0)).any()
    assert float(first.rhs) == 0.0


@pytest.mark.parametrize(
    ("missing", "expression", "reads"),
    [
        (0, "size >= relmax", "0 >= 0.5"),
        (0, "relmax <= size", "0 >= 0.5"),
        (5, "size <= relmax", "5 <= 0.5"),
        (0, "size == relmax", "0 == 0.5"),
    ],
)
def test_a_row_the_data_empties_of_variables_is_refused_where_it_does_not_hold(
    missing: float, expression: str, reads: str
) -> None:
    """A missing value leaves a constant row standing, which makes the model infeasible."""
    with pytest.raises(
        SpecDataError,
        match=rf"(?s)constraint 'sized': 1 row.*at f='b', which reads {reads}",
    ):
        Model.from_spec(sized(missing, expression), ENVELOPE_DATA)


def quotient(expression: str, where: str | None = None) -> dict[str, Any]:
    """A row over ``t`` reading the data ``a`` and ``b``, which :data:`ZERO_AT_0` holds at 0 on ``t=0``."""
    row: dict[str, Any] = {"dims": ["t"], "expression": expression}
    return {
        "dimensions": {"t": {"dtype": "int", "ordered": True}},
        "parameters": {"a": {"dims": ["t"]}, "b": {"dims": ["t"]}},
        "variables": {"x": {"dims": ["t"], "bounds": {"lower": 0, "upper": 10}}},
        "constraints": {"row": row if where is None else {**row, "where": where}},
        "objective": {"sense": "minimize", "expression": "sum(x, over=t)"},
    }


ZERO_AT_0 = {"t": T, "a": xr.DataArray([0.0, 1.0, 1.0], coords=[T]), "b": FULL_C}
HUGE_AT_0 = {"t": T, "a": xr.DataArray([1e308, 1.0, 1.0], coords=[T]), "b": FULL_C}
PEAK_AT_0 = {"t": T, "a": xr.DataArray([2.0, 1.0, 1.0], coords=[T]), "b": FULL_C}


SHIFTED_TERM = "shift(a, along=t, offset=1, edge=0)"


@pytest.mark.parametrize(
    ("expression", "data", "at"),
    [
        pytest.param("x + a / b >= 1", ZERO_AT_0, "t=0", id="added"),
        pytest.param("x * (a / b) >= 1", ZERO_AT_0, "t=0", id="coefficient-right"),
        pytest.param("a / b * x >= 1", ZERO_AT_0, "t=0", id="coefficient-left"),
        pytest.param("x + (a + a) >= 1", HUGE_AT_0, "t=0", id="overflow"),
        pytest.param("x + a + a >= 1", HUGE_AT_0, "t=0", id="beside-a-term"),
        pytest.param("a - x + a >= 1", HUGE_AT_0, "t=0", id="across-a-term"),
        pytest.param("x + a >= -a", HUGE_AT_0, "t=0", id="across-sides"),
        pytest.param("(x + a) * 2 >= 1", HUGE_AT_0, "t=0", id="scaled-term"),
        pytest.param("2 * (x + a) >= 1", HUGE_AT_0, "t=0", id="scaled-left"),
        pytest.param("(x + a) / 0.5 >= 1", HUGE_AT_0, "t=0", id="divided-term"),
        pytest.param("(x + 1) / a >= 1", ZERO_AT_0, "t=0", id="term-over-zero"),
        pytest.param(
            "x + sum(a, over=t) + sum(a, over=t) >= 1",
            HUGE_AT_0,
            "t=0",
            id="sums-beside-a-term",
        ),
        pytest.param(
            f"x + {SHIFTED_TERM} + {SHIFTED_TERM} >= 1",
            HUGE_AT_0,
            "t=1",
            id="shifts-beside-a-term",
        ),
    ],
)
@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_arithmetic_that_makes_data_non_finite_is_refused(
    expression: str, data: dict[str, Any], at: str, build: Callable[..., Model]
) -> None:
    with pytest.raises(SpecDataError, match=rf"constraint 'row'.*not finite at {at}"):
        build(quotient(expression), data)


def test_arithmetic_is_not_refused_on_a_row_masked_out() -> None:
    m = Model.from_spec(quotient("x + a / b >= 1", where="b > 0"), ZERO_AT_0)
    assert int(m.constraints["row"].labels.sel(t=0)) == -1


def guarded(row: str, cases: dict[str, Any], otherwise: Any) -> dict[str, Any]:
    """:func:`quotient` with a row reading the named expression ``used``, defined by *cases*."""
    used = {"dims": ["t"], "cases": cases, "otherwise": otherwise}
    return with_(quotient(row), expressions={"used": used})


UNRATED = {"unrated": {"when": "a > 1", "expression": 1}}
RATED = {"rated": {"when": "a <= 1", "expression": "a / b"}}


@pytest.mark.parametrize(
    ("cases", "otherwise"),
    [
        pytest.param(UNRATED, "a / b", id="otherwise"),
        pytest.param(RATED, 1, id="case"),
    ],
)
def test_a_case_value_is_not_refused_where_another_case_applies(
    cases: dict[str, Any], otherwise: Any
) -> None:
    """``a / b`` is 2 / 0 on ``t=0``, which a case claims: a value is read only within its region (#1148)."""
    spec = guarded("x <= used", cases, otherwise)
    m = Model.from_spec(spec, PEAK_AT_0)
    row = m.constraints["row"]
    assert row.rhs.values.tolist() == [1.0, 0.25, 0.2]
    assert row.coeffs.squeeze().values.tolist() == [1.0, 1.0, 1.0]
    folded = evaluate(spec, m, "used", sources=PEAK_AT_0)["used"]
    assert folded.values.tolist() == [1.0, 0.25, 0.2]


def test_a_case_term_is_not_refused_where_another_case_applies() -> None:
    spec = guarded(
        "used <= 3", {"unrated": {"when": "a > 1", "expression": "x"}}, "a / b * x"
    )
    row = Model.from_spec(spec, PEAK_AT_0).constraints["row"]
    coeffs = row.coeffs.where(row.vars != -1).sum(TERM_DIM)
    assert coeffs.values.tolist() == [1.0, 0.25, 0.2]
    assert row.rhs.values.tolist() == [3.0, 3.0, 3.0]


SHIFTED_RATIO = "shift(a / b, along=t, offset=1, edge=0)"


@pytest.mark.parametrize(
    ("cases", "otherwise"),
    [
        pytest.param({"high": {"when": "b > 4", "expression": 1}}, "a / b", id="own"),
        pytest.param(
            {"pos": {"when": "b > 0", "expression": SHIFTED_RATIO}}, 0, id="shift"
        ),
        pytest.param(UNRATED, SHIFTED_RATIO, id="otherwise-shift"),
        pytest.param(
            UNRATED, "sum_back(a / b, along=t, window=2)", id="otherwise-window"
        ),
    ],
)
def test_a_case_value_is_refused_where_it_is_read(
    cases: dict[str, Any], otherwise: Any
) -> None:
    """``a / b`` is 2 / 0 on ``t=0``, read there by the case that applies, or from ``t=1`` by a shift or window."""
    spec = guarded("x <= used", cases, otherwise)
    with pytest.raises(SpecDataError, match=r"constraint 'row'.*not finite at t=0"):
        Model.from_spec(spec, PEAK_AT_0)


@pytest.mark.parametrize(
    ("row", "dims", "case", "rhs"),
    [
        pytest.param(
            "x <= used",
            ["t"],
            "sum_back(b, along=t, window=5)",
            [0.0, 4.0, 5.0],
            id="unread",
        ),
        pytest.param(
            "x <= sum(used, over=s)", ["t", "s"], "y", [0.0, 8.0, 10.0], id="zero"
        ),
    ],
)
@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_a_case_that_applies_nowhere_is_not_evaluated(
    row: str, dims: list[str], case: str, rhs: list[float], build: Callable[..., Model]
) -> None:
    """No ``b`` is negative, so a window wider than ``t`` is never read, and the case is zero over its dimensions."""
    spec = with_(
        quotient(row),
        dimensions={"s": {"dtype": "str"}},
        variables={"y": {"dims": ["s"], "bounds": {"lower": 0, "upper": 1}}},
        expressions={
            "used": {
                "dims": dims,
                "cases": {"neg": {"when": "b < 0", "expression": case}},
                "otherwise": "b",
            }
        },
    )
    built = build(spec, {**PEAK_AT_0, "s": GROUPS}).constraints["row"]
    assert built.rhs.values.tolist() == rhs


def test_a_case_value_over_an_empty_dimension_is_read_within_its_region() -> None:
    """A sum over a dimension without a coordinate builds no term but reads its data, a case's value within its region."""
    spec = with_(
        quotient("x <= sum(used, over=s)"),
        dimensions={"s": {"dtype": "int"}},
        variables={"y": {"dims": ["s"], "bounds": {"lower": 0, "upper": 1}}},
        expressions={
            "used": {
                "dims": ["t", "s"],
                "cases": {"unrated": {"when": "a > 1", "expression": "y"}},
                "otherwise": "a / b * y",
            }
        },
    )
    data = {**PEAK_AT_0, "s": pd.Index([], dtype=int, name="s")}
    row = Model.from_spec(spec, data).constraints["row"]
    assert row.rhs.values.tolist() == [0.0, 0.0, 0.0]


GATED_ON = {
    "variables": {
        "on": {
            "dims": ["t"],
            "where": "a < 2",
            "missing": 0,
            "bounds": {"lower": 0, "upper": 1},
        }
    }
}


@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_an_infinity_times_a_term_absent_there_is_not_refused_on_a_row_masked_out(
    build: Callable[..., Model],
) -> None:
    """``a / b * on`` reads inf * 0 at t=0, a NaN core linopy refuses though no row is built there."""
    spec = with_(quotient("x <= a / b * on", where="a < 2"), **GATED_ON)
    m = build(spec, PEAK_AT_0)
    assert m.constraints["row"].labels.values.tolist()[0] == -1, (
        "the row at t=0 is masked out"
    )


def test_an_infinity_times_a_term_absent_there_is_refused_on_a_built_row() -> None:
    spec = with_(quotient("x <= a / b * on"), **GATED_ON)
    with pytest.raises(SpecDataError, match="divide of 'a', 'b' is not finite at t=0"):
        Model.from_spec(spec, PEAK_AT_0)


def divided(divisor: str, where: str | None = None) -> dict[str, Any]:
    """:func:`quotient` with the row ``y + x / divisor <= 1``."""
    y = {"y": {"dims": ["t"], "bounds": {"lower": 0, "upper": 10}}}
    return with_(quotient(f"y + x / {divisor} <= 1", where), variables=y)


@pytest.mark.parametrize(
    ("divisor", "coeffs"),
    [
        pytest.param("b", [0.25, 0.2], id="zero"),
        pytest.param("(a / b)", [4.0, 5.0], id="infinite"),
    ],
)
@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_a_term_divided_by_data_is_not_refused_on_a_row_masked_out(
    divisor: str, coeffs: list[float], build: Callable[..., Model]
) -> None:
    """
    The divisor is 0 or inf at t=0, which ``b != 0`` masks out. The division
    ran over the full grid, so ``x / 0`` made a NaN core linopy refused.
    """
    m = build(divided(divisor, where="b != 0"), PEAK_AT_0)
    row = m.constraints["row"]
    of_x = row.vars.isin(m.variables["x"].labels)
    assert row.labels.values.tolist() == [-1, 1, 2]
    assert row.coeffs.where(of_x).sum(TERM_DIM).values.tolist()[1:] == coeffs


@pytest.mark.parametrize("divisor", ["b", "(a / b)"], ids=["zero", "infinite"])
@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_a_term_divided_by_data_is_refused_on_a_built_row(
    divisor: str, build: Callable[..., Model]
) -> None:
    with pytest.raises(ValueError, match="NaN|not finite"):
        build(divided(divisor), PEAK_AT_0)


def test_arithmetic_masked_out_for_one_row_is_refused_for_the_next_reading_it() -> None:
    masked = quotient("x + a / b >= 1", where="b > 0")
    spec = with_(
        masked, constraints={"open": {"dims": ["t"], "expression": "x + a / b >= 1"}}
    )
    with pytest.raises(SpecDataError, match=r"constraint 'open'.*not finite at t=0"):
        Model.from_spec(spec, ZERO_AT_0)


SUCC = {"mappings": {"t": {"u": {"dim": "t"}}}}
SUCC_DATA = {**ZERO_AT_0, **mapped(T, u=[1, 0, 1])}


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param("x <= shift(a / b, along=t, offset=1, edge=0)", id="shift"),
        pytest.param("x <= sum_back(a / b, along=t, window=2)", id="window"),
        pytest.param("x <= at(a / b, by=t[u])", id="lookup"),
        pytest.param("x <= sum(a / b, over=t)", id="sum"),
        pytest.param("shift(a / b * x, along=t, offset=1, edge=0) <= 1", id="term"),
    ],
)
def test_a_where_does_not_guard_what_a_row_reads_at_another_coordinate(
    expression: str,
) -> None:
    """``b > 0`` masks t=0 only, and row t=1 reads ``a / b`` at t=0."""
    spec = with_(quotient(expression, where="b > 0"), **SUCC)
    with pytest.raises(SpecDataError, match="divide of 'a', 'b' is not finite at t=0"):
        Model.from_spec(spec, SUCC_DATA)


@pytest.mark.parametrize(
    ("expression", "rhs"),
    [
        pytest.param("x <= shift(a, along=t, offset=1, edge=0) / b", [0.0, 0.2]),
        pytest.param("x <= a / b + shift(a, along=t, offset=1, edge=0)", [0.25, 1.2]),
        pytest.param("x <= sum(a, over=t) / b", [0.5, 0.4]),
    ],
    ids=["shift-then-divide", "beside-a-shift", "sum-then-divide"],
)
def test_a_where_guards_what_a_row_reads_at_its_own_coordinate(
    expression: str, rhs: list[float]
) -> None:
    m = Model.from_spec(quotient(expression, where="b > 0"), ZERO_AT_0)
    built = m.constraints["row"]
    assert built.labels.values.tolist()[0] == -1
    assert built.rhs.values.tolist()[1:] == pytest.approx(rhs)


@pytest.mark.parametrize(
    "when",
    [
        pytest.param("shift(a / b > 0.1, along=t, offset=1)", id="shift"),
        pytest.param("at(a / b > 0.1, by=t[u])", id="lookup"),
        pytest.param("count(a / b > 0.1, over=t) >= 1", id="count"),
    ],
)
def test_a_where_does_not_guard_what_a_condition_reads_at_another_coordinate(
    when: str,
) -> None:
    region = {"on": {"when": when, "expression": "a"}}
    spec = with_(
        quotient("x <= r", where="b > 0"),
        expressions={"r": {"dims": ["t"], "cases": region, "otherwise": 0}},
        **SUCC,
    )
    with pytest.raises(SpecDataError, match="divide of 'a', 'b' is not finite at t=0"):
        Model.from_spec(spec, SUCC_DATA)


def test_a_where_drops_every_guard_along_the_axis_a_reader_moves() -> None:
    """No kept row reads t=0, yet the shift along t is guarded nowhere on t."""
    spec = quotient("x <= shift(a / b, along=t, offset=1, edge=0)", where="t > 1")
    with pytest.raises(SpecDataError, match="divide of 'a', 'b' is not finite at t=0"):
        Model.from_spec(spec, ZERO_AT_0)


def test_a_where_does_not_guard_a_shift_summed_over_an_empty_dimension() -> None:
    expression = "x + sum(shift(a / b * y, along=t, offset=1, edge=0), over=e) <= 1"
    spec = with_(
        quotient(expression, where="b > 0"),
        dimensions={"e": {"dtype": "str"}},
        variables={"y": {"dims": ["t", "e"], "bounds": {"lower": 0, "upper": 1}}},
    )
    data = {**ZERO_AT_0, "e": pd.Index([], name="e", dtype=str)}
    with pytest.raises(SpecDataError, match="divide of 'a', 'b' is not finite at t=0"):
        Model.from_spec(spec, data)


@pytest.mark.parametrize(
    ("expression", "rhs"),
    [
        pytest.param(
            "x <= shift(a / b, along=t, offset=1, edge=0)", [0.0, 0.5, 0.5], id="shift"
        ),
        pytest.param("x <= at(a / b, by=lag[u])", [0.5, 0.5, 0.5], id="lookup"),
    ],
)
def test_a_where_guards_a_reader_along_the_axes_it_does_not_move(
    expression: str, rhs: list[float]
) -> None:
    """``b > 0`` masks s=p, where ``a / b`` is inf, and each reader moves along t only."""
    row = {"dims": ["t", "s"], "where": "b > 0", "expression": expression}
    spec = with_(
        quotient(""),
        dimensions={"s": {"dtype": "str"}, "lag": {"over": ["t", "s"]}},
        mappings={"lag": {"u": {"dim": "t"}}},
        parameters={"a": {"dims": ["t", "s"]}, "b": {"dims": ["t", "s"]}},
        variables={"x": {"dims": ["t", "s"], "bounds": {"lower": 0, "upper": 10}}},
        constraints={"row": row},
        objective={"sense": "minimize", "expression": "sum(x, over=[t, s])"},
    )
    lag = pd.DataFrame({"t": [0, 0, 1, 1, 2, 2], "s": ["p", "q"] * 3})
    data = {
        "t": T,
        "s": GROUPS,
        "lag": lag,
        "lag.u": lag.assign(u=[0, 0, 0, 0, 1, 1]),
        "a": xr.DataArray(np.ones((3, 2)), coords=[T, GROUPS]),
        "b": xr.DataArray([[0.0, 2.0]] * 3, coords=[T, GROUPS]),
    }
    built = Model.from_spec(spec, data).constraints["row"]
    assert built.rhs.sel(s="q").values.tolist() == rhs


@pytest.mark.parametrize(
    ("missing", "expression"),
    [(0, "size >= 0"), (5, "size >= 5"), (0, "size <= relmax")],
)
def test_a_row_the_data_empties_of_variables_is_kept_where_it_holds(
    missing: float, expression: str
) -> None:
    m = solved(sized(missing, expression), ENVELOPE_DATA)
    assert m.termination_condition == "optimal"
    sized_row = m.constraints["sized"]
    assert (sized_row.labels != -1).values.tolist() == [True, True]
    assert sized_row.lhs.has_terms.values.tolist() == [True, False]


def rounded(at_b: float) -> dict[str, Any]:
    """:data:`ENVELOPE_DATA` with ``relmax`` *at_b* at ``f='b'``, where :func:`sized` empties the row."""
    return {**ENVELOPE_DATA, "relmax": xr.DataArray([0.5, at_b], coords=[F])}


@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
@pytest.mark.parametrize(
    "expression", ["size == relmax", "size >= relmax", "size <= -relmax"]
)
def test_a_row_the_data_empties_of_variables_holds_within_a_rounding_error(
    expression: str, build: Callable[..., Model]
) -> None:
    sized_row = build(sized(0, expression), rounded(0.1 + 0.2 - 0.3))
    assert (sized_row.constraints["sized"].labels != -1).values.tolist() == [True, True]


def test_a_row_the_data_empties_of_variables_is_refused_beyond_a_rounding_error() -> (
    None
):
    with pytest.raises(
        SpecDataError, match=r"at f='b', which reads 0 == 1e-06.*cannot hold"
    ):
        Model.from_spec(sized(0, "size == relmax"), rounded(1e-6))


@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_a_row_a_masked_variable_leaves_is_absent_and_not_refused(
    build: Callable[..., Model],
) -> None:
    sized_row = build(sized("absent", "size >= 5"), ENVELOPE_DATA).constraints["sized"]
    assert (sized_row.labels != -1).values.tolist() == [True, False]


def test_a_coefficient_needs_no_row_where_its_variable_is_absent() -> None:
    spec = with_(
        DEFINED_SPEC,
        parameters={"relmax": {"dims": ["f"], "missing": "absent"}},
        expressions={"sized": "relmax * size"},
    )
    data = {**ENVELOPE_DATA, "relmax": xr.DataArray([0.5], coords=[F[:1]])}
    m = solved(spec, data)
    assert float(m.solution["x"].sel(f="a")) == pytest.approx(25.0)
    sized = evaluate(spec, m, "sized")["sized"]
    assert float(sized.sel(f="a")) == pytest.approx(25.0)


SCALAR_SWITCH: dict[str, Any] = {
    "dimensions": {"i": {"dtype": "int"}},
    "parameters": {"on": {"dims": [], "dtype": "bool"}},
    "variables": {
        "x": {"dims": ["i"], "bounds": {"lower": 1, "upper": 5}, "where": "on"},
        "y": {"dims": ["i"], "bounds": {"lower": 2, "upper": 5}},
    },
    "objective": {"sense": "minimize", "expression": "sum(x) + sum(y)"},
}


@pytest.mark.parametrize(("on", "objective"), [(True, 6.0), (False, 4.0)])
def test_a_scalar_where_gates_a_whole_variable(on: bool, objective: float) -> None:
    m = solved(SCALAR_SWITCH, {"i": [1, 2], "on": on})
    assert m.objective.value == pytest.approx(objective)


def test_a_fully_masked_constraint_adds_no_group_and_reads_a_nan_dual() -> None:
    spec = with_(
        SCALAR_SWITCH,
        constraints={
            "cap": {"dims": ["i"], "expression": "y <= 4", "where": "on"},
            "floor": {"dims": ["i"], "expression": "y >= 3"},
        },
        expressions={"price": "dual(cap)"},
    )
    m = solved(spec, {"i": [1, 2], "on": False})
    assert list(m.constraints) == ["floor"]
    assert evaluate(spec, m, "price")["price"].isnull().all()


@pytest.mark.parametrize("expression", ["x <= 4", "x <= 2 * x", "x + x <= x"])
def test_a_constraint_of_masked_variables_alone_adds_no_group(expression: str) -> None:
    spec = with_(
        SCALAR_SWITCH,
        constraints={"cap": {"dims": ["i"], "expression": expression}},
    )
    m = solved(spec, {"i": [1, 2], "on": False})
    assert list(m.constraints) == []
    assert m.objective.value == pytest.approx(4.0)


@pytest.mark.parametrize("expression", ["y <= 5", "5 >= y"], ids=["left", "flipped"])
def test_a_constraint_is_framed_in_the_name_order_of_its_dims(expression: str) -> None:
    spec = {
        "dimensions": {"t": {"dtype": "int"}, "g": {"dtype": "str"}},
        "variables": {"y": {"dims": ["t", "g"], "bounds": {"lower": 0}}},
        "constraints": {"k": {"dims": ["t", "g"], "expression": expression}},
    }
    m = Model.from_spec(spec, {"t": T, "g": ["a", "b"]})
    assert m.constraints["k"].labels.dims == ("g", "t")
    assert m.constraints["k"].lhs.coord_dims == ("g", "t")


@pytest.mark.parametrize("expression", ["x * z", "z * x"])
def test_a_quadratic_expression_is_framed_in_the_name_order_of_its_dims(
    expression: str,
) -> None:
    spec = {
        "dimensions": {"t": {"dtype": "int"}, "g": {"dtype": "str"}},
        "variables": {"x": {"dims": ["t"]}, "z": {"dims": ["g"]}},
        "expressions": {"k": {"dims": ["t", "g"], "expression": expression}},
    }
    k = Model.from_spec(spec, {"t": T, "g": ["a", "b"]}).expressions["k"]
    assert isinstance(k, linopy.QuadraticExpression)
    assert k.coord_dims == ("g", "t")
    assert k.data["vars"].dims[:2] == ("g", "t")


def without_members(row: str, build: Callable[..., Model] = Model.from_spec) -> Model:
    """:data:`SPARSE_SPEC` with a scalar row *row*, built with *build* over a ``t`` without members."""
    spec = with_(SPARSE_SPEC, constraints={"budget": {"dims": [], "expression": row}})
    empty = pd.Index([], name="t", dtype=int)
    none = xr.DataArray(np.array([], dtype=float), coords=[empty])
    return build(spec, {"t": empty, "w": none, "c": none})


@pytest.mark.parametrize("row", ["sum(x, over=t) >= 5", "sum(x, over=t) == 1"])
def test_a_summed_row_a_dimension_without_members_empties_is_refused_where_it_does_not_hold(
    row: str,
) -> None:
    with pytest.raises(
        SpecDataError, match="constraint 'budget'.*do not hold.*the only row"
    ):
        without_members(row)


@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
@pytest.mark.parametrize("row", ["sum(x, over=t) <= 0", "sum(x, over=t) == 0"])
def test_a_summed_row_a_dimension_without_members_empties_is_kept_where_it_holds(
    row: str, build: Callable[..., Model]
) -> None:
    budget = without_members(row, build).constraints["budget"]
    assert int(budget.labels) != -1
    assert not np.signbit(budget.rhs.values)
    assert not budget.lhs.has_terms


@pytest.mark.parametrize(("missing", "kept"), [("absent", False), (0, True)])
def test_a_missing_row_in_a_where_reads_the_way_missing_says(
    missing: Any, kept: bool
) -> None:
    spec = {
        "dimensions": {"f": {"dtype": "str"}},
        "parameters": {"amount": {"dims": ["f"], "dtype": "int", "missing": missing}},
        "variables": {
            "x": {
                "dims": ["f"],
                "where": "amount == 0",
                "bounds": {"lower": 0, "upper": 1},
            }
        },
        "objective": {"sense": "maximize", "expression": "sum(x)"},
    }
    m = Model.from_spec(
        spec, {"f": ["a", "b"], "amount": pd.DataFrame({"f": ["a"], "amount": [0]})}
    )
    assert (m.variables["x"].labels != -1).values.tolist() == [True, kept]


PER_LABEL: dict[str, Any] = {
    "dimensions": {
        "kind": {"dtype": "str", "one_of": ["Gen", "Load", "Store"]},
        "e": {"dtype": "str"},
    },
    "mappings": {"e": {"kind": {"dim": "kind", "missing": "absent"}}},
    "parameters": {
        "sign": {
            "dims": ["e"],
            "missing": {
                "by": "e[kind]",
                "fill": {"Load": -1, "Store": "absent"},
                "otherwise": "refused",
            },
        },
        "step": {
            "dims": ["e"],
            "dtype": "int",
            "missing": {"by": "e[kind]", "fill": {"Load": 2}, "otherwise": 0},
        },
    },
    "variables": {"x": {"dims": ["e"], "bounds": {"lower": 0, "upper": 1}}},
    "constraints": {"signed": {"dims": ["e"], "expression": "sign * x <= 1"}},
    "expressions": {"stepped": {"dims": ["e"], "expression": "step"}},
}
PER_LABEL_DATA: dict[str, Any] = {
    "kind": ["Gen", "Load", "Store"],
    **mapped(pd.Index(list("glsu"), name="e"), kind=["Gen", "Load", "Store", None]),
    "step": pd.DataFrame({"e": ["g"], "step": [5]}),
}


def signs(**rows: float) -> pd.DataFrame:
    return pd.DataFrame({"e": list(rows), "sign": list(rows.values())})


def test_a_missing_row_reads_the_fill_of_its_label() -> None:
    m = Model.from_spec(
        PER_LABEL, {**PER_LABEL_DATA, "sign": signs(g=2.0, u=3.0)}, store=True
    )
    signed = m.constraints["signed"]
    built = (signed.labels != -1).values.tolist()
    assert built == [True, True, False, True], "a Store row reads absent"
    coeffs = signed.lhs.coeffs.squeeze(TERM_DIM).values[built].tolist()
    assert coeffs == [2.0, -1.0, 3.0], "a Load row reads -1"
    step = evaluate(PER_LABEL, m, "stepped")["stepped"].values.tolist()
    assert step == [5, 2, 0, 0], "a Load row reads 2, any other 0"


@pytest.mark.parametrize(
    ("rows", "at"),
    [
        pytest.param({"g": 2.0}, "u", id="no-label-reads-otherwise"),
        pytest.param({"u": 3.0}, "g", id="unfilled-label-reads-otherwise"),
    ],
)
def test_a_missing_row_whose_label_reads_refused_is_refused(
    rows: dict[str, float], at: str
) -> None:
    match = rf"reads parameter 'sign' at e='{at}', where it has no row"
    with pytest.raises(SpecDataError, match=match):
        Model.from_spec(PER_LABEL, {**PER_LABEL_DATA, "sign": signs(**rows)})


def test_a_refused_row_beside_a_row_its_label_reads_absent_builds() -> None:
    spec = with_(
        PER_LABEL,
        parameters={"w": {"dims": ["e"]}},
        constraints={"signed": {"dims": ["e"], "expression": "w * sign * x <= 1"}},
    )
    w = pd.DataFrame({"e": ["g", "l", "u"], "w": [1.0, 1.0, 1.0]})
    data = {**PER_LABEL_DATA, "sign": signs(g=2.0, u=3.0), "w": w}
    built = Model.from_spec(spec, data).constraints["signed"].labels != -1
    assert built.values.tolist() == [True, True, False, True], "w has no row at s"


def test_a_shift_amount_reads_the_fill_of_its_label() -> None:
    spec = with_(
        PER_LABEL,
        dimensions={"t": {"dtype": "int", "ordered": True}},
        parameters={
            "lead": {
                "dims": ["e"],
                "dtype": "int",
                "missing": {"by": "e[kind]", "fill": {"Load": 1}},
            },
            "on": {"dims": ["e"], "dtype": "bool", "missing": False},
        },
        variables={
            "y": {"dims": ["e", "t"], "where": "on", "bounds": {"lower": 0, "upper": 1}}
        },
        constraints={
            "lagged": {
                "dims": ["e", "t"],
                "where": "on",
                "expression": "shift(y, along=t, offset=lead, edge=0) >= 0",
            }
        },
    )
    data = {
        **PER_LABEL_DATA,
        "t": [0, 1],
        "sign": signs(g=2.0, u=3.0),
        "lead": pd.DataFrame({"e": ["g"], "lead": [0]}),
        "on": pd.DataFrame({"e": ["g", "l"], "on": [True, True]}),
    }
    m = Model.from_spec(spec, data)
    y = m.variables["y"].labels.values
    read = m.constraints["lagged"].lhs.vars.squeeze(TERM_DIM).values[:2].tolist()
    assert read == [y[0].tolist(), [-1, y[1, 0]]], "g shifts by 0, a Load row by 1"


def test_a_where_reads_a_window_of_absent_rows_as_the_sum_of_the_rest() -> None:
    spec = {
        "dimensions": {"t": {"dtype": "int", "ordered": True}},
        "parameters": {"p": {"dims": ["t"], "missing": "absent"}},
        "variables": {
            "x": {
                "dims": ["t"],
                "where": "sum_back(p, along=t, window=2) <= 1",
                "bounds": {"lower": 0, "upper": 1},
            }
        },
    }
    p = pd.DataFrame({"t": [1, 2], "p": [1.0, 5.0]})
    m = Model.from_spec(spec, {"t": T, "p": p})
    assert (m.variables["x"].labels != -1).values.tolist() == [True, True, False]


@pytest.mark.parametrize(
    ("missing", "rows", "x"),
    [
        pytest.param(7, {0: 4.0, 2: 5.0}, [4.0, 7.0, 10.0], id="a-value-inside"),
        pytest.param(
            "refused", {0: 4.0, 1: 6.0}, [4.0, 6.0, 10.0], id="refused-inside"
        ),
    ],
)
def test_a_parameter_is_absent_outside_its_where(
    missing: Any, rows: dict[int, float], x: list[float]
) -> None:
    spec = {
        "dimensions": {"t": {"dtype": "int"}},
        "parameters": {
            "on": {"dims": ["t"], "dtype": "bool"},
            "c": {"dims": ["t"], "where": "on", "missing": missing},
        },
        "variables": {
            "x": {"dims": ["t"], "bounds": {"lower": 0, "upper": 10}},
            "y": {"dims": ["t"], "where": "c != 1", "bounds": {"lower": 0, "upper": 1}},
        },
        "constraints": {"cap": {"dims": ["t"], "expression": "x <= c"}},
        "objective": {"sense": "maximize", "expression": "sum(x)"},
    }
    on = xr.DataArray([True, True, False], coords=[T])
    c = xr.DataArray(list(rows.values()), coords=[pd.Index(list(rows), name="t")])
    m = solved(spec, {"t": T, "on": on, "c": c})
    assert m.solution["x"].values.tolist() == pytest.approx(x)
    assert (m.variables["y"].labels != -1).values.tolist() == [True, True, False]


@pytest.mark.parametrize(
    ("missing", "masked_reads_nan"),
    [("absent", True), (0, False)],
    ids=["undefined-leaves-a-masked-slot-nan", "zero-fills-a-masked-slot"],
)
def test_a_fold_reads_a_masked_slot_the_way_its_absence_says(
    missing: Any, masked_reads_nan: bool
) -> None:
    spec = yaml_dict()
    spec["variables"]["p"]["missing"] = missing
    spec["expressions"] = {"spend_by_unit": "p * cost"}
    data = {**DISPATCH_DATA, "p_max": xr.DataArray([200.0, 0.0], coords=[GENERATOR])}
    spend = evaluate(spec, solved(spec, data), "spend_by_unit")["spend_by_unit"]
    masked = spend.sel(generator="gas")
    assert bool(masked.isnull().all()) is masked_reads_nan
    if not masked_reads_nan:
        assert float(masked.max()) == pytest.approx(0.0)
    assert not bool(spend.sel(generator="wind").isnull().any())


# ---------------------------------------------------------------------------
# piecewise curves as SOS constraints
# ---------------------------------------------------------------------------


def test_a_sos2_curve_is_built_as_a_special_ordered_set() -> None:
    spec = with_(
        CURVE_SPEC,
        piecewise={
            "cost_curve": {
                "along": "bp",
                "dims": ["snapshot", "generator"],
                "links": {"p": ["p", "bp_x"], "op_cost": ["op_cost", "bp_y"]},
                "method": "sos2",
            }
        },
    )
    m = Model.from_spec(spec, {**CURVE_DATA, "bp_x": FULL_X, "bp_y": FULL_Y})
    assert m.variables["cost_curve_lam"].attrs["sos_type"] == 2


def test_rename_names_the_entries_a_curve_expands_into() -> None:
    spec = with_(
        CURVE_SPEC,
        piecewise={
            "cost_curve": {
                "along": "bp",
                "dims": ["snapshot", "generator"],
                "links": {"p": ["p", "bp_x"], "op_cost": ["op_cost", "bp_y"]},
                "method": "sos2",
            }
        },
    )
    data = {**CURVE_DATA, "bp_x": FULL_X, "bp_y": FULL_Y}
    plain = Model.from_spec(spec, data)
    m = Model.from_spec(spec, data, rename=lambda name: f"pw-{name}")
    assert list(m.variables) == [f"pw-{name}" for name in plain.variables]
    assert list(m.constraints) == [f"pw-{name}" for name in plain.constraints]
    assert m.variables["pw-cost_curve_lam"].attrs["sos_type"] == 2


# ---------------------------------------------------------------------------
# a constant on the left is the same row, a power hides nothing
# ---------------------------------------------------------------------------


def test_a_constant_on_the_left_is_the_same_row() -> None:
    flipped = with_(
        SPARSE_SPEC, constraints={"cap": {"dims": ["t"], "expression": "c >= w * x"}}
    )
    m = solved(flipped, {"t": T, "w": FULL_W, "c": FULL_C})
    assert m.objective.value == pytest.approx(9.0)


def zero_filled(expression: str, upper: Any = 10) -> dict[str, Any]:
    """:data:`SPARSE_SPEC` with ``c`` declared ``missing: 0``, read by *expression* and the bound *upper*."""
    return with_(
        SPARSE_SPEC,
        parameters={"w": {"dims": ["t"]}, "c": {"dims": ["t"], "missing": 0}},
        variables={"x": {"dims": ["t"], "bounds": {"lower": 0, "upper": upper}}},
        constraints={"cap": {"dims": ["t"], "expression": expression}},
    )


@pytest.mark.parametrize(
    ("expression", "upper"),
    [
        pytest.param("x <= c", 10, id="constant-side"),
        pytest.param("x <= c ** 2", 10, id="constant-side-under-a-power"),
        pytest.param("x <= 10", "c", id="bound"),
    ],
)
def test_a_missing_value_stands_in_a_bound_and_a_constant_side(
    expression: str, upper: Any
) -> None:
    m = solved(zero_filled(expression, upper), {"t": T, "w": FULL_W, "c": HOLE_AT_0})
    assert float(m.solution["x"].sel(t=0)) == pytest.approx(0.0)


@pytest.mark.parametrize("expression", ["x / c <= 1", "x / (c ** 2) <= 1"])
def test_an_unguarded_divisor_a_missing_value_makes_zero_is_refused_at_load(
    expression: str,
) -> None:
    with pytest.raises(LanguageError, match="the divisor contains 'c'"):
        lower(zero_filled(expression))


def test_an_operator_under_a_power_keeps_the_parameters_it_reads() -> None:
    spec = with_(
        SPARSE_SPEC,
        parameters={**SPARSE_SPEC["parameters"], "lag": {"dims": [], "dtype": "int"}},
        expressions={"e": "shift(c, along=t, offset=lag, edge=0) ** 1"},
    )
    m = Model.from_spec(spec, {"t": T, "w": FULL_W, "c": FULL_C, "lag": 1}, store=True)
    assert {"c", "lag"} <= set(m.parameters.data_vars)
    xr.testing.assert_allclose(
        evaluate(spec, m, "e")["e"],
        xr.DataArray([0.0, 0.0, 4.0], coords={"t": T}, name="e"),
    )


# ---------------------------------------------------------------------------
# what linopy cannot build
# ---------------------------------------------------------------------------

QUADRATIC_SPEC: dict[str, Any] = {
    "dimensions": {"t": {"dtype": "int", "ordered": True}},
    "parameters": {"k": {"dims": ["t"], "missing": "absent"}},
    "variables": {
        "x": {"dims": ["t"], "bounds": {"lower": 0, "upper": 10}},
        "y": {"dims": ["t"], "bounds": {"lower": 0, "upper": 10}},
    },
    "constraints": {
        "cap": {"dims": ["t"], "where": "t > 0", "expression": "k * x * y + x <= 5"}
    },
    "objective": {"sense": "maximize", "expression": "sum(x, over=t)"},
}


def capped(expression: str) -> dict[str, Any]:
    cap = {"dims": ["t"], "where": "t > 0", "expression": expression}
    return with_(QUADRATIC_SPEC, constraints={"cap": cap})


@pytest.mark.parametrize(
    ("expression", "k"),
    [
        pytest.param("k * x * y + x <= 5", [0.0, 0.0, 0.0], id="zero"),
        pytest.param("k * x * y + x <= 5", [2.0, 0.0, 0.0], id="outside-where"),
        pytest.param("x <= k * x * y + 5", [0.0, 0.0, 0.0], id="right-hand-side"),
        pytest.param(
            "sum(k * x * y, over=t) + x <= 5", [0.0, 0.0], id="absent-summand"
        ),
    ],
)
def test_a_quadratic_constraint_the_data_linearises_builds(
    expression: str, k: list[float]
) -> None:
    data = {"t": T, "k": xr.DataArray(k, coords=[T[: len(k)]])}
    m = Model.from_spec(capped(expression), data)
    linear = Model.from_spec(capped("x <= 5"), data)
    assert_conequal(m.constraints["cap"], linear.constraints["cap"], strict=False)


@pytest.mark.parametrize("expression", ["k * x * y + x <= 5", "x <= k * x * y + 5"])
def test_a_quadratic_constraint_the_data_keeps_is_refused(expression: str) -> None:
    with pytest.raises(
        NotImplementedError,
        match="constraint 'cap': 1 row.*quadratic term in the objective only",
    ):
        Model.from_spec(
            capped(expression), {"t": T, "k": xr.DataArray([0.0, 0.0, 2.0], coords=[T])}
        )


def test_a_quadratic_objective_builds() -> None:
    spec = with_(
        QUADRATIC_SPEC,
        constraints={"cap": {"dims": ["t"], "expression": "x + y <= 5"}},
        objective={"sense": "maximize", "expression": "sum(x * y, over=t)"},
    )
    m = Model.from_spec(spec, {"t": T, "k": xr.zeros_like(FULL_C)})
    assert isinstance(m.objective.expression, linopy.QuadraticExpression)


@pytest.mark.parametrize(
    ("k", "quadratic"),
    [
        pytest.param([0.0, 0.0, 0.0], False, id="zeroed"),
        pytest.param([0.0, 0.0, 2.0], True, id="kept"),
    ],
)
def test_an_objective_is_quadratic_only_where_the_data_keeps_a_product(
    k: list[float], quadratic: bool
) -> None:
    """A quadratic cost whose coefficients are all zero left a QuadraticExpression objective."""
    spec = with_(
        QUADRATIC_SPEC,
        constraints={"cap": {"dims": ["t"], "expression": "x + y <= 5"}},
        objective={"sense": "maximize", "expression": "sum(k * x * y + x, over=t)"},
    )
    m = Model.from_spec(spec, {"t": T, "k": xr.DataArray(k, coords=[T])})
    assert isinstance(m.objective.expression, linopy.QuadraticExpression) is quadratic


@pytest.mark.parametrize("product", ["k * x * y", "x * y * k", "k * (x * y)"])
@pytest.mark.parametrize(
    ("k", "quadratic"),
    [
        pytest.param([0.0, 0.0, 0.0], False, id="zeroed"),
        pytest.param([0.0, 1.0, 2.0], True, id="kept"),
    ],
)
def test_a_sparse_objective_builds_without_a_densify_notice(
    product: str, k: list[float], quadratic: bool
) -> None:
    """A linear term met a quadratic one, which has no sparse backing, and warned of densifying."""
    spec = with_(
        QUADRATIC_SPEC,
        constraints={"cap": {"dims": ["t"], "expression": "x + y <= 5"}},
        objective={"sense": "maximize", "expression": f"sum({product} + x, over=t)"},
    )
    data = {"t": T, "k": xr.DataArray(k, coords=[T])}
    with warnings.catch_warnings():
        warnings.simplefilter("error", linopy.PerformanceWarning)
        m = Model.from_spec(spec, data)
    objective = m.objective.expression
    want = eager(spec, data).objective.expression
    assert isinstance(objective, linopy.QuadraticExpression) is quadratic
    if quadratic:
        assert_quadequal(objective, want)
    else:
        assert objective.is_sparse
        assert_linequal(objective, want)


def test_a_named_expression_reading_a_dual_is_not_built() -> None:
    """A dual needs a solved model, so the body cannot be folded at build time."""
    spec = {**yaml_dict(), "expressions": {"price": "dual(power_balance)"}}
    m = Model.from_spec(spec, DISPATCH_DATA, store=True)
    assert list(m.expressions) == []
    with pytest.raises(AttributeError, match="no dual yet"):
        evaluate(spec, m, "price")


# ---------------------------------------------------------------------------
# assumptions: the ones a piecewise method implies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "data", "spend"),
    [
        pytest.param(
            CURVE_SPEC, {"bp_x": FULL_X, "bp_y": FULL_Y}, 400.0, id="whole-curves"
        ),
        pytest.param(
            MASKED_CURVE_SPEC,
            {"bp_x": RAGGED_X, "bp_y": RAGGED_Y},
            275.0,
            id="ragged-curves-under-points",
        ),
    ],
)
def test_a_piecewise_cost_lands_on_the_curve(
    spec: dict[str, Any], data: dict[str, Any], spend: float
) -> None:
    m = solved(spec, {**CURVE_DATA, **data})
    assert evaluate(spec, m, "spend")["spend"].item() == pytest.approx(spend)
    assert m.objective.value == pytest.approx(spend)


def without(arr: xr.DataArray, *keys: tuple[str, int]) -> xr.DataArray:
    """*arr* with the rows at *keys* missing."""
    return xr.DataArray.from_series(arr.to_series().dropna().drop(index=list(keys)))


@pytest.mark.parametrize(
    ("spec", "data", "match"),
    [
        pytest.param(
            with_(
                CURVE_SPEC,
                parameters={
                    **CURVE_SPEC["parameters"],
                    "bp_x": {"dims": ["generator", "bp"], "missing": "absent"},
                },
            ),
            {"bp_x": without(FULL_X, ("gas", 3)), "bp_y": FULL_Y},
            "assumption 'cost_curve_complete' does not hold.*\n  Not so at bp=3, generator='gas'",
            id="a-hole-in-a-whole-curve",
        ),
        pytest.param(
            MASKED_CURVE_SPEC,
            {"bp_x": RAGGED_X, "bp_y": without(RAGGED_Y, ("gas", 3))},
            "assumption 'cost_curve_complete' does not hold.*narrow where: 'bp_x'",
            id="a-hole-inside-the-mask",
        ),
        pytest.param(
            MASKED_CURVE_SPEC,
            {"bp_x": without(FULL_X, ("gas", 1)), "bp_y": FULL_Y},
            "assumption 'cost_curve_contiguous' does not hold.*\n  Not so at generator='gas'",
            id="a-mask-with-a-gap",
        ),
        pytest.param(
            CURVE_SPEC,
            {
                "bp_x": curve(
                    {
                        (g, k): x
                        for g in UNITS
                        for k, x in enumerate([0.0, 20.0, 20.0, 80.0])
                    }
                ),
                "bp_y": curve(
                    {
                        (g, k): y
                        for g in UNITS
                        for k, y in enumerate([0.0, 150.0, 150.0, 900.0])
                    }
                ),
            },
            "strictly increasing",
            id="breakpoints-that-do-not-increase",
        ),
        pytest.param(
            CURVE_SPEC,
            {
                "bp_x": FULL_X,
                "bp_y": curve(
                    {
                        (g, k): y
                        for g in UNITS
                        for k, y in enumerate([0.0, 300.0, 500.0, 600.0])
                    }
                ),
            },
            "exact only for a convex curve",
            id="a-concave-curve-under-lp",
        ),
        pytest.param(
            MASKED_CURVE_SPEC,
            {"bp_x": without(RAGGED_X, ("hydro", 1)), "bp_y": RAGGED_Y},
            "at least two breakpoints per curve.*\n  Not so at generator='hydro'",
            id="a-one-point-curve-under-lp",
        ),
    ],
)
def test_a_curve_the_method_cannot_build_is_refused(
    spec: dict[str, Any], data: dict[str, Any], match: str
) -> None:
    with pytest.raises(SpecDataError, match=match):
        Model.from_spec(spec, {**CURVE_DATA, **data})


def test_a_convex_hull_curve_may_bend_either_way_but_not_both() -> None:
    spec = with_(
        CURVE_SPEC,
        piecewise={
            "cost_curve": {
                "along": "bp",
                "dims": ["snapshot", "generator"],
                "links": {"p": ["p", "bp_x"], "op_cost": ["op_cost", "bp_y"]},
                "method": "convex",
            }
        },
    )
    concave = curve(
        {(g, k): y for g in UNITS for k, y in enumerate([0.0, 300.0, 500.0, 600.0])}
    )
    mixed = curve(
        {(g, k): y for g in UNITS for k, y in enumerate([0.0, 300.0, 350.0, 600.0])}
    )
    assert (
        "cost_curve_lam"
        in Model.from_spec(
            spec, {**CURVE_DATA, "bp_x": FULL_X, "bp_y": concave}
        ).variables
    )
    with pytest.raises(SpecDataError, match="exact only for a single bend"):
        Model.from_spec(spec, {**CURVE_DATA, "bp_x": FULL_X, "bp_y": mixed})


# ---------------------------------------------------------------------------
# a spec's own assumptions
# ---------------------------------------------------------------------------

CURVES = {"bp_x": FULL_X, "bp_y": FULL_Y}


@pytest.mark.parametrize(
    ("assumption", "match"),
    [
        pytest.param("p_max > 0", None, id="holds"),
        pytest.param(
            {"holds": "p_max >= 50", "where": "p_max > 40"},
            None,
            id="holds-where-checked",
        ),
        pytest.param(
            {
                "holds": "p_max >= 50",
                "description": "a small unit is not worth a curve",
            },
            "assumption 'sized' does not hold for the data attached to 'p_max': a small "
            "unit is not worth a curve\n  Not so at generator='hydro'",
            id="fails-with-the-description",
        ),
        pytest.param(
            "load <= sum(p_max, over=generator)",
            None,
            id="holds-across-an-expression",
        ),
    ],
)
def test_a_declared_assumption_is_checked_against_the_data(
    assumption: Any, match: str | None
) -> None:
    spec = with_(CURVE_SPEC, assumptions={"sized": assumption})
    if match is None:
        assert "p" in Model.from_spec(spec, {**CURVE_DATA, **CURVES}).variables
        return
    with pytest.raises(SpecDataError, match=match):
        Model.from_spec(spec, {**CURVE_DATA, **CURVES})


# ---------------------------------------------------------------------------
# what a build skips: declarations without a row, and what it is asked to leave out
# ---------------------------------------------------------------------------


class Recorded(dict):
    """Sources that record the keys read from them."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.read: list[str] = []

    def __getitem__(self, key: str) -> Any:
        self.read.append(key)
        return super().__getitem__(key)


DEAD_ROWS: dict[str, Any] = {
    "dimensions": {"g": {}, "h": {}},
    "parameters": {
        "on": {"dims": ["g"], "dtype": "bool"},
        "cap": {"dims": ["g"]},
        "floor": {"dims": ["g"]},
        "bound": {"dims": ["h"]},
        "limit": {"dims": ["h"]},
    },
    "variables": {
        "x": {"dims": ["g"], "bounds": {"lower": 0, "upper": 1}},
        "y": {"dims": ["h"], "bounds": {"lower": 0, "upper": "bound"}},
    },
    "constraints": {
        "gated": {"dims": ["g"], "where": "on AND cap > 0", "expression": "x <= cap"},
        "nowhere": {"dims": ["h"], "expression": "y <= limit"},
    },
    "assumptions": {"floored": {"where": "on", "holds": "floor > 0"}},
    "objective": {"sense": "minimize", "expression": "sum(x)"},
}
G2 = pd.Index(["a", "b"], name="g")
H0 = pd.Index([], name="h", dtype=str)


def dead_rows_data(**overrides: Any) -> Recorded:
    over_g = xr.DataArray([1.0, 2.0], coords=[G2])
    over_h = xr.DataArray(np.array([], dtype=float), coords=[H0])
    off = xr.DataArray([False, False], coords=[G2])
    data = {"g": G2, "h": H0, "on": off, "cap": over_g, "floor": over_g}
    return Recorded(data | {"bound": over_h, "limit": over_h} | overrides)


def test_a_declaration_without_a_row_reads_no_parameter() -> None:
    data = dead_rows_data()
    m = Model.from_spec(DEAD_ROWS, data)
    assert set(data.read) & set(DEAD_ROWS["parameters"]) == {"on"}
    assert list(m.variables) == ["x", "y"]
    assert m.variables["y"].size == 0
    assert list(m.constraints) == []


def test_a_variable_its_where_admits_nowhere_is_masked_with_its_bounds_unread() -> None:
    gated = {"dims": ["g"], "where": "on", "bounds": {"lower": "floor", "upper": "cap"}}
    spec = DEAD_ROWS | {"variables": DEAD_ROWS["variables"] | {"z": gated}}
    data = dead_rows_data()
    m = Model.from_spec(spec, data)
    assert set(data.read) & set(DEAD_ROWS["parameters"]) == {"on"}
    assert (m.variables["z"].labels == -1).all()
    assert m._xCounter == 4


SUMMED_TERM = {
    "objective": {"sense": "minimize", "expression": "sum(x) + sum(y * limit)"}
}
SUMMED_DATA = {
    "constraints": {
        "capped": {"dims": ["g"], "expression": "x <= 1 + sum(limit, over=h)"}
    }
}
OVER_NOTHING: dict[str, tuple[dict[str, Any], set[str]]] = {
    "a summed term": (SUMMED_TERM, {"on", "limit"}),
    "summed data": (SUMMED_DATA, {"on", "limit"}),
    "an assumption": ({"assumptions": {"bounded": {"holds": "bound > 0"}}}, {"on"}),
}


@pytest.mark.parametrize(
    ("entries", "read"), OVER_NOTHING.values(), ids=list(OVER_NOTHING)
)
def test_what_is_over_a_dimension_without_a_coordinate_is_zero(
    entries: dict[str, Any], read: set[str]
) -> None:
    data = dead_rows_data()
    m = solved(with_(DEAD_ROWS, **entries), data, store=False)
    assert set(data.read) & set(DEAD_ROWS["parameters"]) == read
    assert list(m.constraints) == list(entries.get("constraints", {}))
    assert m.objective.value == pytest.approx(0.0)


BAD_LIMITS = {
    "a label it lacks": xr.DataArray([1.0], coords=[pd.Index(["h1"], name="h")]),
    "text": xr.DataArray(np.array([], dtype=object), coords=[H0]),
}


@pytest.mark.parametrize("limit", BAD_LIMITS.values(), ids=list(BAD_LIMITS))
@pytest.mark.parametrize("entries", [SUMMED_TERM, SUMMED_DATA], ids=["term", "data"])
def test_data_over_a_dimension_without_a_coordinate_is_checked(
    entries: dict[str, Any], limit: xr.DataArray
) -> None:
    with pytest.raises(SpecDataError, match="parameter 'limit'"):
        Model.from_spec(with_(DEAD_ROWS, **entries), dead_rows_data(limit=limit))


@pytest.mark.parametrize("labels", [[], ["h1"]], ids=["empty", "one"])
def test_a_sum_keeps_its_dtype_over_a_dimension_without_a_coordinate(
    labels: list[str],
) -> None:
    spec = {
        "dimensions": {"h": {}},
        "parameters": {"amount": {"dims": ["h"], "dtype": "int"}},
        "expressions": {"n": {"expression": "sum(amount)"}},
    }
    h = pd.Index(labels, name="h", dtype=str)
    amount = xr.DataArray(np.ones(len(h), dtype=int), coords=[h])
    folded = evaluate(spec, Model(), "n", sources={"h": h, "amount": amount})
    assert folded["n"].dtype.kind == "i"


@pytest.mark.parametrize("store", [False, True])
@pytest.mark.parametrize(("name", "dim"), [("cap", "g"), ("limit", "h")])
def test_the_data_of_an_unread_parameter_is_checked_only_when_stored(
    store: bool, name: str, dim: str
) -> None:
    stray = xr.DataArray([1.0], coords=[pd.Index(["nowhere"], name=dim)])
    data = dead_rows_data(**{name: stray})
    if not store:
        Model.from_spec(DEAD_ROWS, data)
        return
    with pytest.raises(SpecDataError, match=name):
        Model.from_spec(DEAD_ROWS, data, store=True)


def test_an_unread_parameter_still_needs_its_key() -> None:
    data = dead_rows_data()
    del data["cap"]
    with pytest.raises(SpecDataError, match="no data provided for parameter 'cap'"):
        Model.from_spec(DEAD_ROWS, data)


@pytest.mark.parametrize(
    ("expressions", "held"), [(True, ["spend", "usage"]), (False, [])]
)
def test_named_expressions_are_added_unless_asked_not_to(
    expressions: bool, held: list[str]
) -> None:
    m = solved(yaml_dict(), DISPATCH_DATA, expressions=expressions)
    assert list(m.expressions) == held
    assert set(evaluate(yaml_dict(), m, sources=DISPATCH_DATA)) == {"spend", "usage"}


def test_an_equal_spec_is_lowered_once() -> None:
    assert lower(yaml_dict()) is lower(yaml_dict())


def test_a_spec_built_again_from_its_kept_program_builds_the_same_model() -> None:
    first = Model.from_spec(EXAMPLE_DISPATCH, DISPATCH_DATA)
    second = Model.from_spec(EXAMPLE_DISPATCH, DISPATCH_DATA)
    assert_model_equal(first, second)


ZONED = pd.date_range("2030-01-01", periods=3, freq="h", tz="Europe/Berlin", name="b")
ZONED_SPEC: dict[str, Any] = {
    "dimensions": {"g": {}, "b": {"dtype": "datetime"}, "p": {}},
    "mappings": {
        "g": {"b": {"dim": "b", "missing": "absent"}},
        "b": {"p": {"dim": "p"}},
    },
    "parameters": {"price": {"dims": ["b"]}},
    "variables": {
        "x": {"dims": ["g"], "bounds": {"lower": 0}},
        "y": {"dims": ["b"], "bounds": {"lower": 0}},
    },
    "constraints": {
        "k": {"dims": ["g"], "expression": "x <= at(price, by=g[b])"},
        "s": {"dims": ["b"], "expression": "sum(x, over=g, by=g[b]) <= 10"},
        "q": {"dims": ["p"], "expression": "sum(y, over=b, by=b[p]) <= 1"},
    },
    "objective": {"sense": "maximize", "expression": "sum(x) + sum(y)"},
}


def zoned_sources(zone: str, convert: Any) -> dict[str, Any]:
    labels = ZONED.tz_convert(zone)
    g = pd.DataFrame({"g": ["w", "s", "v"], "b": labels[[2, 0, 1]]})
    b = pd.DataFrame({"b": ZONED, "p": ["e", "e", "l"]})
    return {
        "g": ["w", "s", "v"],
        "b": ZONED,
        "g.b": convert(g),
        "b.p": convert(b),
        "p": ["e", "l"],
        "price": pd.DataFrame({"b": ZONED, "price": [1.0, 2.0, 3.0]}),
    }


@pytest.mark.parametrize("zone", ["Europe/Berlin", "UTC"])
@pytest.mark.parametrize("lib", ["pandas", "polars"])
def test_tz_aware_mapping_labels_build_the_model_of_their_instants(
    lib: str, zone: str
) -> None:
    convert = pl.from_pandas if lib == "polars" else (lambda f: f)
    m = Model.from_spec(ZONED_SPEC, zoned_sources(zone, convert), store=True)
    assert m.constraints["k"].rhs.values.tolist() == [3.0, 1.0, 2.0]
    assert m.constraints["s"].lhs.vars.values.tolist() == [[1], [2], [0]]
    assert m.constraints["q"].lhs.vars.values.tolist() == [[3, 4], [5, -1]]
    pandas = zoned_sources("Europe/Berlin", lambda f: f)
    assert_model_equal(m, Model.from_spec(ZONED_SPEC, pandas, store=True))
    assert_model_equal(Model.from_spec(ZONED_SPEC, m.parameters, store=True), m)
