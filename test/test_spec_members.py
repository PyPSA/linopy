"""
A dimension with members: its dimension table attaches as the positions of
its tuples, each member's labels a coordinate beside them, and a
model over it builds the same problem as the flat twin over its members
confined to the listed tuples. ``at`` by every member spreads an
operand onto the members, and two spreads state a join.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import pytest
import xarray as xr

pytest.importorskip("mathspec")
pytest.importorskip("highspy")

from spec_helpers import eager, solved  # noqa: E402

from linopy import Model, read_netcdf  # noqa: E402
from linopy.spec import SpecDataError, evaluate  # noqa: E402
from linopy.testing import synthetic_sources  # noqa: E402

DIMENSIONS: dict[str, Any] = {
    "unit": {},
    "bus": {},
    "snapshot": {"dtype": "int", "ordered": True},
    "zone": {},
}
MAPPINGS: dict[str, Any] = {"bus": {"zone": {"dim": "zone"}}}
PARAMETERS: dict[str, Any] = {
    "capacity": {"dims": ["unit"]},
    "load": {"dims": ["bus", "snapshot"]},
    "cost": {"dims": ["unit"]},
    "zone_cap": {"dims": ["zone"]},
}
SPREAD = "by=connection[bus, unit]"
GUARD = "count({listed}, over=unit) >= 1"
KEYED: dict[str, Any] = {
    "dimensions": {
        **DIMENSIONS,
        "connection": {"over": ["unit", "bus"], "missing": "absent"},
    },
    "mappings": MAPPINGS,
    "parameters": {
        **PARAMETERS,
        "efficiency": {"dims": ["connection", "snapshot"], "missing": 1},
        "output": {"dims": ["connection"], "dtype": "bool", "missing": False},
    },
    "variables": {
        "flow": {"dims": ["connection", "snapshot"], "bounds": {"lower": 0}},
        "spill": {
            "dims": ["bus", "snapshot", "unit"],
            "where": f"at(NOT output, {SPREAD})",
            "bounds": {"lower": 0, "upper": 1},
        },
    },
    "constraints": {
        "balance": {
            "dims": ["bus", "snapshot"],
            "expression": "sum(efficiency * flow, over=connection, by=connection[bus]) == load",
            "where": GUARD.format(listed=f"at(efficiency > 0, {SPREAD})"),
        },
        "cap": {
            "dims": ["connection", "snapshot"],
            "expression": "flow <= at(capacity, by=connection[unit])",
        },
        "total": {
            "dims": ["snapshot", "unit"],
            "expression": f"sum(at(flow, {SPREAD}), over=bus) <= capacity",
        },
        "ramp": {
            "dims": ["connection", "snapshot"],
            "expression": "flow - shift(flow, along=snapshot, offset=1) <= 0.6 * at(capacity, by=connection[unit])",
        },
        "spilled": {
            "dims": ["bus", "snapshot", "unit"],
            "expression": f"spill <= at(flow, {SPREAD})",
        },
        "zonal": {
            "dims": ["snapshot", "zone"],
            "expression": f"sum(at(flow, {SPREAD}), over=[unit, bus], by=bus[zone]) <= zone_cap",
        },
        "spill_cap": {
            "dims": ["snapshot"],
            "expression": f"sum(at(spill, {SPREAD}), over=connection) <= 1",
        },
    },
    "expressions": {
        "share": {
            "dims": ["connection", "snapshot"],
            "expression": "flow / at(capacity, by=connection[unit])",
        }
    },
    "objective": {
        "expression": "sum(at(cost, by=connection[unit]) * flow, over=[connection, snapshot]) - sum(spill)"
    },
}
FLAT: dict[str, Any] = {
    "dimensions": KEYED["dimensions"],
    "mappings": MAPPINGS,
    "parameters": {
        **PARAMETERS,
        "efficiency": {
            "dims": ["bus", "snapshot", "unit"],
            "missing": 1,
            "where": "connection[bus, unit]",
        },
        "output": {"dims": ["bus", "unit"], "dtype": "bool", "missing": False},
    },
    "variables": {
        "flow": {
            "dims": ["bus", "snapshot", "unit"],
            "where": "connection[bus, unit]",
            "bounds": {"lower": 0},
        },
        "spill": {
            **KEYED["variables"]["spill"],
            "where": "connection[bus, unit] AND NOT output",
        },
    },
    "constraints": {
        "balance": {
            "dims": ["bus", "snapshot"],
            "expression": "sum(efficiency * flow, over=unit) == load",
            "where": GUARD.format(listed="efficiency > 0"),
        },
        "cap": {
            "dims": ["bus", "snapshot", "unit"],
            "expression": "flow <= capacity",
            "where": "connection[bus, unit]",
        },
        "total": {
            "dims": ["snapshot", "unit"],
            "expression": "sum(flow, over=bus) <= capacity",
        },
        "ramp": {
            "dims": ["bus", "snapshot", "unit"],
            "expression": "flow - shift(flow, along=snapshot, offset=1) <= 0.6 * capacity",
            "where": "connection[bus, unit]",
        },
        "spilled": {
            "dims": ["bus", "snapshot", "unit"],
            "expression": "spill <= flow",
        },
        "zonal": {
            "dims": ["snapshot", "zone"],
            "expression": "sum(flow, over=[unit, bus], by=bus[zone]) <= zone_cap",
        },
        "spill_cap": {
            "dims": ["snapshot"],
            "expression": "sum(spill, over=[bus, unit]) <= 1",
        },
    },
    "objective": {
        "expression": "sum(cost * flow, over=[bus, snapshot, unit]) - sum(spill)"
    },
}
UNIT = pd.Index(["u1", "u2"], name="unit")
BUS = pd.Index(["b1", "b2", "b3"], name="bus")
CONNECTION = pd.DataFrame({"unit": ["u1", "u1", "u2"], "bus": ["b1", "b2", "b2"]})
LISTED = [("b1", "u1"), ("b2", "u1"), ("b2", "u2")]
SOURCES: dict[str, Any] = {
    "unit": UNIT,
    "bus": BUS,
    "bus.zone": pd.DataFrame({"bus": BUS, "zone": ["z1", "z2", "z2"]}),
    "snapshot": [0, 1, 2],
    "connection": CONNECTION,
    "zone": ["z1", "z2"],
    "zone_cap": pd.DataFrame({"zone": ["z1", "z2"], "zone_cap": [20.0, 9.0]}),
    "capacity": pd.DataFrame({"unit": UNIT, "capacity": [10.0, 5.0]}),
    "cost": pd.DataFrame({"unit": UNIT, "cost": [1.0, 2.0]}),
    "load": pd.DataFrame(
        {
            "bus": [*BUS.repeat(3)],
            "snapshot": [0, 1, 2] * 3,
            "load": [1.0, 4, 2, 3, 6, 4, 0, 0, 0],
        }
    ),
    "efficiency": pd.DataFrame(
        {"unit": ["u1"], "bus": ["b2"], "snapshot": [1], "efficiency": [0.8]}
    ),
    "output": pd.DataFrame({"unit": ["u2"], "bus": ["b2"], "output": [True]}),
}


def _listed(obj: Any) -> list[tuple[Any, ...]]:
    """The tuple each position of ``connection`` stands for, read off its member coordinates."""
    members = (obj.coords[f"connection.{m}"].values.tolist() for m in ("bus", "unit"))
    return list(zip(*members))


def _u1_b2(obj: Any) -> xr.DataArray:
    """The mask over ``connection`` of the tuple of unit ``u1`` and bus ``b2``."""
    coords = obj.coords
    return (coords["connection.unit"] == "u1") & (coords["connection.bus"] == "b2")


def _over_connection(
    values: list[Any], rows: pd.DataFrame = CONNECTION
) -> xr.DataArray:
    """*values* over ``connection``, at the tuples *rows* lists, carried as member coordinates."""
    members = {f"connection.{m}": ("connection", rows[m]) for m in ("bus", "unit")}
    return xr.DataArray(values, coords=members, dims=["connection"])


def _plain(
    name: str, coords: dict[str, Any]
) -> tuple[str, tuple[tuple[str, Any], ...]]:
    """*name* at *coords*, a ``connection`` label read as its members, as the flat twin labels it."""
    flat = {str(d): v for d, v in coords.items() if d != "connection"}
    if "connection" in coords:
        flat |= dict(zip(["bus", "unit"], coords["connection"]))
    return name, tuple(
        sorted((d, v.item() if hasattr(v, "item") else v) for d, v in flat.items())
    )


def _problem(m: Model) -> Counter[Any]:
    """Each constraint row of *m* as its name, coordinate, terms, sign and right-hand side, read over plain dimensions."""
    rows: dict[int, Any] = {}
    for row in m.constraints.flat.itertuples():
        at = _plain(*m.constraints.get_label_position(int(row.labels)))
        term = (_plain(*m.variables.get_label_position(int(row.vars))), row.coeffs)
        rows.setdefault(row.labels, (at, row.sign, row.rhs, []))[3].append(term)
    return Counter(
        (at, sign, rhs, frozenset(terms)) for at, sign, rhs, terms in rows.values()
    )


BUILDERS = [
    pytest.param(Model.from_spec, id="terms"),
    pytest.param(eager, id="eager"),
]


@pytest.mark.parametrize("build", BUILDERS)
def test_a_dimension_with_members_builds_the_problem_of_its_flat_twin(
    build: Callable[..., Model],
) -> None:
    assert _problem(build(KEYED, SOURCES)) == _problem(build(FLAT, SOURCES))


def test_a_dimension_with_members_solves_to_the_objective_of_its_flat_twin() -> None:
    keyed = solved(KEYED, SOURCES, store=False)
    flat = solved(FLAT, SOURCES, store=False)
    assert keyed.objective.value == pytest.approx(flat.objective.value)


def test_a_variable_over_a_dimension_with_members_has_a_row_per_listed_combination() -> (
    None
):
    m = Model.from_spec(KEYED, SOURCES)
    assert m.variables["flow"].indexes["connection"].equals(pd.RangeIndex(3))
    assert _listed(m.variables["flow"]) == LISTED
    spill = m.variables["spill"].mask.sel(snapshot=0).to_pandas()
    assert spill.stack()[lambda s: s].index.tolist() == [("b1", "u1"), ("b2", "u1")], (
        "NOT output holds off connection"
    )


@pytest.mark.parametrize(
    ("kind", "name"),
    [("variables", "flow"), ("constraints", "cap"), ("expressions", "share")],
)
def test_a_mask_over_member_labels_selects_tuples(kind: str, name: str) -> None:
    m = Model.from_spec(KEYED, SOURCES)
    obj = getattr(m, kind)[name]
    assert _listed(obj.isel(connection=_u1_b2(obj))) == [("b2", "u1")]


def _on_backend(sparse: bool, path: Path) -> dict[str, Any]:
    grid = xr.Coordinates(Model.from_spec(KEYED, SOURCES).variables["flow"].coords)
    m = Model(sparse=sparse)
    flow = m.add_variables(lower=0, coords=grid, name="flow")
    cap = m.add_constraints(flow <= 4, name="cap")
    m.add_constraints(flow.groupby("connection.bus").sum() >= 1, name="demand")
    cost = flow.coords["connection"] + 1
    m.add_objective((cost * flow).sum())
    pick = _u1_b2(flow)
    m.solve(solver_name="highs", output_flag=False)
    m.to_netcdf(path)
    read = read_netcdf(path)
    return {
        "picked": [_listed(o.isel(connection=pick)) for o in (flow, cap, 2 * flow)],
        "demand": dict(m.constraints["demand"].sizes),
        "solution": m.solution["flow"].values.tolist(),
        "objective": m.objective.value,
        "read": [_listed(read.variables["flow"]), _listed(read.constraints["cap"])],
    }


def test_the_layout_of_a_dimension_with_members_works_alike_dense_and_sparse(
    tmp_path: Path,
) -> None:
    dense, sparse = (_on_backend(s, tmp_path / f"{s}.nc") for s in (False, True))
    assert dense == sparse
    assert dense["picked"] == [[("b2", "u1")]] * 3
    assert dense["solution"] == [[1.0] * 3, [1.0] * 3, [0.0] * 3]
    assert dense["read"] == [LISTED, LISTED]


def test_a_named_expression_over_a_dimension_with_members_folds_from_the_stored_data() -> (
    None
):
    m = solved(KEYED, SOURCES)
    share = evaluate(KEYED, m, "share")["share"]
    assert _listed(share) == LISTED
    xr.testing.assert_allclose(share, m.expressions["share"].solution)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(CONNECTION, id="pandas"),
        pytest.param(pl.from_pandas(CONNECTION), id="polars"),
        pytest.param(pd.MultiIndex.from_frame(CONNECTION), id="multiindex"),
        pytest.param(CONNECTION[["bus", "unit"]], id="columns-in-any-order"),
    ],
)
def test_a_dimension_with_members_attaches_from_its_table(source: Any) -> None:
    m = Model.from_spec(KEYED, {**SOURCES, "connection": source})
    assert _listed(m.variables["flow"]) == LISTED


GRID = xr.DataArray(
    [[0.5, 0.5, 1.0], [1.0, 1.0, 1.0]], coords={"unit": UNIT, "bus": BUS}
)
STACKED = GRID.stack(connection=["unit", "bus"]).sel(
    connection=list(CONNECTION.itertuples(index=False))
)


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(STACKED > 0.9, id="stacked"),
        pytest.param(
            _over_connection([True, False, False], CONNECTION.iloc[::-1]),
            id="member-coordinates-in-another-order",
        ),
    ],
)
def test_a_grid_over_a_dimension_with_members_is_read_by_its_member_labels(
    output: xr.DataArray,
) -> None:
    m = Model.from_spec(KEYED, {**SOURCES, "output": output}, store=True)
    assert m.parameters["output"].values.tolist() == [False, False, True]
    assert _listed(m.parameters["output"]) == LISTED


@pytest.mark.parametrize(
    ("patch", "fragment"),
    [
        pytest.param(
            {"connection": list(LISTED)},
            "Pass a pandas or polars DataFrame",
            id="a-list-of-tuples",
        ),
        pytest.param(
            {"connection": CONNECTION[["unit"]]},
            "exactly the columns ['bus', 'unit']",
            id="a-member-missing",
        ),
        pytest.param(
            {"connection": pd.DataFrame({"unit": ["u1"], "bus": ["b9"]})},
            "not coordinates of it: 'b9'",
            id="a-label-its-member-lacks",
        ),
        pytest.param(
            {"connection": pd.concat([CONNECTION, CONNECTION.head(1)])},
            "lists ('b1', 'u1') more than once",
            id="a-combination-twice",
        ),
        pytest.param(
            {"connection": pd.DataFrame({"unit": ["u1", None], "bus": ["b1", "b2"]})},
            "with no label",
            id="a-hole",
        ),
        pytest.param(
            {"output": pd.DataFrame({"unit": ["u2"], "bus": ["b1"], "output": [True]})},
            "that 'connection' does not list: bus='b1', unit='u2'",
            id="a-parameter-row-off-the-listed-combinations",
        ),
        pytest.param(
            {
                "output": pd.DataFrame(
                    {"connection": list(LISTED), "output": [True] * 3}
                )
            },
            "exactly the columns ['bus', 'unit', 'output']",
            id="a-parameter-table-without-member-columns",
        ),
        pytest.param(
            {
                "output": pd.DataFrame(
                    {"unit": ["u2"] * 2, "bus": ["b2"] * 2, "output": [True] * 2}
                )
            },
            "connection=('b2', 'u2') (2 rows)",
            id="a-parameter-row-twice-shows-the-whole-label",
        ),
        pytest.param(
            {"output": _over_connection([True] * 3, CONNECTION.iloc[[0, 0, 2]])},
            "connection=('b1', 'u1') (2 rows)",
            id="a-grid-tuple-twice-shows-the-whole-label",
        ),
        pytest.param(
            {"output": _over_connection([True] * 3, CONNECTION.replace("b1", "b3"))},
            "that 'connection' does not list: bus='b3', unit='u1'",
            id="a-grid-tuple-off-the-listed-ones",
        ),
        pytest.param(
            {"output": xr.DataArray([True] * 3, coords={"connection": range(3)})},
            "without the labels of its members ['bus', 'unit']",
            id="a-grid-on-positions-alone",
        ),
        pytest.param(
            {"output": _over_connection([True] * 3).drop_vars("connection.bus")},
            "without the labels of its members ['bus', 'unit']",
            id="a-grid-lacking-a-member",
        ),
    ],
)
def test_data_a_dimension_with_members_cannot_take_is_refused(
    patch: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(SpecDataError) as caught:
        Model.from_spec(KEYED, {**SOURCES, **patch})
    assert fragment in str(caught.value)


def test_a_refusal_names_a_row_of_a_dimension_with_members_by_its_member_labels() -> (
    None
):
    refused = {"dims": ["connection", "snapshot"]}
    spec = {**KEYED, "parameters": {**KEYED["parameters"], "efficiency": refused}}
    with pytest.raises(SpecDataError) as caught:
        Model.from_spec(spec, SOURCES)
    assert "at connection=('b2', 'u2'), snapshot=1, where" in str(caught.value)


@pytest.mark.parametrize(
    "rename", [{"spill": "connection.unit"}, {"cap": "connection.bus"}]
)
def test_a_rename_onto_a_member_coordinate_is_refused(rename: dict[str, str]) -> None:
    with pytest.raises(SpecDataError, match="as the coordinate 'connection\\."):
        Model.from_spec(KEYED, SOURCES, rename=rename)


@pytest.mark.parametrize(
    ("section", "entry"),
    [
        ("dimensions", {"connection_unit": {}}),
        ("parameters", {"connection_bus": {"dims": ["unit"]}}),
        ("variables", {"connection_unit": {"dims": ["unit"]}}),
    ],
)
def test_a_declaration_may_take_an_underscored_member_name(
    section: str, entry: dict[str, Any]
) -> None:
    spec = {**KEYED, section: {**KEYED[section], **entry}}
    sources = {**SOURCES, "connection_unit": ["c1"], "connection_bus": 1.0}
    assert Model.from_spec(spec, sources).variables


def test_a_fold_over_another_table_of_a_dimension_with_members_is_refused() -> None:
    m = solved(KEYED, SOURCES)
    reordered = {**SOURCES, "connection": CONNECTION.iloc[::-1]}
    with pytest.raises(SpecDataError, match="lies on other 'connection' tuples"):
        evaluate(KEYED, m, "share", sources=reordered)


def test_synthetic_sources_list_a_strict_subset_of_the_combinations() -> None:
    sources = synthetic_sources(KEYED, n=3)
    assert len(sources["connection"]) == 5, "every other of the 3 x 3 combinations"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Model.from_spec({**KEYED, "constraints": {}}, sources)
    assert m.variables["flow"].sizes["connection"] == 5


@pytest.mark.parametrize(
    ("spec", "dropped", "fragment"),
    [
        pytest.param(
            {
                "dimensions": KEYED["dimensions"],
                "variables": {
                    "x": {
                        "dims": ["bus", "unit"],
                        "where": f"at(connection[unit] == 'u1', {SPREAD})",
                    }
                },
            },
            "connection",
            "dimension 'connection' has no index",
            id="a-dimension-with-members-read-only-by-a-condition",
        ),
        pytest.param(
            {"dimensions": KEYED["dimensions"], "parameters": {"p": {"dims": ["bus"]}}},
            "unit",
            "dimension 'unit' has no index",
            id="a-member-of-a-given-dimension-with-members",
        ),
    ],
)
def test_a_dimension_without_its_source_is_refused(
    spec: dict[str, Any], dropped: str, fragment: str
) -> None:
    sources = {k: v for k, v in {**SOURCES, "bus": BUS}.items() if k != dropped}
    with pytest.raises(SpecDataError, match=fragment):
        Model.from_spec(spec, sources)


def test_an_empty_dimension_with_members_over_an_int_member_rebuilds_from_its_stored_data() -> (
    None
):
    spec = {
        "dimensions": {
            "unit": {"dtype": "int"},
            "bus": {},
            "connection": {"over": ["unit", "bus"], "missing": "absent"},
        },
        "variables": {"flow": {"dims": ["connection"]}},
    }
    empty = pd.DataFrame(
        {"unit": pd.Series([], dtype=int), "bus": pd.Series([], dtype=object)}
    )
    m = Model.from_spec(
        spec, {"unit": [1, 2], "bus": BUS, "connection": empty}, store=True
    )
    rebuilt = Model.from_spec(spec, m.parameters, store=True)
    assert rebuilt.variables["flow"].sizes["connection"] == 0


JOINED = """
dimensions:
  unit: {}
  port: {}
  bus: {}
  period: {dtype: int, ordered: true}
  from_unit: {alias: unit}
  connection: {over: [unit, port], missing: absent}
  assignment: {over: [unit, period], missing: absent}
  feed: {over: [from_unit, unit], missing: absent}
mappings:
  connection: {bus: {dim: bus}}
parameters:
  capacity: {dims: [unit]}
  load: {dims: [bus]}
  big: {dims: [connection], dtype: bool}
  share: {dims: [feed]}
variables:
  sent: {dims: [connection], bounds: {lower: 0, upper: "at(capacity, by=connection[unit])"}}
  busy: {dims: [assignment], bounds: {lower: 0, upper: 1}}
  moved: {dims: [connection, period], bounds: {lower: 0}}
  made: {dims: [unit], bounds: {lower: 0}}
constraints:
  balance:
    dims: [bus]
    expression: sum(sent, over=connection, by=connection[bus]) == load
  carry:
    dims: [assignment]
    expression: busy >= at(shift(at(busy, by=assignment[unit, period]), along=period, offset=1), by=assignment[unit, period])
  inner:
    dims: [unit, port, period]
    expression: at(sent, by=connection[unit, port]) + at(busy, by=assignment[unit, period]) <= 1
  only_when_busy:
    dims: [connection, period]
    expression: moved <= at(at(busy, by=assignment[unit, period]), by=connection[unit])
  left:
    dims: [connection, period]
    expression: moved <= at(sum(busy, over=assignment, by=assignment[unit, period]), by=connection[unit])
  fed:
    dims: [unit]
    expression: made == sum(share * at(at(made, by=from_unit[unit]), by=feed[from_unit]), over=feed, by=feed[unit])
  sized:
    dims: [unit, port]
    expression: at(sent, by=connection[unit, port]) <= limit
  metered:
    dims: [unit, port]
    expression: at(sent, by=connection[unit, port], missing=0) <= 1
  capped:
    dims: [unit]
    expression: made <= sum(at(at(capacity, by=connection[unit]), by=connection[unit, port], missing=7), over=port)
expressions:
  limit:
    dims: [unit, port]
    cases:
      large: {when: "at(big, by=connection[unit, port])", expression: "2 * at(at(capacity, by=connection[unit]), by=connection[unit, port])"}
      small: {when: "at(NOT big, by=connection[unit, port])", expression: "1"}
    otherwise: 0
objective:
  expression: sum(sent) + sum(moved) + sum(made)
"""
JOINED_SOURCES: dict[str, Any] = {
    "unit": ["u1", "u2"],
    "port": ["p1", "p2"],
    "bus": ["b1", "b2"],
    "period": [0, 1, 2],
    "connection": pd.DataFrame(
        {"unit": ["u1", "u1", "u2"], "port": ["p1", "p2", "p1"]}
    ),
    "connection.bus": pd.DataFrame(
        {
            "unit": ["u1", "u1", "u2"],
            "port": ["p1", "p2", "p1"],
            "bus": ["b1", "b2", "b2"],
        }
    ),
    "assignment": pd.DataFrame({"unit": ["u1", "u1", "u2"], "period": [0, 1, 1]}),
    "feed": pd.DataFrame({"from_unit": ["u1"], "unit": ["u2"]}),
    "capacity": pd.DataFrame({"unit": ["u1", "u2"], "capacity": [10.0, 5.0]}),
    "load": pd.DataFrame({"bus": ["b1", "b2"], "load": [1.0, 2.0]}),
    "big": pd.DataFrame(
        {
            "unit": ["u1", "u1", "u2"],
            "port": ["p1", "p2", "p1"],
            "big": [True, False, True],
        }
    ),
    "share": pd.DataFrame({"from_unit": ["u1"], "unit": ["u2"], "share": [0.5]}),
}


@pytest.mark.parametrize("build", BUILDERS)
def test_spreads_state_the_joins_of_dimensions_that_share_a_member(
    build: Callable[..., Model],
) -> None:
    m = build(JOINED, JOINED_SOURCES)
    rows = Counter(name for (name, _), *_ in _problem(m))
    assert rows == {
        "balance": 2,
        "carry": 1,
        "inner": 5,
        "only_when_busy": 5,
        "left": 9,
        "fed": 2,
        "sized": 3,
        "metered": 3,
        "capped": 2,
    }
    assert m.variables["sent"].upper.values.tolist() == [10.0, 10.0, 5.0]
    sized = [rhs for (name, _), _, rhs, _ in _problem(m) if name == "sized"]
    assert sorted(sized) == [1.0, 10.0, 20.0]
    capped = [rhs for (name, _), _, rhs, _ in _problem(m) if name == "capped"]
    assert sorted(capped) == [12.0, 20.0]
    assert int((m.constraints["metered"].labels != -1).sum()) == 4
    fed = m.constraints["fed"].sel(unit="u2")
    assert sorted(fed.coeffs.values[fed.vars.values >= 0].tolist()) == [-0.5, 1.0]


def test_the_term_path_and_the_eager_path_build_the_same_joins() -> None:
    built = _problem(Model.from_spec(JOINED, JOINED_SOURCES))
    assert built == _problem(eager(JOINED, JOINED_SOURCES))


def test_a_mapping_of_a_dimension_with_members_rebuilds_from_its_stored_data() -> None:
    m = Model.from_spec(JOINED, JOINED_SOURCES, store=True)
    assert "connection.bus" in m.parameters.coords
    assert "share" in m.parameters.data_vars
    rebuilt = Model.from_spec(JOINED, m.parameters)
    assert _problem(rebuilt) == _problem(m)


PICKED = """
dimensions:
  unit: {}
  bus: {}
  zone: {}
  connection: {over: [unit, bus], missing: absent}
mappings:
  zone: {connection: {dim: connection}}
variables:
  flow: {dims: [connection], bounds: {lower: 0}}
constraints:
  cap:
    dims: [zone]
    expression: at(flow, by=zone[connection]) <= 1
objective:
  expression: sum(flow)
"""
PICKED_SOURCES: dict[str, Any] = {
    "unit": UNIT,
    "bus": BUS,
    "zone": ["z1", "z2"],
    "zone.connection": pd.DataFrame(
        {"zone": ["z1", "z2"], "unit": ["u2", "u1"], "bus": ["b2", "b1"]}
    ),
    "connection": CONNECTION,
}


@pytest.mark.parametrize("role", ["connection", "main"])
def test_a_mapping_into_a_dimension_with_members_picks_its_tuples_and_rebuilds(
    role: str,
) -> None:
    spec = PICKED.replace("{connection: {dim", f"{{{role}: {{dim").replace(
        "zone[connection]", f"zone[{role}]"
    )
    sources = {**PICKED_SOURCES, f"zone.{role}": PICKED_SOURCES["zone.connection"]}
    m = Model.from_spec(spec, sources, store=True)
    rows = {at: terms for at, _, _, terms in _problem(m)}
    flow = ("flow", (("bus", "b2"), ("unit", "u2")))
    assert rows[("cap", (("zone", "z1"),))] == {(flow, 1.0)}
    assert _problem(Model.from_spec(spec, m.parameters)) == _problem(m)


@pytest.mark.parametrize(
    ("spec", "sources"),
    [
        pytest.param(KEYED, SOURCES, id="keyed"),
        pytest.param(JOINED, JOINED_SOURCES, id="joined"),
        pytest.param(PICKED, PICKED_SOURCES, id="picked"),
    ],
)
def test_a_model_over_a_dimension_with_members_round_trips_through_netcdf(
    spec: Any, sources: dict[str, Any], tmp_path: Path
) -> None:
    m = Model.from_spec(spec, sources, store=True)
    m.to_netcdf(tmp_path / "model.nc")
    restored = read_netcdf(tmp_path / "model.nc")
    assert _problem(restored) == _problem(m)
    assert _problem(Model.from_spec(spec, restored.parameters)) == _problem(m)


def test_stored_data_without_the_member_coordinates_is_refused() -> None:
    stored = Model.from_spec(KEYED, SOURCES, store=True).parameters
    with pytest.raises(
        SpecDataError, match=r"without the coordinate\(s\) \['connection\.unit'\]"
    ):
        Model.from_spec(KEYED, stored.drop_vars("connection.unit"))


def test_synthetic_sources_give_an_alias_no_source_and_a_mapping_its_own() -> None:
    sources = synthetic_sources(JOINED, n=3)
    assert "from_unit" not in sources
    assert list(sources["connection"].columns) == ["port", "unit"]
    assert list(sources["connection.bus"].columns) == ["port", "unit", "bus"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Model.from_spec(JOINED, sources)
    assert m.variables["sent"].sizes["connection"] == 5


@pytest.mark.parametrize(
    ("spec", "patch", "fragment"),
    [
        pytest.param(
            JOINED.replace("over: [unit, port], missing: absent", "over: [unit, port]"),
            {},
            "lists 3 of the 4 combinations of ['port', 'unit']",
            id="a-combination-left-out-by-default",
        ),
        pytest.param(
            JOINED,
            {"from_unit": ["u1"]},
            "an alias reads no labels of its own",
            id="other-labels-for-an-alias",
        ),
        pytest.param(
            JOINED,
            {"connection": JOINED_SOURCES["connection"].replace("u2", "u1")},
            "lists ('p1', 'u1') more than once",
            id="a-tuple-twice",
        ),
        pytest.param(
            JOINED,
            {"connection.bus": JOINED_SOURCES["connection.bus"].replace("b2", "b9")},
            "maps labels to value(s) in 'bus' that are not 'bus' labels: 'b9'",
            id="a-mapping-label-its-dimension-lacks",
        ),
        pytest.param(
            JOINED,
            {"connection.bus": JOINED_SOURCES["connection.bus"].replace("p2", "p9")},
            "has label(s) in member 'port' that are not coordinates of it: 'p9'",
            id="a-mapping-row-at-a-label-its-subject-lacks",
        ),
        pytest.param(
            JOINED,
            {"connection.bus": JOINED_SOURCES["connection.bus"].iloc[[0, 1]]},
            "gives no label to 1 label(s) of 'connection': connection=('p1', 'u2')",
            id="a-tuple-the-mapping-leaves-out-under-missing-refused",
        ),
        pytest.param(
            "dimensions: {unit: {}, port: {}, connection: {over: [unit, port], missing: absent}}\n"
            "mappings: {unit: {main: {dim: connection}}}",
            {},
            "Two of them share a name",
            id="a-mapping-into-a-dimension-with-members-sharing-a-member-with-its-subject",
        ),
    ],
)
def test_data_a_join_cannot_take_is_refused(
    spec: str, patch: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(SpecDataError) as caught:
        Model.from_spec(spec, {**JOINED_SOURCES, **patch})
    assert fragment in str(caught.value)
