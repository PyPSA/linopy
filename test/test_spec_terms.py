"""
The term path of a sparse build, :mod:`linopy.spec.terms`: it builds the
model the eager evaluator builds, which takes over wherever the term path does
not cover a declaration.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xarray as xr

pytest.importorskip("mathspec")

from spec_helpers import (  # noqa: E402
    CURVE_DATA,
    CURVE_SPEC,
    DISPATCH_DATA,
    FULL_X,
    FULL_Y,
    MASKED_CURVE_SPEC,
    RAGGED_X,
    RAGGED_Y,
    TT,
    eager,
    needs_examples,
    with_,
    yaml_dict,
)
from test_spec_builder import (  # noqa: E402
    ABSENT_DATA,
    ABSENT_SPEC,
    BESIDE_A_VACATED_SHIFT,
    EXAMPLES,
    FULL_C,
    FULL_W,
    NAMED_WX,
    SPARSE_SPEC,
    ZONED_SPEC,
    T,
    example,
    zoned_sources,
)
from test_spec_operators import (  # noqa: E402
    JOIN_SUMS,
    OPERATOR_DATA,
    TABLE_DATA,
    operator_spec,
    tables_spec,
)

from linopy import LinearExpression, Model, QuadraticExpression  # noqa: E402
from linopy.spec import SpecDataError, terms  # noqa: E402
from linopy.testing import (  # noqa: E402
    assert_conequal,
    assert_equivalent,
    assert_quadequal,
    assert_varequal,
    synthetic_sources,
)


def assert_alike(
    a: LinearExpression | QuadraticExpression,
    b: LinearExpression | QuadraticExpression,
) -> None:
    if isinstance(a, LinearExpression) and isinstance(b, LinearExpression):
        assert_equivalent(a, b)
    else:
        assert_quadequal(a, b)


def assert_built_alike(spec: Any, data: dict[str, Any]) -> None:
    """
    *spec* built on the term path and on the eager path, equal as the solver
    reads it: the term path spreads a term onto the nonzero entries of a factor
    only, so it holds no term of coefficient zero where the eager path does.
    """
    reference = eager(spec, data)
    built = Model.from_spec(spec, data)
    assert list(built.variables) == list(reference.variables)
    for name in reference.variables:
        assert_varequal(built.variables[name], reference.variables[name])
    assert list(built.constraints) == list(reference.constraints)
    for name in reference.constraints:
        con = reference.constraints[name]
        assert_conequal(built.constraints[name], con, strict=False)
        xr.testing.assert_equal(built.constraints[name].labels, con.labels)
    assert list(built.expressions) == list(reference.expressions)
    for name, expression in reference.expressions.items():
        assert_alike(built.expressions[name], expression)
    assert_alike(built.objective.expression, reference.objective.expression)
    assert built.objective.sense == reference.objective.sense


@pytest.fixture
def tables(monkeypatch: pytest.MonkeyPatch) -> list[terms.Table]:
    """The tables the term path turns into expressions."""
    made: list[terms.Table] = []
    materialised = terms.materialised

    def recorded(table: terms.Table, *args: Any) -> Any:
        made.append(table)
        return materialised(table, *args)

    monkeypatch.setattr(terms, "materialised", recorded)
    return made


SPARSE_DATA = {"t": T, "w": FULL_W, "c": FULL_C}
PROGRAMS: dict[str, tuple[Any, dict[str, Any]]] = {
    "dispatch": (yaml_dict(), DISPATCH_DATA),
    "curve": (CURVE_SPEC, {**CURVE_DATA, "bp_x": FULL_X, "bp_y": FULL_Y}),
    "ragged-curve": (
        MASKED_CURVE_SPEC,
        {**CURVE_DATA, "bp_x": RAGGED_X, "bp_y": RAGGED_Y},
    ),
    "operators": (operator_spec(), OPERATOR_DATA),
    "tables": (tables_spec(), TABLE_DATA),
    **{f"join-sum-{k}": v for k, v in JOIN_SUMS.items()},
    "sparse": (SPARSE_SPEC, SPARSE_DATA),
    "named-expression": (NAMED_WX, SPARSE_DATA),
    "beside-a-vacated-shift": (BESIDE_A_VACATED_SHIFT, SPARSE_DATA),
    "absent-rows": (
        with_(
            ABSENT_SPEC,
            constraints={"cap": {"dims": ["t"], "expression": "a * x <= 5"}},
        ),
        ABSENT_DATA,
    ),
}


@pytest.mark.parametrize(("spec", "data"), PROGRAMS.values(), ids=list(PROGRAMS))
def test_the_term_path_builds_the_model_the_eager_path_builds(
    spec: Any, data: dict[str, Any]
) -> None:
    assert_built_alike(spec, data)


@needs_examples
@pytest.mark.parametrize("path", [example(p) for p in EXAMPLES])
def test_every_mathspec_example_builds_alike_on_both_paths(path: Path) -> None:
    assert_built_alike(path, synthetic_sources(path))


E = pd.Index(["e1", "e2", "e3"], name="e")
G = pd.Index(["north", "south"], name="g")
Q = xr.DataArray(
    [[1.0, 0.0, 2.0, 3.0], [0.0, 0.0, 4.0, 5.0], [6.0, 7.0, np.nan, 8.0]],
    coords=[E, TT],
)
DATA: dict[str, Any] = {
    "t": TT,
    "e": E,
    "e.g": pd.DataFrame({"e": E, "g": ["north", "north", "south"]}),
    "g": G,
    "p": xr.DataArray([2.0, 4.0, 8.0], coords=[E]),
    "q": Q,
    "lag": xr.DataArray([0, 1, 2], coords=[E]),
    "w": xr.DataArray([[1.0, 2.0, np.nan, 4.0], [5.0, 6.0, 7.0, 8.0]], coords=[G, TT]),
}


def row(dims: list[str], expression: str) -> dict[str, Any]:
    """A program of one constraint ``row`` over *dims*, beside a linear objective."""
    return {
        "dimensions": {
            "t": {"dtype": "int", "ordered": True},
            "e": {"dtype": "str"},
            "g": {"dtype": "str"},
        },
        "mappings": {"e": {"g": {"dim": "g"}}},
        "parameters": {
            "p": {"dims": ["e"]},
            "q": {"dims": ["e", "t"], "missing": "absent"},
            "w": {"dims": ["g", "t"], "missing": "absent"},
            "lag": {"dims": ["e"], "dtype": "int"},
        },
        "variables": {
            "x": {"dims": ["e"], "bounds": {"lower": 0}},
            "y": {"dims": ["e", "t"], "where": "q > 0", "bounds": {"lower": 0}},
            "z": {"dims": ["g", "t"], "bounds": {"lower": 0}},
            "u": {"dims": ["e", "t"], "bounds": {"lower": 0}},
        },
        "constraints": {"row": {"dims": dims, "expression": expression}},
        "objective": {"sense": "minimize", "expression": "sum(p * x) + sum(q * y)"},
    }


ROWS: dict[str, tuple[list[str], str]] = {
    "a-number-times-a-term": (["e"], "3 * x - x <= 1"),
    "a-term-over-data": (["e", "t"], "y / p + x / 4 <= 1"),
    "a-sum-of-a-term-without-the-dimension": (["e"], "sum(x + y, over=t) <= 1"),
    "a-factor-over-a-dimension-the-term-lacks": (["e", "t"], "q * x + y <= 1"),
    "a-factor-with-a-hole-summed": (["e"], "sum(q * y + 1, over=t) <= 1"),
    "a-sum-over-everything": ([], "sum(p * y) <= 1"),
    "a-grouped-sum": (["g", "t"], "sum(p * y, over=e, by=e[g]) + z <= 1"),
    "a-grouped-sum-of-a-broadcast-term": (
        ["g", "t"],
        "sum(x + q, over=e, by=e[g]) + z <= 1",
    ),
    "a-lookup-of-a-term": (["e", "t"], "y <= at(2 * z, by=e[g])"),
    "a-lookup-of-data-beside-a-term": (
        ["e"],
        "sum(u * at(w, by=e[g]), over=t) <= 1",
    ),
    "a-lookup-of-data-beside-a-term-and-a-constant": (
        ["e"],
        "sum((y + 1) * at(w, by=e[g]), over=t) <= 1",
    ),
    "a-lookup-of-a-term-with-a-constant": (
        ["e", "t"],
        "y <= at(2 * z + 1, by=e[g])",
    ),
    "a-lookup-of-data-summed-over-the-key": (
        ["t"],
        "sum(u * at(w, by=e[g]), over=e) + sum(z, over=g) <= 1",
    ),
    "a-shift": (["e", "t"], "y - shift(y, along=t, offset=1) <= 1"),
    "a-shift-with-an-edge-value": (
        ["e", "t"],
        "y - shift(y + 1, along=t, offset=lag, edge=0) <= 1",
    ),
    "a-wrapped-shift-of-a-term-without-the-axis": (
        ["e", "t"],
        "y <= shift(p * x + y, along=t, offset=1, edge='wrap')",
    ),
    "a-lookup-of-a-term-over-the-key": (["e", "t"], "at(z + x, by=e[g]) <= 1"),
}


@pytest.mark.parametrize("dense_keys", [terms.DENSE_KEYS, 0], ids=["dense", "sorted"])
@pytest.mark.parametrize(("dims", "expression"), ROWS.values(), ids=list(ROWS))
def test_a_row_from_term_tables_is_the_row_the_eager_path_builds(
    tables: list[terms.Table],
    monkeypatch: pytest.MonkeyPatch,
    dense_keys: int,
    dims: list[str],
    expression: str,
) -> None:
    monkeypatch.setattr(terms, "DENSE_KEYS", dense_keys)
    assert_built_alike(row(dims, expression), DATA)
    assert len(tables) == 2


ZONED_TERMS = with_(
    ZONED_SPEC,
    constraints={
        "k": {"dims": ["g"], "expression": "at(price, by=g[b]) * x <= 1"},
        "s": {"dims": ["b"], "expression": "sum(x + 1, over=g, by=g[b]) <= 10"},
        "q": {"dims": ["g"], "expression": "at(y, by=g[b]) <= 1"},
    },
)


@pytest.mark.parametrize("lib", ["pandas", "polars"])
def test_tz_aware_mapping_labels_build_on_the_term_path(
    tables: list[terms.Table], lib: str
) -> None:
    convert = pl.from_pandas if lib == "polars" else (lambda f: f)
    data = zoned_sources("UTC", convert)
    assert_built_alike(ZONED_TERMS, data)
    assert len(tables) == 4
    m = Model.from_spec(ZONED_TERMS, data)
    assert m.constraints["k"].lhs.coeffs.values.tolist() == [[3.0], [1.0], [2.0]]
    assert m.constraints["s"].lhs.vars.values.tolist() == [[1], [2], [0]]
    assert m.constraints["s"].rhs.values.tolist() == [9.0, 9.0, 9.0]
    assert m.constraints["q"].lhs.vars.values.tolist() == [[5], [3], [4]]


EAGER: dict[str, dict[str, Any]] = {
    "a-window-sum": row(["e", "t"], "sum_back(y, along=t, window=2) + x <= 1"),
    "a-product-of-two-terms": with_(
        row(["e"], "x <= 1"),
        objective={"sense": "minimize", "expression": "sum(x * x)"},
    ),
    "a-right-side-over-a-dimension-the-left-lacks": row(["e", "t"], "x <= q * y"),
}


@pytest.mark.parametrize("spec", EAGER.values(), ids=list(EAGER))
def test_a_row_the_term_path_does_not_cover_builds_on_the_eager_path(
    spec: dict[str, Any],
) -> None:
    assert_built_alike(spec, DATA)


def test_eager_only_leaves_a_build_in_another_thread_on_the_term_path() -> None:
    with terms.eager_only(), ThreadPoolExecutor(1) as pool:
        assert pool.submit(terms.active).result()
        assert not terms.active()
    assert terms.active()


@pytest.mark.parametrize(
    "expression",
    ["q * x <= 1", "q * x >= u - 1", "0 * q * x <= 1"],
    ids=["alone", "beside-a-term", "everywhere"],
)
def test_a_row_of_zero_weights_builds_alike_on_both_paths(expression: str) -> None:
    """The term path drops a zero weight the eager path keeps, which leaves the row constant on one path only."""
    assert_built_alike(row(["e", "t"], expression), DATA)


@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_a_constant_a_lookup_scales_past_the_float_range_is_refused_on_both_paths(
    build: Callable[..., Model],
) -> None:
    with pytest.raises(
        SpecDataError,
        match=r"constraint 'row': the multiply of 'w' is not finite at e='e1', t=1",
    ):
        build(row(["e", "t"], "(u + 1e308) * at(w, by=e[g]) <= 1"), DATA)


@pytest.mark.parametrize("build", [Model.from_spec, eager], ids=["terms", "eager"])
def test_a_row_of_zero_weights_that_does_not_hold_is_refused_on_both_paths(
    build: Callable[..., Model],
) -> None:
    with pytest.raises(
        SpecDataError,
        match=r"constraint 'row': 3 row\(s\).*at e='e1', t=1;.*which reads 0 >= 1",
    ):
        build(row(["e", "t"], "q * x >= 1"), DATA)
