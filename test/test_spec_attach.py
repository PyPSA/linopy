"""Binding user data to a mathspec program."""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xarray as xr

pytest.importorskip("mathspec")

from arrow_helpers import ArrowStream  # noqa: E402
from spec_helpers import table, with_  # noqa: E402

from linopy.spec import SpecDataError  # noqa: E402
from linopy.spec.api import lower  # noqa: E402
from linopy.spec.attach import Attached, attach, fill  # noqa: E402

SPEC: dict[str, Any] = {
    "dimensions": {
        "f": {"dtype": "str"},
        "t": {"dtype": "int", "ordered": True},
        "g": {"dtype": "str"},
    },
    "parameters": {
        "cost": {"dims": ["f"], "missing": "absent"},
        "cap": {"dims": ["f", "t"], "missing": "absent"},
        "flag": {"dims": ["f"], "dtype": "bool", "missing": "absent"},
        "rate": {"dims": []},
        "lead": {"dims": ["f"], "dtype": "int", "missing": "absent"},
    },
    "variables": {
        "x": {
            "dims": ["f", "t"],
            "where": "flag",
            "bounds": {"lower": 0, "upper": "cap"},
        }
    },
    "constraints": {
        "k": {"dims": ["t"], "expression": "sum(x, over=f) <= 10"},
        "s": {
            "dims": ["f", "t"],
            "expression": "shift(x, along=t, offset=lead, edge=0) >= 0",
        },
    },
    "objective": {"sense": "maximize", "expression": "sum(x * cost)"},
    "expressions": {
        "spend": "sum(x * cost, over=t)",
        "total": "sum(spend, over=f) * rate",
    },
}

F = pd.Index(["b", "a", "c"], name="f")
T = pd.Index([0, 1, 2], name="t")
CAP = xr.DataArray(np.arange(9.0).reshape(3, 3), coords={"f": F, "t": T}, name="cap")
COST = pd.Series([1.0, 2.0, 3.0], index=F)
CAP_TABLE = table(CAP.to_series(), "cap")
COST_TABLE = table(COST, "cost")

DUP_ROWS = pd.DataFrame({"f": ["a", "a", "b"], "cost": [1.0, 9.0, 2.0]})
DEEP_INDEX = pd.MultiIndex.from_tuples([("a", 0), ("b", 0)], names=["f", "k"])


def polars(frame: pd.DataFrame) -> pl.DataFrame:
    """*frame* as a polars DataFrame."""
    return pl.DataFrame({str(c): frame[c].tolist() for c in frame.columns})


def sources_from(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> dict[str, Any]:
    """*base* with *override* applied; a ``None`` value drops the key instead."""
    merged = {**base, **override}
    for key, value in override.items():
        if value is None:
            merged.pop(key)
    return merged


@pytest.fixture(scope="module")
def program() -> Any:
    return lower(SPEC)


@pytest.fixture
def good() -> dict[str, Any]:
    return {
        "f": list(F),
        "t": list(T),
        "g": ["n", "e"],
        "cost": COST_TABLE,
        "cap": CAP,
        "flag": pd.DataFrame({"f": F, "flag": [True, False, True]}),
        "rate": 0.5,
        "lead": pd.DataFrame({"f": F, "lead": [1, 0, 1]}),
    }


def filled(attached: Attached, name: str) -> xr.DataArray:
    return fill(attached.program, name, attached.read(name), attached.tables)


def read_all(
    program: Any, sources: Mapping[str, Any] | xr.Dataset
) -> list[xr.DataArray]:
    attached = attach(program, sources)
    return [filled(attached, name) for name in program.parameters]


CAP_SHAPES = {
    "dataarray": CAP,
    "dataarray-transposed": CAP.transpose("t", "f"),
    "table": CAP_TABLE,
    "table-columns-reordered": CAP_TABLE[["cap", "t", "f"]],
    "table-dims-reordered": table(CAP.transpose("t", "f").to_series(), "cap"),
    "table-unnamed-index": CAP_TABLE.set_axis(range(10, 19)),
    "polars-table": polars(CAP_TABLE),
    "arrow-table": ArrowStream(polars(CAP_TABLE)),
}


@pytest.mark.parametrize("cap", CAP_SHAPES.values(), ids=CAP_SHAPES.keys())
def test_rank_two_shapes_attach_alike(
    program: Any, good: dict[str, Any], cap: Any
) -> None:
    got = filled(attach(program, {**good, "cap": cap}), "cap")
    xr.testing.assert_equal(got, CAP)
    assert got.dims == ("f", "t")


COST_SHAPES = {
    "table": COST_TABLE,
    "dataarray": xr.DataArray(COST),
    "whole-numbers": table(COST.astype(int), "cost"),
    "polars-table": polars(COST_TABLE),
    "polars-whole-numbers": polars(table(COST.astype(int), "cost")),
    "arrow-table": ArrowStream(polars(COST_TABLE)),
    "polars-decimal": polars(COST_TABLE).cast({"cost": pl.Decimal(10, 2)}),
}


@pytest.mark.parametrize("cost", COST_SHAPES.values(), ids=COST_SHAPES.keys())
def test_rank_one_shapes_attach_alike(
    program: Any, good: dict[str, Any], cost: Any
) -> None:
    got = filled(attach(program, {**good, "cost": cost}), "cost")
    xr.testing.assert_equal(got, xr.DataArray(COST, name="cost"))


def test_a_table_leaving_a_coordinate_out_has_a_missing_row(
    program: Any, good: dict[str, Any]
) -> None:
    diagonal = pd.DataFrame({"f": list(F), "t": list(T), "cap": [1.0, 2.0, 3.0]})
    values, present = attach(program, {**good, "cap": diagonal}).read("cap")
    np.testing.assert_array_equal(present.values, np.eye(3, dtype=bool))
    np.testing.assert_array_equal(np.diag(values.values), [1.0, 2.0, 3.0])


DIMENSION_SHAPES = {
    "index": F,
    "list": list(F),
    "tuple": tuple(F),
    "ndarray": F.to_numpy(),
    "series": pd.Series(F),
    "polars-series": pl.Series("f", list(F)),
    "pandas-table": pd.DataFrame({"f": F}),
    "polars-table": pl.DataFrame({"f": list(F)}),
    "arrow-table": ArrowStream(pl.DataFrame({"f": list(F)})),
}


@pytest.mark.parametrize("f", DIMENSION_SHAPES.values(), ids=DIMENSION_SHAPES.keys())
def test_dimension_shapes_keep_source_order(
    program: Any, good: dict[str, Any], f: Any
) -> None:
    coords = attach(program, {**good, "f": f}).coords
    assert coords["f"].tolist() == ["b", "a", "c"]
    assert coords["f"].name == "f"
    assert list(coords) == ["f", "g", "t"]


@pytest.mark.parametrize("wrap", [ArrowStream, lambda f: f], ids=["arrow", "polars"])
def test_an_empty_dimension_reads_an_empty_table(wrap: Callable[[Any], Any]) -> None:
    spec = {
        "dimensions": {"e": {}, "c": {}},
        "mappings": {"c": {"e": {"dim": "e", "missing": "absent"}}},
    }
    empty = pl.Series([], dtype=pl.String)
    labels = wrap(pl.DataFrame({"c": empty}))
    rows = wrap(pl.DataFrame({"c": empty, "e": empty}))
    attached = attach(lower(spec), {"e": ["a"], "c": labels, "c.e": rows})
    assert attached.coords["c"].empty
    assert attached.tables["c"].column("e").size == 0


def test_a_table_column_gives_a_dimension_through_unique(
    program: Any, good: dict[str, Any]
) -> None:
    column = pd.Series(["b", "a", "b", "c", "a"])
    for labels in (
        column.unique(),
        pl.Series(column.tolist()).unique(maintain_order=True),
    ):
        assert attach(program, {**good, "f": labels}).coords["f"].tolist() == list(F)


def arrow_strings() -> Any:
    return pd.array(list(F), dtype=pd.StringDtype("pyarrow"))


DIMENSION_SOURCES: dict[str, tuple[str, Callable[[], Any], list[Any]]] = {
    "string-python": ("f", lambda: pd.array(list(F), dtype="string"), list(F)),
    "string-pyarrow": ("f", arrow_strings, list(F)),
    "categorical": ("f", lambda: pd.Categorical(list(F)), list(F)),
    "masked-int": ("t", lambda: pd.array(list(T), dtype="Int64"), list(T)),
    "polars-int": ("t", lambda: pl.Series("t", list(T)), list(T)),
}


@pytest.mark.parametrize("case", DIMENSION_SOURCES)
def test_dimension_sources_beyond_sequences(
    program: Any, good: dict[str, Any], case: str
) -> None:
    dim, make, expected = DIMENSION_SOURCES[case]
    attached = attach(program, {**good, dim: make()})
    assert attached.coords[dim].tolist() == expected
    xr.testing.assert_equal(filled(attached, "cap"), CAP.sel({dim: expected}))


G = ["w", "s", "h"]
G_TABLE = pd.DataFrame({"g": G, "b": ["n", "e", "n"]})
MAPPING_SPEC: dict[str, Any] = {
    "dimensions": {"g": {}, "b": {"dtype": "str"}},
    "mappings": {"g": {"b": {"dim": "b"}}},
    "parameters": {"p_max": {"dims": ["g"]}},
    "variables": {"x": {"dims": ["g"], "bounds": {"lower": 0, "upper": "p_max"}}},
    "constraints": {
        "k": {"dims": ["b"], "expression": "sum(x, over=g, by=g[b]) <= 10"}
    },
    "objective": {"sense": "maximize", "expression": "sum(x)"},
}
MAPPING_GOOD: dict[str, Any] = {
    "p_max": pd.DataFrame({"g": G, "p_max": [5.0, 5.0, 5.0]}),
    "g": G,
    "g.b": G_TABLE,
    "b": ["n", "e"],
}
PARTIAL_SPEC = with_(
    MAPPING_SPEC, mappings={"g": {"b": {"dim": "b", "missing": "absent"}}}
)


def mapping(program: Any, rows: Any) -> xr.DataArray:
    """The mapping 'b' of the dimension 'g' as *rows* gives it."""
    return attach(program, {**MAPPING_GOOD, "g.b": rows}).tables["g"].column("b")


@pytest.mark.parametrize("missing", ["absent", "refused"])
def test_a_label_without_a_row_reads_as_its_missing_says(missing: str) -> None:
    """A label a mapping gives no label is a row left out of its source, which only ``missing: absent`` admits."""
    spec = with_(MAPPING_SPEC, mappings={"g": {"b": {"dim": "b", "missing": missing}}})
    rows = G_TABLE.drop(index=1)
    if missing == "refused":
        with pytest.raises(
            SpecDataError,
            match=r"mapping 'g\.b' gives no label to 1 label\(s\) of 'g': g='s'",
        ):
            mapping(lower(spec), rows)
        return
    column = mapping(lower(spec), rows)
    assert column.dims == ("g",)
    assert column.sel(g=["w", "h"]).values.tolist() == ["n", "n"]
    assert pd.isna(column.sel(g="s").item())


MAPPING_SHAPES = {
    "table": G_TABLE,
    "table-columns-reordered": G_TABLE[["b", "g"]],
    "table-unnamed-index": G_TABLE.set_axis([7, 3, 5]),
    "polars-table": polars(G_TABLE),
    "arrow-table": ArrowStream(polars(G_TABLE)),
}


@pytest.mark.parametrize("rows", MAPPING_SHAPES.values(), ids=MAPPING_SHAPES.keys())
def test_mapping_shapes_attach_alike(rows: Any) -> None:
    attached = attach(lower(MAPPING_SPEC), {**MAPPING_GOOD, "g.b": rows})
    assert attached.coords["g"].tolist() == G
    assert attached.tables["g"].column("b").values.tolist() == ["n", "e", "n"]


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
def test_extension_strings_attach_as_numpy_objects(storage: str) -> None:
    values = pd.array(["n", "e"], dtype=pd.StringDtype(storage))
    got = mapping(lower(PARTIAL_SPEC), G_TABLE.iloc[:2].assign(b=values))
    assert got.dtype == np.dtype(object)
    assert got.values[:2].tolist() == ["n", "e"]
    assert pd.isna(got.values[2])
    assert got.sel(g=["s", "w"]).values.tolist() == ["e", "n"]


@pytest.mark.parametrize("storage", ["python", "pyarrow"])
@pytest.mark.parametrize("shape", ["table", "dataarray", "polars-table"])
def test_string_parameter_rows_attach_as_numpy_objects(
    good: dict[str, Any], storage: str, shape: str
) -> None:
    tagged = with_(
        SPEC, parameters={"tag": {"dims": ["f"], "dtype": "str", "missing": "absent"}}
    )
    series = pd.Series(["n", "e"], index=F[:2], dtype=pd.StringDtype(storage))
    shapes = {
        "table": lambda: table(series, "tag"),
        "dataarray": lambda: xr.DataArray(series),
        "polars-table": lambda: polars(table(series, "tag")),
    }
    values, present = attach(lower(tagged), {**good, "tag": shapes[shape]()}).read(
        "tag"
    )
    assert values.dtype == np.dtype(object)
    assert values.values[:2].tolist() == ["n", "e"]
    assert pd.isna(values.values[2])
    assert present.values.tolist() == [True, True, False]


def test_missing_rows_become_nan(program: Any, good: dict[str, Any]) -> None:
    sparse = {
        **good,
        "lead": pd.DataFrame({"f": ["a"], "lead": [1]}),
        "flag": pd.DataFrame({"f": ["a"], "flag": [True]}),
        "cap": CAP.sel(t=[0, 1]),
    }
    attached = attach(program, sparse)
    lead = filled(attached, "lead")
    assert lead.dtype == np.float64
    assert lead.sel(f="a").item() == 1.0
    assert lead.sel(f=["b", "c"]).isnull().all()
    flag = filled(attached, "flag")
    assert flag.dtype == np.float64
    np.testing.assert_array_equal(flag.values, [np.nan, 1.0, np.nan])
    cap = filled(attached, "cap")
    assert cap.dims == ("f", "t")
    assert cap.sel(t=2).isnull().all()


@pytest.mark.parametrize(
    "rate", [0.5, np.float64(0.5), xr.DataArray(0.5)], ids=["float", "numpy", "0-d"]
)
def test_scalar_parameter_stays_scalar(
    program: Any, good: dict[str, Any], rate: Any
) -> None:
    got = filled(attach(program, {**good, "rate": rate}), "rate")
    assert got.dims == ()
    assert got.item() == 0.5


EMPTY_SOURCES = {
    "float-table": pd.DataFrame(
        {"f": pd.Series(dtype=object), "cost": pd.Series(dtype=float)}
    ),
    "object-table": pd.DataFrame(
        {"f": pd.Series(dtype=object), "cost": pd.Series(dtype=object)}
    ),
    "polars-table": pl.DataFrame(
        {"f": pl.Series([], dtype=pl.Utf8), "cost": pl.Series([], dtype=pl.Float64)}
    ),
}


MODES_DATA: dict[str, Any] = {
    "f": ["a", "b"],
    "cost": pd.DataFrame({"f": ["a"], "cost": [1.0]}),
}


def with_missing(**missing: Any) -> Any:
    return lower(
        {
            "dimensions": {"f": {"dtype": "str"}},
            "parameters": {"cost": {"dims": ["f"], **missing}},
            "variables": {"x": {"dims": ["f"], "bounds": {"lower": 0, "upper": 1}}},
            "objective": {"sense": "maximize", "expression": "sum(x * cost)"},
        }
    )


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        ("refused", [1.0, np.nan]),
        ("absent", [1.0, np.nan]),
        (0, [1.0, 0.0]),
        (7.5, [1.0, 7.5]),
    ],
)
def test_a_missing_row_reads_the_way_missing_says(
    missing: Any, expected: list[float]
) -> None:
    attached = attach(with_missing(missing=missing), MODES_DATA)
    np.testing.assert_array_equal(filled(attached, "cost").values, expected)
    assert attached.read("cost").present.values.tolist() == [True, False]


STR_HOLE = np.array(["x", np.nan, "z"], dtype=object)
HOLES = [
    pytest.param("float", "absent", [1.0, np.nan, 3.0], id="float"),
    pytest.param("float", 0, [1.0, 0.0, 3.0], id="float-0"),
    pytest.param("int", "absent", [1.0, np.nan, 3.0], id="int"),
    pytest.param("int", 0, [1, 0, 3], id="int-0"),
    pytest.param("int", 7, [1, 7, 3], id="int-7"),
    pytest.param("bool", "absent", [1.0, np.nan, 0.0], id="bool"),
    pytest.param("bool", True, [True, True, False], id="bool-true"),
    pytest.param("str", "absent", STR_HOLE, id="str"),
]
HELD = {
    "float": [1.0, np.nan, 3.0],
    "int": [1.0, np.nan, 3.0],
    "bool": [1.0, np.nan, 0.0],
}


def grid_spec(**parameters: Any) -> Any:
    """A spec over 'f' alone with *parameters*, read from a grid or a Dataset."""
    return lower(
        {
            "dimensions": {"f": {"dtype": "str"}},
            "parameters": parameters,
            "variables": {"x": {"dims": ["f"], "bounds": {"lower": 0, "upper": 1}}},
            "objective": {"sense": "maximize", "expression": "sum(x)"},
        }
    )


ROW_DTYPES = {"float": float, "int": int, "bool": bool, "str": object}


@pytest.mark.parametrize("source", ["dataarray", "dataset", "table"])
@pytest.mark.parametrize(("dtype", "missing", "expected"), HOLES)
def test_a_hole_in_a_labelled_source_is_a_missing_row(
    dtype: str, missing: Any, expected: Any, source: str
) -> None:
    program = grid_spec(p={"dims": ["f"], "dtype": dtype, "missing": missing})
    p = xr.DataArray(HELD.get(dtype, STR_HOLE), coords={"f": F})
    rows = p.to_series().dropna().astype(ROW_DTYPES[dtype])
    sources: Any = {
        "dataarray": {"f": F, "p": p},
        "dataset": xr.Dataset({"p": p}, coords={"f": F}),
        "table": {"f": F, "p": rows.rename("p").reset_index()},
    }[source]
    attached = attach(program, sources)
    assert attached.read("p").present.values.tolist() == [True, False, True]
    got = filled(attached, "p")
    assert got.dtype == np.asarray(expected).dtype
    xr.testing.assert_equal(got, xr.DataArray(expected, coords={"f": F}))


UNSUPPORTED: dict[str, tuple[dict[str, Any], str]] = {
    "given": ({"given": {"expressions": {"e": {"dims": ["f"]}}}}, "given:"),
}


@pytest.mark.parametrize("case", UNSUPPORTED)
def test_a_program_linopy_cannot_attach_is_refused(
    good: dict[str, Any], case: str
) -> None:
    override, match = UNSUPPORTED[case]
    spec = {**SPEC, "constraints": {}, **override}
    with pytest.raises(SpecDataError, match=match):
        attach(lower(spec), good)


@pytest.mark.parametrize("cost", EMPTY_SOURCES.values(), ids=EMPTY_SOURCES.keys())
def test_empty_source_attaches_as_all_nan(
    program: Any, good: dict[str, Any], cost: Any
) -> None:
    got = filled(attach(program, {**good, "cost": cost}), "cost")
    assert got.dtype == np.float64
    assert got.isnull().all()
    assert got.indexes["f"].equals(F)


def test_missing_parameter_is_refused_when_read(
    program: Any, good: dict[str, Any]
) -> None:
    good.pop("cost")
    attached = attach(program, good)
    with pytest.raises(SpecDataError, match="no data provided for parameter 'cost'"):
        attached.read("cost")


def test_undeclared_parameter_is_refused_with_a_hint(
    program: Any, good: dict[str, Any]
) -> None:
    with pytest.raises(KeyError, match="unknown parameter 'csot'.*'cost'"):
        attach(program, good).read("csot")


EXACT_COLUMNS = r"it is read from exactly the columns"
IN_INDEX = r"indexed by \['f'\].*never in its index.*reset_index\(\)"
UNIQUE = r"\.unique\(\)"
REFUSALS = [
    pytest.param(
        {"f": ["a", "a", "b"]},
        rf"dimension 'f' lists 'a' more than once.*{UNIQUE}",
        id="duplicate-label",
    ),
    pytest.param(
        {"f": pl.Series("f", ["b", "a", "b"])},
        r"dimension 'f' lists 'b' more than once.*maintain_order=True",
        id="duplicate-label-in-a-polars-column",
    ),
    pytest.param(
        {"cost": pd.DataFrame({"f": ["a", "zz"], "cost": [1.0, 2.0]})},
        r"parameter 'cost'.*'f'.*'zz'",
        id="unknown-label",
    ),
    pytest.param(
        {"cost": pd.DataFrame({"f": ["a", None], "cost": [1.0, 2.0]})},
        r"parameter 'cost' carries 1 row\(s\) with a null label in 'f': f=",
        id="null-label",
    ),
    pytest.param(
        {"cost": pl.DataFrame({"f": [None], "cost": [1.0]})},
        r"parameter 'cost' carries 1 row\(s\) with a null label in 'f'",
        id="null-label-of-polars-dtype-null",
    ),
    pytest.param(
        {"cost": pl.DataFrame({"f": [["a"]], "cost": [1.0]})},
        r"parameter 'cost' has label\(s\) of dtype List\(String\) in dimension 'f'",
        id="list-label",
    ),
    pytest.param(
        {"cap": CAP.assign_coords(t=[0, 1, 9])},
        r"parameter 'cap'.*'t'.*\b9\b",
        id="unknown-label-dense",
    ),
    pytest.param(
        {"cap": CAP.assign_coords(t=[9, 0, 7])},
        r"not coordinates of it: 9, 7\.",
        id="unknown-labels-dense-in-source-order",
    ),
    pytest.param(
        {"cap": CAP_TABLE.assign(t=[9, 0, 7] * 3)},
        r"not coordinates of it: 9, 7\.",
        id="unknown-labels-rows-in-source-order",
    ),
    pytest.param(
        {"cap": CAP.assign_coords(t=[0.0, 1.0, 5.0])},
        r"not coordinates of it: 5\.0\.",
        id="unknown-float-label-among-matching-ones",
    ),
    pytest.param(
        {"cost": DUP_ROWS},
        r"parameter 'cost' has more than one row for a coordinate: f='a' \(2 rows\)",
        id="duplicated-coordinate-row",
    ),
    pytest.param(
        {"cap": xr.DataArray([1.0, 2.0], coords={"f": ["a", "a"]})},
        r"parameter 'cap' arrived as a DataArray over \['f'\]",
        id="dense-wrong-dims",
    ),
    pytest.param(
        {"cap": xr.DataArray(np.ones((3, 3)), coords={"f": list(F), "t": [0, 0, 1]})},
        r"parameter 'cap' has more than one row for a coordinate: t=0 \(2 rows\)",
        id="dense-duplicate-coordinate",
    ),
    pytest.param(
        {"cap": table(COST, "cap")},
        rf"parameter 'cap' arrived as a DataFrame with the columns \['f', 'cap'\], and "
        rf"{EXACT_COLUMNS} \['f', 't', 'cap'\]",
        id="table-missing-a-dim",
    ),
    pytest.param(
        {"cap": CAP_TABLE.rename(columns={"t": "q"})},
        rf"parameter 'cap'.*{EXACT_COLUMNS} \['f', 't', 'cap'\]",
        id="table-wrong-dim-column",
    ),
    pytest.param(
        {"cost": COST_TABLE.assign(note="x")},
        rf"parameter 'cost' arrived as a DataFrame with the columns "
        rf"\['f', 'cost', 'note'\], and {EXACT_COLUMNS} \['f', 'cost'\]",
        id="table-extra-column",
    ),
    pytest.param(
        {"cost": polars(COST_TABLE.assign(note="x"))},
        rf"parameter 'cost'.*{EXACT_COLUMNS} \['f', 'cost'\]",
        id="polars-table-extra-column",
    ),
    pytest.param(
        {"cost": COST_TABLE.rename(columns={"cost": "value"})},
        rf"parameter 'cost'.*\['f', 'value'\].*{EXACT_COLUMNS} \['f', 'cost'\]",
        id="value-column",
    ),
    pytest.param(
        {"cost": COST.to_frame("cost")},
        rf"parameter 'cost' arrived as a DataFrame {IN_INDEX}",
        id="dims-in-the-index",
    ),
    pytest.param(
        {"cap": CAP.to_pandas()},
        rf"parameter 'cap' arrived as a DataFrame {IN_INDEX}",
        id="wide-table",
    ),
    pytest.param(
        {"cost": COST},
        r"parameter 'cost': cannot read Series as values over \['f'\].*DataFrame "
        r"with exactly the columns \['f', 'cost'\]",
        id="series",
    ),
    pytest.param(
        {"cost": COST.to_dict()},
        r"parameter 'cost': cannot read dict",
        id="dict",
    ),
    pytest.param(
        {"cost": 2.0},
        r"parameter 'cost': cannot read float as values over \['f'\]",
        id="scalar-for-dims",
    ),
    pytest.param(
        {"rate": table(COST, "rate")},
        r"parameter 'rate' is declared with no dims.*arrived as DataFrame",
        id="table-for-scalar",
    ),
    pytest.param(
        {"rate": [0.5]},
        r"parameter 'rate' is declared with no dims.*arrived as list",
        id="list-for-scalar",
    ),
    pytest.param(
        {"lead": xr.DataArray([1.0, 0.0, 1.0], coords={"f": F})},
        r"'lead' is declared 'int'.*'float'",
        id="float-grid-without-hole-for-int",
    ),
    pytest.param(
        {"lead": xr.DataArray([1.5, np.nan, 1.0], coords={"f": F})},
        r"'lead' is declared 'int'.*1\.5 are not whole numbers",
        id="fraction-in-a-grid-with-a-hole-for-int",
    ),
    pytest.param(
        {"flag": xr.DataArray([2.0, np.nan, 1.0], coords={"f": F})},
        r"'flag' is declared 'bool'.*2\.0 are not 0 or 1",
        id="two-in-a-grid-with-a-hole-for-bool",
    ),
    pytest.param(
        {"cap": CAP.assign_coords(t=["0", "1", "2"])},
        r"parameter 'cap' has 'string' label\(s\) of dtype \w+ in dimension 't', and 't' holds "
        r"'numeric' labels: '0', '1', '2' differ in type",
        id="str-labels-on-an-int-dimension",
    ),
    pytest.param(
        {"cap": xr.DataArray(np.ones((3, 3)), dims=["f", "t"])},
        r"parameter 'cap' has no coordinate labels along 'f'",
        id="dense-without-labels",
    ),
    pytest.param(
        {"cost": pd.DataFrame({"f": ["a", "b"], "cost": [1.0, None]})},
        r"parameter 'cost' carries 1 row.*f='b'",
        id="null-row",
    ),
    pytest.param(
        {"cost": pd.DataFrame({"f": ["a", "b"], "cost": [1.0, np.nan]})},
        r"parameter 'cost' carries 1 row",
        id="nan-row",
    ),
    pytest.param(
        {"cost": pl.DataFrame({"f": ["a", "b"], "cost": [1.0, None]})},
        r"parameter 'cost' carries 1 row.*f='b'",
        id="null-in-a-polars-table",
    ),
    pytest.param(
        {"cost": [1.0, np.nan, 2.0]},
        r"parameter 'cost': cannot read list",
        id="sequence",
    ),
    pytest.param(
        {"rate": float("nan")},
        r"parameter 'rate' is one value and that value is a hole",
        id="nan-scalar",
    ),
    pytest.param(
        {"lead": pd.DataFrame({"f": F, "lead": [1.5, 0.0, 1.0]})},
        r"'lead' is declared 'int'.*'float'",
        id="float-for-int",
    ),
    pytest.param(
        {"flag": pd.DataFrame({"f": F, "flag": [1, 0, 1]})},
        r"'flag' is declared 'bool'.*'int'",
        id="int-for-bool",
    ),
    pytest.param(
        {"rate": "1.5"}, r"'rate' is declared 'float'.*'str'", id="numeric-str-scalar"
    ),
    pytest.param(
        {"rate": True},
        r"'rate' is declared 'float'.*'bool'",
        id="bool-scalar-for-float",
    ),
    pytest.param(
        {"rate": "abc"}, r"'rate' is declared 'float'.*'str'", id="str-scalar-for-float"
    ),
    pytest.param(
        {"cost": pd.DataFrame({"f": F, "cost": ["x", "y", "z"]})},
        r"'cost' is declared 'float'.*'str'",
        id="str-for-float",
    ),
    pytest.param(
        {"cost": pd.DataFrame({"f": F, "cost": pd.date_range("2030", periods=3)})},
        r"(?s)'cost' is declared 'float'.*A parameter cannot declare 'datetime'",
        id="datetime-for-float",
    ),
    pytest.param(
        {"f": None},
        rf"dimension 'f' has no index.*{UNIQUE}",
        id="missing-dimension",
    ),
    pytest.param(
        {"f": set(F)},
        r"index for dimension 'f' arrived as a set, which has no order.*sorted",
        id="dimension-set",
    ),
    pytest.param(
        {"f": frozenset(F)},
        r"index for dimension 'f' arrived as a frozenset, which has no order",
        id="dimension-frozenset",
    ),
    pytest.param(
        {"f": xr.DataArray(list(F), dims=["f"])},
        r"index for dimension 'f': cannot read labels out of DataArray",
        id="dimension-dataarray",
    ),
    pytest.param(
        {"f": {"a": 1}},
        r"index for dimension 'f': cannot read labels out of dict",
        id="dimension-shape",
    ),
    pytest.param(
        {"f": np.ones((2, 2))},
        r"index for dimension 'f' is 2-dimensional",
        id="dimension-rank",
    ),
    pytest.param(
        {"f": DEEP_INDEX},
        r"index for dimension 'f' is a MultiIndex; a spec dimension is one flat axis",
        id="dimension-multiindex",
    ),
    pytest.param(
        {"f": [("a", 0), ("b", 1)]},
        r"index for dimension 'f' is a MultiIndex",
        id="dimension-tuples",
    ),
    pytest.param(
        {"f": [1, 2, 3]},
        r"dimension 'f' is declared 'str'.*'int'",
        id="dimension-int-for-str",
    ),
    pytest.param(
        {"t": ["a", "b", "c"]},
        r"dimension 't' is declared 'int'.*'str'",
        id="dimension-str-for-int",
    ),
    pytest.param(
        {"f": [0.5, 1.5, 2.5]},
        r"(?s)'f' is declared 'str'.*A dimension cannot declare 'float': its dtype "
        r"is one of 'int', 'str', 'datetime'",
        id="dimension-float-for-str",
    ),
    pytest.param(
        {"f": pd.DataFrame({"f": F, "g": F})},
        r"dimension 'f' arrived as a DataFrame with the columns \['f', 'g'\]",
        id="dimension-two-columns",
    ),
    pytest.param(
        {"f": ArrowStream(pl.Series("f", list(F)))},
        r"index for dimension 'f': cannot read labels out of ArrowStream",
        id="dimension-arrow-array",
    ),
]


@pytest.mark.parametrize(("override", "match"), REFUSALS)
def test_malformed_data_is_refused_naming_the_symbol(
    program: Any, good: dict[str, Any], override: dict[str, Any], match: str
) -> None:
    with pytest.raises(SpecDataError, match=match):
        read_all(program, sources_from(good, override))


@pytest.mark.parametrize(
    ("override", "at"),
    [
        pytest.param(
            {"cost": pd.DataFrame({"f": F, "cost": [1.0, np.inf, 2.0]})},
            "f='a'",
            id="table",
        ),
        pytest.param(
            {"cost": pl.DataFrame({"f": list(F), "cost": [1.0, 2.0, -np.inf]})},
            "f='c'",
            id="polars-table",
        ),
        pytest.param(
            {"cost": xr.DataArray([np.inf, 1.0, np.nan], coords=[F])},
            "f='b'",
            id="grid",
        ),
        pytest.param({"rate": -np.inf}, "the only row", id="scalar"),
        pytest.param({"rate": xr.DataArray(np.inf)}, "the only row", id="0-d"),
    ],
)
def test_an_infinite_value_is_refused_like_a_hole(
    program: Any, good: dict[str, Any], override: dict[str, Any], at: str
) -> None:
    refusal = rf"holds 1 infinite value\(s\), inf or -inf, at {at}\..*missing: absent"
    with pytest.raises(SpecDataError, match=refusal):
        read_all(program, sources_from(good, override))


def test_int_labels_are_shown_as_written(program: Any, good: dict[str, Any]) -> None:
    with pytest.raises(SpecDataError, match=r"\b99\b") as error:
        read_all(program, {**good, "cap": CAP.assign_coords(t=[0, 1, 99])})
    assert "int64" not in str(error.value)


def test_dataset_is_a_source() -> None:
    program = grid_spec(cost={"dims": ["f"], "missing": "absent"}, rate={"dims": []})
    cost = xr.DataArray([1.0, np.nan, 3.0], coords={"f": F})
    from_dataset = attach(program, xr.Dataset({"cost": cost, "rate": 0.5}))
    from_mapping = attach(program, {"f": F, "cost": cost, "rate": 0.5})
    assert from_dataset.coords["f"].equals(from_mapping.coords["f"])
    for name in program.parameters:
        xr.testing.assert_equal(filled(from_dataset, name), filled(from_mapping, name))


def test_a_mapping_in_a_dataset_reads_off_the_coordinate_along_its_subject() -> None:
    b = np.array(["n", np.nan, "n"], dtype=object)
    dataset = xr.Dataset(coords={"g": G, "g.b": ("g", b), "b": ["n", "e"]})
    from_dataset = attach(lower(PARTIAL_SPEC), dataset).tables["g"]
    rows = {**MAPPING_GOOD, "g.b": G_TABLE.drop(index=1)}
    from_table = attach(lower(PARTIAL_SPEC), rows)
    xr.testing.assert_identical(
        from_dataset.column("b"), from_table.tables["g"].column("b")
    )


def test_a_dataset_without_the_coordinate_of_a_mapping_is_refused() -> None:
    dataset = xr.Dataset(coords={"g": G, "b": ["n", "e"]})
    with pytest.raises(SpecDataError, match=r"without the coordinate\(s\) \['g.b'\]"):
        attach(lower(MAPPING_SPEC), dataset)


class Unlisted(Mapping[str, Any]):
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.reads: list[str] = []

    def __getitem__(self, key: str) -> Any:
        self.reads.append(key)
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("sources must not be iterated")

    def __len__(self) -> int:
        return len(self.data)

    def keys(self) -> Any:
        return self.data.keys()


def test_sources_are_read_by_key_once_never_iterated(
    program: Any, good: dict[str, Any]
) -> None:
    source = Unlisted(good)
    read_all(program, source)
    assert Counter(source.reads) == dict.fromkeys(good, 1)


def test_an_arrow_table_is_read_once_however_often_its_parameter_is(
    program: Any, good: dict[str, Any]
) -> None:
    attached = attach(program, {**good, "cost": ArrowStream(polars(COST_TABLE))})
    first, second = (filled(attached, "cost") for _ in range(2))
    xr.testing.assert_equal(first, second)


def test_a_source_key_close_to_a_declared_name_warns(
    program: Any, good: dict[str, Any]
) -> None:
    sources = sources_from(good, {"csot": COST_TABLE, "cost": None})
    with pytest.warns(UserWarning, match=r"csot -> cost"):
        attached = attach(program, sources)
    with pytest.raises(SpecDataError, match="no data provided for parameter 'cost'"):
        attached.read("cost")


@pytest.mark.parametrize("key", ["notes", "csot"], ids=["unlike", "beside-its-name"])
def test_a_source_key_that_leaves_no_name_without_data_is_silent(
    program: Any, good: dict[str, Any], recwarn: Any, key: str
) -> None:
    attach(program, {**good, key: COST_TABLE})
    assert [w for w in recwarn if issubclass(w.category, UserWarning)] == []


def test_unreached_dimension_needs_no_source(good: dict[str, Any]) -> None:
    dimensions = {**SPEC["dimensions"], "z": {"dtype": "int"}}
    program = lower({**SPEC, "dimensions": dimensions})
    assert list(attach(program, good).coords) == ["f", "g", "t"]


@pytest.mark.parametrize(
    ("labels", "match"),
    [(["wind", "ccgt"], None), (["wind", "solar"], "'solar' that its one_of")],
)
def test_a_dimension_takes_only_the_labels_its_one_of_allows(
    labels: list[str], match: str | None
) -> None:
    program = lower(
        {
            "dimensions": {"carrier": {"one_of": ["ccgt", "ocgt", "wind"]}},
            "variables": {"x": {"dims": ["carrier"]}},
        }
    )
    if match is None:
        assert attach(program, {"carrier": labels}).coords["carrier"].tolist() == labels
        return
    with pytest.raises(SpecDataError, match=match):
        attach(program, {"carrier": labels})


def test_master_coordinate_dtype_wins(program: Any, good: dict[str, Any]) -> None:
    source = CAP.assign_coords(t=T.astype("int32"))
    got = filled(attach(program, {**good, "cap": source}), "cap")
    assert got.indexes["t"].dtype == np.int64


ACCEPTED = "accepted"
FLAG_SPEC = {
    "dimensions": {"g": {"dtype": "str"}},
    "parameters": {"active": {"dims": ["g"], "dtype": "bool"}},
    "variables": {
        "x": {"dims": ["g"], "where": "active", "bounds": {"lower": 0, "upper": 1}}
    },
    "objective": {"sense": "maximize", "expression": "sum(x)"},
}


@pytest.mark.parametrize(
    ("values", "verdict"),
    [
        pytest.param([True, False], ACCEPTED, id="a-bool-column"),
        pytest.param([1, 0], SpecDataError, id="a-1-0-int-column"),
        pytest.param([1.0, 0.0], SpecDataError, id="a-1-0-float-column"),
    ],
)
def test_a_flag_attaches_by_its_declaration(values: list[Any], verdict: Any) -> None:
    program = lower(FLAG_SPEC)
    sources = {
        "g": ["a", "b"],
        "active": pd.DataFrame({"g": ["a", "b"], "active": values}),
    }
    if verdict is ACCEPTED:
        assert filled(attach(program, sources), "active").dtype == bool
        return
    with pytest.raises(SpecDataError, match="declared 'bool'"):
        read_all(program, sources)


MAPPING_REFUSALS = [
    pytest.param(
        {"g": None, "b": None}, "dimension 'b' has no index", id="a-mapping-no-labels"
    ),
    pytest.param(
        {"g": None},
        r"dimension 'g' has no index: pass its labels under key 'g' as a pandas Index",
        id="no-labels",
    ),
    pytest.param(
        {"g.b": None},
        r"no data provided for mapping 'g\.b': pass it under key 'g\.b' as a "
        r"pandas or polars DataFrame with exactly the columns \['g', 'b'\]",
        id="no-mapping-source",
    ),
    *(
        pytest.param(
            {"g.b": shape},
            rf"mapping 'g\.b': cannot read {type(shape).__name__} as the label each "
            rf"label of 'g' maps to; pass a pandas or polars DataFrame with exactly "
            rf"the columns \['g', 'b'\]",
            id=f"mapping-as-{type(shape).__name__}",
        )
        for shape in (
            ["n", "e", "n"],
            pd.Series(["n", "e", "n"], index=G),
            dict(zip(G, "nen")),
            xr.DataArray(["n", "e", "n"], coords={"g": G}),
        )
    ),
    pytest.param(
        {"g": G_TABLE},
        r"dimension 'g' arrived as a table carrying the mapping\(s\) \['b'\] beside "
        r"its labels.*as sources\['g\.b'\]: a table with the columns \['g', 'b'\]",
        id="a-mapping-column-beside-the-labels",
    ),
    pytest.param(
        {"g": polars(G_TABLE)},
        r"dimension 'g' arrived as a table carrying the mapping\(s\) \['b'\]",
        id="a-mapping-column-beside-the-labels-in-polars",
    ),
    pytest.param(
        {"g": pd.DataFrame({"g": G, "note": "x"})},
        rf"dimension 'g'.*{EXACT_COLUMNS} \['g'\]",
        id="labels-with-another-column",
    ),
    pytest.param(
        {"g.b": G_TABLE.assign(b=["n", "e", "zz"])},
        r"mapping 'g\.b' maps labels to value\(s\) in 'b' that are not 'b' labels: "
        r"'zz'",
        id="a-stray-value",
    ),
    pytest.param(
        {"g.b": G_TABLE.assign(g=["w", "s", "zz"])},
        r"mapping 'g\.b' has label\(s\) in dimension 'g' that are not coordinates "
        r"of it: 'zz'",
        id="a-row-at-a-label-its-subject-lacks",
    ),
    pytest.param(
        {"g.b": pd.DataFrame({"g": ["w", "w", "s", "h"], "b": ["n", "e", "e", "n"]})},
        r"mapping 'g\.b' has more than one row for a coordinate: g='w' \(2 rows\)",
        id="two-values-for-one-label",
    ),
    pytest.param(
        {"g.b": G_TABLE.assign(b=[None, "e", "n"])},
        r"mapping 'g\.b' carries 1 row\(s\) with no value, null or NaN: g='w'.*"
        r"Drop those rows",
        id="a-null-value",
    ),
    pytest.param(
        {"g.b": G_TABLE.assign(g=["w", None, "h"])},
        r"mapping 'g\.b' carries 1 row\(s\) with a null label in 'g'",
        id="a-null-label",
    ),
    pytest.param(
        {"g.b": G_TABLE.iloc[1:]},
        r"mapping 'g\.b' gives no label to 1 label\(s\) of 'g': g='w'.*missing: "
        r"refused.*\{g: \{b: \{dim: b, missing: absent\}\}\}",
        id="a-label-left-out",
    ),
    pytest.param(
        {"g.b": pl.DataFrame({"g": G, "b": [["n"], ["e"], ["n"]]})},
        r"mapping 'g\.b' has label\(s\) of dtype List\(String\) in dimension 'b'",
        id="list-label",
    ),
    pytest.param(
        {"g.b": pd.DataFrame({"g": G, "bus": ["n", "e", "n"]})},
        rf"mapping 'g\.b' arrived as a DataFrame with the columns \['g', 'bus'\], "
        rf"and {EXACT_COLUMNS} \['g', 'b'\]",
        id="table-without-a-mapping-column",
    ),
    pytest.param(
        {"g.b": G_TABLE.assign(note="x")},
        rf"mapping 'g\.b'.*{EXACT_COLUMNS} \['g', 'b'\]",
        id="table-extra-column",
    ),
    pytest.param(
        {"g.b": polars(G_TABLE.assign(note="x"))},
        rf"mapping 'g\.b'.*{EXACT_COLUMNS} \['g', 'b'\]",
        id="polars-table-extra-column",
    ),
    pytest.param(
        {"g.b": G_TABLE.set_index("g")},
        r"mapping 'g\.b' arrived as a DataFrame indexed by \['g'\].*never in its "
        r"index",
        id="labels-in-the-index",
    ),
]


@pytest.mark.parametrize(("override", "match"), MAPPING_REFUSALS)
def test_a_mapping_defect_is_refused(override: dict[str, Any], match: str) -> None:
    with pytest.raises(SpecDataError, match=match):
        read_all(lower(MAPPING_SPEC), sources_from(MAPPING_GOOD, override))


@pytest.mark.parametrize("missing", ["refused", "absent"])
def test_a_mapping_without_a_source_is_refused_whatever_its_missing(
    missing: str,
) -> None:
    spec = with_(MAPPING_SPEC, mappings={"g": {"b": {"dim": "b", "missing": missing}}})
    sources = sources_from(MAPPING_GOOD, {"g.b": None})
    with pytest.raises(SpecDataError, match=r"no data provided for mapping 'g\.b'"):
        read_all(lower(spec), sources)


SNAPSHOTS = pd.date_range("2025-01-01", periods=3, freq="h", name="snapshot")
LOAD_SPEC: dict[str, Any] = {
    "dimensions": {"snapshot": {"dtype": "datetime"}},
    "parameters": {"load": {"dims": ["snapshot"]}},
    "variables": {"p": {"dims": ["snapshot"], "bounds": {"lower": 0, "upper": "load"}}},
    "objective": {"sense": "maximize", "expression": "sum(p)"},
}


def test_datetime_labels_given_as_text_are_a_type_mismatch() -> None:
    from_sql = pd.DataFrame(
        {"snapshot": SNAPSHOTS.astype(str), "load": [1.0, 2.0, 3.0]}
    )
    attached = attach(lower(LOAD_SPEC), {"snapshot": SNAPSHOTS, "load": from_sql})
    with pytest.raises(SpecDataError, match=r"differ in type.*pd\.to_datetime"):
        attached.read("load")


def test_polars_datetimes_attach_like_pandas_ones() -> None:
    load = pd.DataFrame({"snapshot": SNAPSHOTS, "load": [1.0, 2.0, 3.0]})
    program = lower(LOAD_SPEC)
    expected = filled(attach(program, {"snapshot": SNAPSHOTS, "load": load}), "load")
    from_polars = {
        "snapshot": pl.Series("snapshot", SNAPSHOTS.to_list()),
        "load": polars(load),
    }
    xr.testing.assert_equal(filled(attach(program, from_polars), "load"), expected)


US_SNAPSHOTS = SNAPSHOTS.as_unit("us")
NS_SNAPSHOTS = SNAPSHOTS.as_unit("ns")
BERLIN_SNAPSHOTS = SNAPSHOTS.tz_localize("Europe/Berlin")
FAMILY_KEYS: dict[str, tuple[str, pd.Index, pd.Series]] = {
    "int32-on-int64": (
        "int",
        pd.Index([10, 20, 30]),
        pd.Series([30, 10, 20], dtype="int32"),
    ),
    "object-int-on-int64": (
        "int",
        pd.Index([10, 20, 30]),
        pd.Series([30, 10, 20], dtype=object),
    ),
    "us-on-ns": ("datetime", NS_SNAPSHOTS, pd.Series(US_SNAPSHOTS[[2, 0, 1]])),
    "ns-on-us": ("datetime", US_SNAPSHOTS, pd.Series(NS_SNAPSHOTS[[2, 0, 1]])),
    "utc-on-berlin": (
        "datetime",
        BERLIN_SNAPSHOTS,
        pd.Series(BERLIN_SNAPSHOTS[[2, 0, 1]].tz_convert("UTC")),
    ),
    "categorical-on-str": (
        "str",
        pd.Index(["a", "b", "c"]),
        pd.Series(pd.Categorical(list("cab"))),
    ),
}


@pytest.mark.parametrize("lib", ["pandas", "polars"])
@pytest.mark.parametrize("into", ["parameter", "mapping"])
@pytest.mark.parametrize("case", FAMILY_KEYS)
def test_a_table_label_of_its_dimensions_dtype_family_attaches(
    case: str, into: str, lib: str
) -> None:
    dtype, index, keys = FAMILY_KEYS[case]
    program = lower(
        {
            "dimensions": {"d": {"dtype": dtype}, "h": {"dtype": "str"}},
            "mappings": {"h": {"d": {"dim": "d"}}},
            "parameters": {"p": {"dims": ["d"]}},
        }
    )
    frames = {
        "p": pd.DataFrame({"d": keys, "p": [3.0, 1.0, 2.0]}),
        "h.d": pd.DataFrame({"h": ["w", "u", "v"], "d": keys}),
    }
    convert = pl.from_pandas if lib == "polars" else (lambda f: f)
    sources = {"d": index, "h": ["w", "u", "v"]}
    sources |= {k: convert(f) for k, f in frames.items()}
    attached = attach(program, sources)
    if into == "parameter":
        values = filled(attached, "p")
        assert values.indexes["d"].equals(index)
        assert values.values.tolist() == [1.0, 2.0, 3.0]
    else:
        column = attached.tables["h"].column("d").sel(h=["u", "v", "w"])
        assert pd.Index(column.values).equals(index)


DAYS = pl.Series("snapshot", [dt.date(2025, 1, 3), dt.date(2025, 1, 1)])


@pytest.mark.parametrize("into", ["parameter", "mapping"])
@pytest.mark.parametrize(
    ("dtype", "labels", "want"),
    [
        ("datetime", DAYS.sort(), [2.0, 1.0]),
        (
            "int",
            [1, 2, 3],
            "datetime.date(2025, 1, 3), datetime.date(2025, 1, 1) differ",
        ),
    ],
    ids=["datetime", "int"],
)
def test_polars_dates_attach_like_a_dimension_of_them(
    dtype: str, labels: Any, want: Any, into: str
) -> None:
    program = lower(
        {
            "dimensions": {"snapshot": {"dtype": dtype}, "h": {"dtype": "str"}},
            "mappings": {"h": {"snapshot": {"dim": "snapshot"}}},
            "parameters": {"p": {"dims": ["snapshot"], "missing": "absent"}},
        }
    )
    sources = {
        "snapshot": labels,
        "h": ["v", "u"],
        "h.snapshot": pl.DataFrame({"h": ["v", "u"], "snapshot": DAYS}),
        "p": pl.DataFrame({"snapshot": DAYS, "p": [1.0, 2.0]}),
    }
    read = (
        (lambda a: filled(a, "p").values)
        if into == "parameter"
        else (lambda a: a.tables["h"].column("snapshot").sel(h=["u", "v"]).values)
    )
    if isinstance(want, str):
        with pytest.raises(SpecDataError, match=re.escape(want)):
            read(attach(program, sources))
    elif into == "parameter":
        np.testing.assert_array_equal(read(attach(program, sources)), want)
    else:
        assert pd.Index(read(attach(program, sources))).equals(
            pd.DatetimeIndex(DAYS.to_list()[::-1], dtype="datetime64[ms]")
        )


@pytest.mark.parametrize("lib", ["pandas", "polars"])
def test_a_table_label_finer_than_its_dimension_is_a_stray(lib: str) -> None:
    keys = pd.Series(NS_SNAPSHOTS[[0]] + pd.Timedelta(1, "ns"))
    load = pd.DataFrame({"snapshot": keys, "load": [1.0]})
    frame = pl.from_pandas(load) if lib == "polars" else load
    attached = attach(lower(LOAD_SPEC), {"snapshot": US_SNAPSHOTS, "load": frame})
    with pytest.raises(SpecDataError, match="not coordinates of it"):
        attached.read("load")


@pytest.mark.parametrize("lib", ["pandas", "polars"])
@pytest.mark.parametrize(
    ("labels", "want"),
    [(["a"], [1.0, np.nan]), (["a", "b"], "not coordinates of it: 'b'")],
    ids=["label", "stray"],
)
def test_a_table_label_of_a_mixed_type_dimension_matches_by_value(
    labels: list[str], want: Any, lib: str
) -> None:
    program = lower(
        {
            "dimensions": {"d": {"dtype": "str"}},
            "parameters": {"p": {"dims": ["d"], "missing": "absent"}},
        }
    )
    rows = pd.DataFrame({"d": labels, "p": [1.0] * len(labels)})
    frame = pl.from_pandas(rows) if lib == "polars" else rows
    mixed = pd.Index(["a", 1], dtype=object)
    attached = attach(program, {"d": mixed, "p": frame})
    if isinstance(want, str):
        with pytest.raises(SpecDataError, match=want):
            attached.read("p")
    else:
        np.testing.assert_array_equal(filled(attached, "p").values, want)


def test_a_stray_mapping_value_over_an_int_target_is_shown_as_written() -> None:
    program = lower({**MAPPING_SPEC, "dimensions": {"g": {}, "b": {"dtype": "int"}}})
    numbered = {"b": [1, 2], "g.b": G_TABLE.assign(b=[1, 99, 2])}
    sources = sources_from(MAPPING_GOOD, numbered)
    with pytest.raises(SpecDataError, match=r"not 'b' labels: 99\b") as error:
        read_all(program, sources)
    assert "int64" not in str(error.value)


STRAY_KINDS: dict[str, tuple[str, pd.Index, Any]] = {
    "int": ("int", pd.Index([0, 1, 2]), 9),
    "datetime": (
        "datetime",
        pd.date_range("2030-01-01", periods=3),
        pd.Timestamp("2030-02-01"),
    ),
    "object-str": ("str", pd.Index(["a", "b", "c"], dtype=object), "zz"),
    "arrow-str": ("str", pd.Index(["a", "b", "c"], dtype="string[pyarrow]"), "zz"),
}


def _stray_sources(
    labels: pd.Index, stray: Any, into: str
) -> tuple[dict[str, Any], str]:
    """Sources with *stray* among the *into* labels of 'd', and the message that names it."""
    column = pd.Series([labels[0], stray, labels[1]], dtype=labels.dtype)
    if into == "parameter":
        parameter = pd.DataFrame({"d": column, "p": [1.0, 2.0, 3.0]})
        h = pd.DataFrame({"h": ["u", "v", "w"], "d": labels})
        message = f"not coordinates of it: {stray!r}.\n"
    else:
        parameter = pd.DataFrame({"d": labels, "p": [1.0, 2.0, 3.0]})
        h = pd.DataFrame({"h": ["u", "v", "w"], "d": column})
        message = f"not 'd' labels: {stray!r}. Every"
    return {"d": labels, "p": parameter, "h": ["u", "v", "w"], "h.d": h}, message


@pytest.mark.parametrize("into", ["parameter", "mapping"])
@pytest.mark.parametrize("kind", STRAY_KINDS)
def test_a_label_outside_its_dimension_is_named(kind: str, into: str) -> None:
    dtype, labels, stray = STRAY_KINDS[kind]
    program = lower(
        {
            "dimensions": {"d": {"dtype": dtype}, "h": {"dtype": "str"}},
            "mappings": {"h": {"d": {"dim": "d"}}},
            "parameters": {"p": {"dims": ["d"], "missing": "absent"}},
        }
    )
    sources, message = _stray_sources(labels, stray, into)
    with pytest.raises(SpecDataError, match=re.escape(message)):
        read_all(program, sources)


def test_a_label_its_one_of_lacks_is_named_once_however_often_it_comes() -> None:
    program = lower({"dimensions": {"carrier": {"one_of": ["ccgt", "wind"]}}})
    with pytest.raises(SpecDataError, match=r"label\(s\) 'solar' that its one_of"):
        attach(program, {"carrier": ["wind", "solar", "wind", "solar"]})


def test_a_table_label_equal_to_a_coordinate_in_value_only_is_refused() -> None:
    program = lower(
        {
            "dimensions": {"y": {"dtype": "int"}},
            "parameters": {"p": {"dims": ["y"]}},
            "variables": {"x": {"dims": ["y"], "bounds": {"lower": 0, "upper": 1}}},
            "objective": {"sense": "maximize", "expression": "sum(x)"},
        }
    )
    rows = pd.DataFrame({"y": pd.Series([True], dtype=object), "p": [1.0]})
    attached = attach(program, {"y": pd.Index([1, 2], name="y"), "p": rows})
    with pytest.raises(SpecDataError, match="True differ in type from 1, 2"):
        attached.read("p")
