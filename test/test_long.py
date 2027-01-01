"""Long-form inputs: ``linopy.from_long`` constants and ``linopy.Mapping`` group-by."""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xarray as xr
from arrow_helpers import ArrowStream
from dateutil.tz import gettz, tzutc
from test_store_conformance import MAPPING, MAPPING_FRAME, A, B, assert_same

from linopy import (
    EvolvingAPIWarning,
    LinearExpression,
    Mapping,
    Model,
    QuadraticExpression,
    Variable,
    from_long,
)
from linopy.constants import _emitted_evolving_warnings
from linopy.long import Column, Missing
from linopy.testing import assert_equivalent


def to_polars(frame: pd.DataFrame) -> pl.DataFrame:
    return pl.from_dict(frame.astype(object).where(frame.notna(), None).to_dict("list"))


FRAME_LIBS: dict[str, Callable[[pd.DataFrame], Any]] = {
    "pandas": lambda f: f,
    "polars": to_polars,
    "arrow": lambda f: ArrowStream(to_polars(f)),
}
FRAME_AB = pd.DataFrame(
    {"a": [0, 2, 1, 0], "b": ["p", "p", "q", "q"], "v": [1.0, 2, 3, 4]}
)
FRAME_A = pd.DataFrame({"a": [2, 0, 1], "v": [1.0, 2, 3]})

CONSTANTS: dict[str, tuple[pd.DataFrame, Missing, xr.DataArray]] = {
    "gaps-filled": (
        FRAME_AB,
        5.0,
        xr.DataArray([[1.0, 4], [5, 3], [2, 5]], coords=[A, B]),
    ),
    "missing-key-column": (FRAME_A, "absent", xr.DataArray([2.0, 3, 1], coords=[A])),
    "column-order": (
        pd.DataFrame({"b": ["q", "p"], "a": [1, 1], "v": [3.0, 4]}),
        1.0,
        xr.DataArray([[1.0, 4, 1], [1, 3, 1]], coords=[B, A]),
    ),
}


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize("case", list(CONSTANTS))
def test_from_long(case: str, lib: str) -> None:
    frame, missing, want = CONSTANTS[case]
    res = from_long(FRAME_LIBS[lib](frame), coords=[A, B], missing=missing)
    xr.testing.assert_identical(res, want.rename("v"))


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
def test_from_long_variable_coords(lib: str) -> None:
    frame = FRAME_AB.rename(columns={"v": "cost"})
    var = x(Model())
    res = from_long(FRAME_LIBS[lib](frame), coords=var.coords, missing="absent")
    want = from_long(frame, coords=[A, B], missing="absent")
    assert res.name == "cost"
    xr.testing.assert_identical(res, want)


SNAPSHOTS = pd.date_range("2030-01-01", periods=3, freq="h", name="k")
KEY_COORDS: dict[str, pd.Index] = {
    "int": pd.Index([10, 20, 30], name="k"),
    "range": pd.RangeIndex(5, 8, name="k"),
    "str": pd.Index(["x", "y", "z"], name="k"),
    "datetime": SNAPSHOTS,
}


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize("dtype", list(KEY_COORDS))
def test_from_long_key_dtypes(dtype: str, lib: str) -> None:
    coord = KEY_COORDS[dtype]
    frame = pd.DataFrame({"k": coord[[2, 0]], "v": [1.0, 2.0]})
    res = from_long(FRAME_LIBS[lib](frame), coords=[coord], missing=0)
    want = xr.DataArray([2.0, 0, 1], coords=[coord], name="v")
    xr.testing.assert_identical(res, want)


@pytest.mark.parametrize("fill", [1.0, 0.5], ids=["full", "partial"])
def test_from_long_sorted_full_cube_matches_scatter(fill: float) -> None:
    coords = [pd.RangeIndex(40, name="g"), pd.date_range("2030", periods=30, name="t")]
    cube = pd.MultiIndex.from_product(coords).to_frame(index=False)
    cube["v"] = np.arange(len(cube), dtype=float)
    rows = cube.sample(frac=fill, random_state=0).sort_index()
    frame = to_polars(rows)
    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=0)
    res = from_long(frame, coords=coords, missing=-1)
    xr.testing.assert_identical(res, from_long(shuffled, coords=coords, missing=-1))
    want = cube.v.where(cube.index.isin(rows.index), -1.0).to_numpy()
    np.testing.assert_array_equal(res.values, want.reshape(40, 30))


def x(m: Model) -> Variable:
    return m.add_variables(coords=[A, B], name="x")


def softened(m: Model, penalty: Any) -> LinearExpression | QuadraticExpression:
    v = x(m)
    m.add_objective(v.sum())
    m.add_constraints(v >= 0, penalty=penalty)
    return m.objective.expression


POSITIONS: dict[str, Callable[[Model, Any], Any]] = {
    "lower": lambda m, c: m.add_variables(lower=c, coords=[A, B], name="v").lower,
    "upper": lambda m, c: m.add_variables(upper=c, coords=[A, B], name="v").upper,
    "coefficient": lambda m, c: c * x(m),
    "to_linexpr": lambda m, c: x(m).to_linexpr(c),
    "add-constant": lambda m, c: 2 * x(m) + c,
    "sub-constant": lambda m, c: 2 * x(m) - c,
    "rsub-constant": lambda m, c: c - 2 * x(m),
    "rhs-add_constraints": lambda m, c: m.add_constraints(2 * x(m), "<=", c),
    "rhs-le": lambda m, c: 2 * x(m) <= c,
    "reflected-ge": lambda m, c: c >= 2 * x(m),
    "div": lambda m, c: x(m) / c,
    "quad-mul": lambda m, c: c * x(m) ** 2,
    "penalty": softened,
}


@pytest.mark.parametrize("case", ["gaps-filled", "missing-key-column"])
@pytest.mark.parametrize("position", list(POSITIONS))
def test_from_long_positions(backend: Model, position: str, case: str) -> None:
    frame, missing, want = CONSTANTS[case]
    const = from_long(frame, coords=[A, B], missing=missing)
    if position == "penalty":
        const = const.fillna(1.0)
        want = want.fillna(1.0)
    expected = POSITIONS[position](Model(sparse=backend.sparse), want)
    assert_same(POSITIONS[position](backend, const), expected)


INVALID: dict[str, tuple[pd.DataFrame, type[Exception], str]] = {
    "no-value-column": (
        pd.DataFrame({"a": [0], "b": ["p"]}),
        ValueError,
        r"exactly one value column besides the key columns \['a', 'b'\] .*got \[\]",
    ),
    "no-key-column": (pd.DataFrame({"v": [1.0]}), ValueError, "no key column"),
    "two-value-columns": (
        pd.DataFrame({"a": [0], "z": [0], "v": [1.0]}),
        ValueError,
        r"exactly one value column .*got \['z', 'v'\]",
    ),
    "null-key": (
        pd.DataFrame({"b": ["p", None], "v": [1.0, 2]}),
        ValueError,
        "'b' has null values",
    ),
    "non-numeric-value": (
        pd.DataFrame({"a": [0], "v": ["1"]}),
        TypeError,
        "non-numeric",
    ),
    "duplicate-keys": (
        pd.DataFrame({"a": [0, 0], "v": [1.0, 2]}),
        ValueError,
        "duplicate keys",
    ),
    "gaps": (
        pd.DataFrame({"a": [0], "b": ["q"], "v": [1.0]}),
        ValueError,
        r"misses 5 of 6 key combinations over \['a', 'b'\], first \[0, 'p'\]; "
        "pass `missing=`",
    ),
    "key-outside-coords": (
        pd.DataFrame({"a": [7, 1, 9], "v": [1.0, 2, 3]}),
        ValueError,
        r"Values \[7, 9\] of column 'a' are not in",
    ),
    "null-value": (
        pd.DataFrame({"a": [0, 1], "v": pd.array([1, None], dtype="Int64")}),
        ValueError,
        "'v' has null values",
    ),
    "key-dtype-family": (
        pd.DataFrame({"a": ["0"], "v": [1.0]}),
        TypeError,
        "does not match",
    ),
    "complex-value": (
        pd.DataFrame({"a": [0], "v": [1 + 1j]}),
        TypeError,
        "'v' has unsupported dtype",
    ),
}


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize("case", list(INVALID))
def test_from_long_invalid_raises(case: str, lib: str) -> None:
    frame, error, match = INVALID[case]
    with pytest.raises(error, match=match):
        from_long(FRAME_LIBS[lib](frame), coords=[A, B])


MIDNIGHT = pd.date_range("2030-01-01", periods=2, name="k")
SUB_MS = pd.DatetimeIndex(["2030-01-01 00:00:00.0004", "2030-01-01"], name="k")
BERLIN = pd.date_range("2030-01-01", periods=2, freq="h", name="k", tz="Europe/Berlin")
DAY = pl.Series([dt.date(2030, 1, 1)])
DAYS = pd.Index([dt.date(2030, 1, 1), dt.date(2030, 1, 2)], name="k", dtype=object)
DATE_STRINGS = pd.Index(["2030-01-01", "2030-01-02"], name="k")
MS = pl.Series([dt.datetime(2030, 1, 1)], dtype=pl.Datetime("ms"))
US = pl.Series([dt.datetime(2030, 1, 2)], dtype=pl.Datetime("us"))
NS = pd.date_range("2030-01-01", periods=2, name="k", unit="ns")
SUB_US = pd.Series(NS[[1]] + pd.Timedelta(1, "ns"))
UTC = pd.date_range("2030-01-01", periods=2, freq="h", name="k", tz=tzutc())
BERLIN_TZFILE = BERLIN.tz_convert(gettz("Europe/Berlin"))
FIXED = pd.to_datetime(["2030-01-01T00:00+01:00", "2030-01-01T01:00+01:00"])
MIXED = pd.Index(["p", 1], name="k", dtype=object)
NOT_IN = (ValueError, "not in the coordinates")
NO_MATCH = (TypeError, "does not match")

KEY_DTYPES: dict[str, tuple[Column, pd.Index, list[float] | tuple[type, str]]] = {
    "int32": (pl.Series([300], dtype=pl.Int32), pd.Index([10, 300]), [np.nan, 1]),
    "uint8-range": (
        pl.Series([2], dtype=pl.UInt8),
        pd.RangeIndex(3),
        [np.nan, np.nan, 1],
    ),
    "uint64-range-overflow": (
        pl.Series([2**63 + 5], dtype=pl.UInt64),
        pd.RangeIndex(3),
        NOT_IN,
    ),
    "float-range": (pl.Series([2.5]), pd.RangeIndex(3), NOT_IN),
    "int-float-lossy": (pl.Series([10]), pd.Index([10.7, 20.0]), NOT_IN),
    "int-float-lossy-pandas": (pd.Series([10]), pd.Index([10.7, 20.0]), NOT_IN),
    "int-float": (pl.Series([1]), pd.Index([1.5, 1.0]), [np.nan, 1]),
    "date": (DAY, MIDNIGHT, NO_MATCH),
    "date-pandas": (pd.Series(DAY.to_list()), MIDNIGHT, NO_MATCH),
    "date-object": (DAY, DAYS, [1, np.nan]),
    "date-object-pandas": (pd.Series(DAY.to_list()), DAYS, [1, np.nan]),
    "date-string": (DAY, DATE_STRINGS, NO_MATCH),
    "date-string-pandas": (pd.Series(DAY.to_list()), DATE_STRINGS, NO_MATCH),
    "ms-sub-ms": (MS, SUB_MS, [np.nan, 1]),
    "ms-us": (MS, MIDNIGHT, [1, np.nan]),
    "us-ns": (US, NS, [np.nan, 1]),
    "us-ns-pandas": (US.to_pandas(), NS, [np.nan, 1]),
    "ns-us": (pl.Series(NS[[1]]), MIDNIGHT.as_unit("us"), [np.nan, 1]),
    "sub-us-us": (pl.from_pandas(SUB_US), MIDNIGHT.as_unit("us"), NOT_IN),
    "sub-us-us-pandas": (SUB_US, MIDNIGHT.as_unit("us"), NOT_IN),
    "tz": (MS.dt.replace_time_zone("Europe/Berlin"), BERLIN, [1, np.nan]),
    "tz-pandas": (pd.Series(BERLIN[[1]]), BERLIN, [np.nan, 1]),
    "tz-other-zone": (MS.dt.replace_time_zone("UTC"), BERLIN, [np.nan, 1]),
    "tz-other-zone-pandas": (
        pd.Series(BERLIN[[1]].tz_convert("UTC")),
        BERLIN,
        [np.nan, 1],
    ),
    "tz-tzfile": (MS.dt.replace_time_zone("Europe/Berlin"), BERLIN_TZFILE, [1, np.nan]),
    "tz-tzutc": (MS.dt.replace_time_zone("UTC"), UTC, [1, np.nan]),
    "tz-fixed-offset": (pl.Series(FIXED[[1]]), FIXED, [np.nan, 1]),
    "tz-naive": (MS.dt.replace_time_zone("UTC"), MIDNIGHT, NO_MATCH),
    "naive-tz-pandas": (pd.Series(MIDNIGHT[[0]]), BERLIN, NO_MATCH),
    "duration": (pl.Series([1], dtype=pl.Duration("ns")), MIDNIGHT, NO_MATCH),
    "categorical": (pl.Series(["q"], dtype=pl.Categorical), B, [np.nan, 1]),
    "categorical-pandas": (pd.Series(pd.Categorical(["q"])), B, [np.nan, 1]),
    "categorical-int-pandas": (
        pd.Series(pd.Categorical([20])),
        pd.Index([10, 20]),
        [np.nan, 1],
    ),
    "categorical-int-str-pandas": (pd.Series(pd.Categorical([1])), B, NO_MATCH),
    "object-int-pandas": (
        pd.Series([20], dtype=object),
        pd.Index([10, 20]),
        [np.nan, 1],
    ),
    "object-int-str-pandas": (pd.Series([1], dtype=object), B, NO_MATCH),
    "object-mixed-pandas": (
        pd.Series([20, "p"], dtype=object),
        pd.Index([10, 20]),
        NOT_IN,
    ),
    "object-datetime64-pandas": (
        pd.Series([np.datetime64("2030-01-02")], dtype=object),
        MIDNIGHT,
        [np.nan, 1],
    ),
    "object-index-datetime": (MS, MIDNIGHT.astype(object), [1, np.nan]),
    "object-index-int": (
        pl.Series([20]),
        pd.Index([10, 20], dtype=object),
        [np.nan, 1],
    ),
    "object-index-tz": (
        MS.dt.replace_time_zone("UTC"),
        BERLIN.astype(object),
        [np.nan, 1],
    ),
    "object-index-tz-naive": (MS, BERLIN.astype(object), NO_MATCH),
    "mixed-index": (pl.Series(["p"]), MIXED, [1, np.nan]),
    "mixed-index-pandas": (pd.Series([1]), MIXED, [np.nan, 1]),
    "mixed-index-stray": (pl.Series(["1"]), MIXED, NOT_IN),
}


@pytest.mark.parametrize("case", list(KEY_DTYPES))
def test_from_long_column_dtypes(case: str) -> None:
    column, index, want = KEY_DTYPES[case]
    index = index.rename("k")
    data = {"k": column.rename("k"), "v": [1.0] * len(column)}
    frame = pl.DataFrame(data) if isinstance(column, pl.Series) else pd.DataFrame(data)
    if isinstance(want, tuple):
        with pytest.raises(want[0], match=want[1]):
            from_long(frame, coords=[index], missing="absent")
    else:
        res = from_long(frame, coords=[index], missing="absent")
        xr.testing.assert_identical(res, xr.DataArray(want, coords=[index], name="v"))


@pytest.mark.parametrize("missing", ["zero", None, True, np.True_, [0]])
def test_from_long_refuses_unknown_missing(missing: Any) -> None:
    with pytest.raises(ValueError, match="'refused', 'absent' or a number"):
        from_long(FRAME_A, coords=[A], missing=missing)


@pytest.mark.parametrize(
    "frame",
    [
        to_polars(FRAME_A).lazy(),
        FRAME_A.set_index("a").v,
        FRAME_A.set_index("a"),
        FRAME_AB.set_index(["a", "b"]),
        to_polars(FRAME_A)["v"],
        ArrowStream(to_polars(FRAME_A)["v"]),
        xr.DataArray([1.0, 2.0], coords=[A[:2]], name="v"),
    ],
    ids=[
        "lazyframe",
        "series",
        "named-index",
        "multiindex",
        "polars-series",
        "arrow-array",
        "dataarray",
    ],
)
def test_from_long_rejects_frame_forms(frame: Any) -> None:
    with pytest.raises(TypeError):
        from_long(frame, coords=[A, B])


def incidence(mapping: pd.DataFrame, weights: Any = 1.0) -> xr.DataArray:
    keys = list(mapping.columns)
    summed = mapping.assign(w=weights).groupby(keys).w.sum()
    return xr.DataArray.from_series(summed).fillna(0.0)


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize("unlisted", [False, True], ids=["all", "unlisted"])
@pytest.mark.parametrize(
    "coords", [[B, A], [A, B]], ids=["subject-last", "subject-first"]
)
def test_mapping_groupby_matches_incidence_matmul(
    backend: Model, coords: list[pd.Index], unlisted: bool, lib: str
) -> None:
    frame = MAPPING_FRAME[MAPPING_FRAME.a != 1] if unlisted else MAPPING_FRAME
    mapping = Mapping(FRAME_LIBS[lib](frame), "a", "g", missing="absent")
    expr = 2 * backend.add_variables(coords=coords, name="x") + 1
    res = expr.groupby(mapping).sum()
    assert res.is_sparse == backend.sparse
    assert res.coord_dims == tuple("g" if c.name == "a" else c.name for c in coords)
    want = expr @ incidence(frame).reindex(a=A, fill_value=0.0)
    transposed = want._store.transpose([str(d) for d in res.coord_dims])
    assert_equivalent(res, LinearExpression._from_store(transposed, backend))


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
def test_mapping_labels_keep_their_time_zone(backend: Model, lib: str) -> None:
    subject = pd.Index(["x", "y"], name="m")
    labels = BERLIN.rename("g")
    frame = pd.DataFrame({"m": subject, "g": labels[::-1]})
    mapping = Mapping(FRAME_LIBS[lib](frame), "m", "g", labels=labels)
    res = (1 * backend.add_variables(coords=[subject], name="x")).groupby(mapping).sum()
    assert res.indexes["g"].equals(labels)
    assert res.vars.values.tolist() == [[1], [0]]
    assert pd.Index(mapping.read([subject]).values).equals(labels[::-1])


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
def test_groupby_long_frame_raises(backend: Model, lib: str) -> None:
    with pytest.raises(TypeError, match="linopy.Mapping"):
        (1 * x(backend)).groupby(FRAME_LIBS[lib](MAPPING_FRAME)).sum()


def test_mapping_groupby_quadratic_raises(backend: Model) -> None:
    with pytest.raises(NotImplementedError, match="quadratic"):
        (x(backend) ** 2).groupby(MAPPING).sum()


@pytest.mark.parametrize(
    ("mapping", "kwargs", "error", "match"),
    [
        (
            Mapping(pd.DataFrame({"a": [0, 1, 2, 9], "g": list("uvuv")}), "a", "g"),
            {},
            ValueError,
            r"Values \[9\] of column 'a' are not in",
        ),
        (
            Mapping(pd.DataFrame({"a": [0, 1, None], "g": list("uvu")}), "a", "g"),
            {},
            ValueError,
            "'a' has null values",
        ),
        (
            Mapping(pd.DataFrame({"a": ["0"], "g": ["u"]}), "a", "g"),
            {},
            TypeError,
            "does not match",
        ),
        (
            Mapping(pd.DataFrame({"a": [0, 1], "b": ["p", "q"]}), "a", "b"),
            {},
            ValueError,
            "must not name",
        ),
        (
            Mapping(pd.DataFrame({"c": [0], "g": ["u"]}), "c", "g"),
            {},
            ValueError,
            "must name a dimension",
        ),
        (
            Mapping(pd.DataFrame({"a": [0, 2], "g": list("uv")}), "a", "g"),
            {},
            ValueError,
            r"misses 1 of 3 .* first \[1\]; pass `missing='absent'`",
        ),
        (MAPPING, {"use_fallback": True}, ValueError, "not supported"),
        (MAPPING, {"observed": True}, ValueError, "not supported"),
    ],
    ids=[
        "outside",
        "null-subject",
        "subject-dtype",
        "dim-is-dim",
        "subject-not-dim",
        "unlisted-refused",
        "fallback",
        "observed",
    ],
)
def test_invalid_mapping_groupby_raises(
    backend: Model,
    mapping: Mapping,
    kwargs: dict[str, bool],
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        (1 * x(backend)).groupby(mapping).sum(**kwargs)


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize(
    ("frame", "subject", "kwargs", "match"),
    [
        (pd.DataFrame({"a": [0]}), "a", {}, r"no columns \['g'\]"),
        (pd.DataFrame({"a": [0], "g": [None]}), "a", {}, "'g' has null values"),
        (pd.DataFrame({"g": [0]}), "g", {}, "must differ, both are 'g'"),
        (
            pd.DataFrame({"a": [0], "g": ["u"], "w": [1.0]}),
            "a",
            {},
            r"exactly the columns \['a', 'g'\], got \['a', 'g', 'w'\]",
        ),
        (
            pd.DataFrame({"a": [0, 1, 0], "g": list("uvw")}),
            "a",
            {},
            r"subject cells \[0\] over \['a'\] more than once",
        ),
        (
            pd.DataFrame({"a": [0, 0], "b": ["p", "p"], "g": list("uv")}),
            ["a", "b"],
            {},
            r"subject cells \[\(0, 'p'\)\] over \['a', 'b'\] more than once",
        ),
        (pd.DataFrame({"a": [0], "g": ["u"]}), "a", {"missing": 0}, "`missing`"),
    ],
    ids=[
        "missing-column",
        "null-label",
        "same-column",
        "extra-column",
        "listed-twice",
        "listed-twice-over-two",
        "missing-value",
    ],
)
def test_invalid_mapping_raises(
    frame: pd.DataFrame,
    subject: str | list[str],
    kwargs: dict[str, Any],
    match: str,
    lib: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        Mapping(FRAME_LIBS[lib](frame), subject, "g", **kwargs)


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
def test_mapping_label_outside_labels_raises(lib: str) -> None:
    labels = pd.Index(["u", "v"])
    with pytest.raises(ValueError, match=r"Values \['w'\] of column 'g' are not in"):
        Mapping(FRAME_LIBS[lib](MAPPING_FRAME), "a", "g", labels=labels)


@pytest.mark.parametrize(
    "frame", [MAPPING_FRAME, MAPPING_FRAME.iloc[:0]], ids=["listed", "empty"]
)
def test_mapping_labels_without_subject_are_zero(
    backend: Model, frame: pd.DataFrame
) -> None:
    labels = pd.Index(["u", "v", "w", "z"], name="g")
    expr = 2 * x(backend) + 1
    mapping = Mapping(frame, "a", "g", labels=labels, missing="absent")
    res = expr.groupby(mapping).sum()
    assert res.is_sparse == backend.sparse
    assert res.coord_dims == ("g", "b")
    pd.testing.assert_index_equal(res.indexes["g"], labels)
    empty = res.sel(g=labels.difference(frame.g))
    assert (empty.const == 0).all()
    assert not empty.has_terms.any()


DUPLICATE_A = pd.Index([0, 0, 1], name="a")
DUPLICATE_LABELS: dict[str, Callable[[Model, Callable[[pd.DataFrame], Any]], Any]] = {
    "from_long": lambda m, lib: from_long(lib(FRAME_A), coords=[DUPLICATE_A]),
    "mapping": lambda m, lib: (
        m.add_variables(coords=[DUPLICATE_A], name="x")
        .groupby(Mapping(lib(MAPPING_FRAME), "a", "g"))
        .sum()
    ),
}


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize("case", list(DUPLICATE_LABELS))
def test_duplicate_coordinate_labels_raise(backend: Model, case: str, lib: str) -> None:
    with pytest.raises(ValueError, match="dimension 'a' have duplicate labels"):
        DUPLICATE_LABELS[case](backend, FRAME_LIBS[lib])


LINKS = pd.Index(["l0", "l1", "l2", "l3"], name="link")
PORT = pd.Index([0, 1], name="port")
TIMES = pd.RangeIndex(2, name="snapshot")
PORTS = pd.DataFrame(
    {
        "link": list(LINKS) * 2,
        "port": [0] * 4 + [1] * 4,
        "bus": ["b0", "b0", "b1", "b2", "b1", "b2", "b2", "b0"],
    }
)
WEIGHTS = PORTS[["link", "port"]].assign(w=[-1.0] * 4 + [0.9, 0.8, 0.95, 0.7])


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize(
    ("coords", "dims"),
    [
        ([TIMES, LINKS, PORT], ("snapshot", "bus")),
        ([LINKS, TIMES, PORT], ("bus", "snapshot")),
        ([TIMES, PORT, LINKS], ("snapshot", "bus")),
    ],
    ids=["adjacent", "apart", "reversed"],
)
def test_link_ports_to_bus(
    backend: Model, coords: list[pd.Index], dims: tuple[str, ...], lib: str
) -> None:
    p = backend.add_variables(coords=coords, name="p")
    weight = from_long(WEIGHTS, coords=coords)
    mapping = Mapping(FRAME_LIBS[lib](PORTS), ["link", "port"], "bus")
    touching = p.groupby(mapping).sum()
    balance = (weight * p).groupby(mapping).sum()

    for res, matrix in [
        (touching, incidence(PORTS)),
        (balance, incidence(PORTS, WEIGHTS.w)),
    ]:
        assert isinstance(res, LinearExpression)
        assert res.is_sparse == backend.sparse
        assert res.coord_dims == dims
        want = (1 * p @ matrix)._store.transpose(list(dims))
        assert_equivalent(res, LinearExpression._from_store(want, backend))


READ: dict[str, tuple[pd.DataFrame, list[pd.Index]]] = {
    "subject-over-two": (PORTS, [LINKS, PORT]),
    "int-labels": (pd.DataFrame({"a": [2, 0, 1], "g": [5, 6, 7]}), [A]),
    "datetime-labels": (
        pd.DataFrame({"a": [2, 0, 1], "g": pd.date_range("2030", periods=3)}),
        [A],
    ),
}


@pytest.mark.parametrize("lib", list(FRAME_LIBS))
@pytest.mark.parametrize("case", list(READ))
def test_mapping_read_matches_pivot(case: str, lib: str) -> None:
    frame, coords = READ[case]
    *subject, dim = frame.columns
    mapping = Mapping(FRAME_LIBS[lib](frame), subject, dim)
    res = mapping.read(coords)
    pivot = frame.set_index(subject)[dim].to_xarray()
    xr.testing.assert_equal(res, pivot.reindex({c.name: c for c in coords}))
    assert res.dtype == mapping.frame[dim].to_numpy().dtype


@pytest.mark.parametrize(
    ("labels", "want"),
    [
        (["u", "w"], np.array(["u", np.nan, "w"], dtype=object)),
        ([5, 7], np.array([5.0, np.nan, 7.0])),
        (
            pd.to_datetime(["2030-01-01", "2030-01-03"]),
            pd.to_datetime(["2030-01-01", None, "2030-01-03"]).to_numpy(),
        ),
    ],
    ids=["str", "int", "datetime"],
)
def test_mapping_read_absent(labels: Any, want: np.ndarray) -> None:
    frame = pd.DataFrame({"a": [0, 2], "g": labels})
    res = Mapping(frame, "a", "g", missing="absent").read([A])
    assert pd.Series(res.values).equals(pd.Series(want))


@pytest.mark.parametrize(
    ("frame", "coords", "match"),
    [
        (pd.DataFrame({"a": [0, 2], "g": list("uv")}), [A], r"first \[1\]; pass"),
        (
            pd.DataFrame({"a": [0, 1, 2], "g": list("uvw")}),
            [B],
            r"lack the dimensions \['a'\]",
        ),
    ],
    ids=["unlisted", "absent-dim"],
)
def test_mapping_read_raises(
    frame: pd.DataFrame, coords: list[pd.Index], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        Mapping(frame, "a", "g").read(coords)


def test_mapping_read_selects_label_cells(backend: Model) -> None:
    gens = pd.Index(["g0", "g1", "g2"], name="gen")
    buses = pd.Index(["b0", "b1"], name="bus")
    frame = pd.DataFrame({"gen": gens, "bus": ["b1", "b0", "b1"]})
    expr = 2 * backend.add_variables(coords=[TIMES, buses], name="theta") + 1
    res = expr.sel(bus=Mapping(frame, "gen", "bus").read([gens]))
    assert res.is_sparse == backend.sparse
    assert res.coord_dims == ("snapshot", "gen")
    for gen, bus in zip(frame.gen, frame.bus):
        assert_equivalent(
            res.sel(gen=gen).drop_vars(["gen", "bus"]),
            expr.sel(bus=bus).drop_vars("bus"),
        )


EVOLVING: dict[str, Callable[[], object]] = {
    "from_long": lambda: from_long(FRAME_A, coords=[pd.RangeIndex(3, name="a")]),
    "Mapping": lambda: Mapping(MAPPING_FRAME, "a", "g"),
}


@pytest.mark.parametrize("api", list(EVOLVING))
def test_long_form_warns_evolving_api_once(api: str) -> None:
    _emitted_evolving_warnings.discard(api)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", EvolvingAPIWarning)
        EVOLVING[api]()
        EVOLVING[api]()
    messages = [str(w.message) for w in caught if w.category is EvolvingAPIWarning]
    assert len(messages) == 1
    assert messages[0].startswith(f"long-form: {api} ")
    assert caught[0].filename == __file__
