#!/usr/bin/env python3
"""
Created on Thu Mar 18 09:03:35 2021.

@author: fabian
"""

import importlib.util
import json
import pickle
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xarray as xr

from linopy import LESS_EQUAL, Model, available_solvers, licensed_solvers, read_netcdf
from linopy.constants import FACTOR_DIM
from linopy.constraints import Constraint
from linopy.expressions import LinearExpression, QuadraticExpression
from linopy.io import CONTAINER_ORDER_ATTR, signed_number
from linopy.store import STORE_KIND_ATTR
from linopy.testing import (
    assert_conequal,
    assert_equivalent,
    assert_exprequal,
    assert_model_equal,
)

HAS_NETCDF4 = importlib.util.find_spec("netCDF4") is not None


@pytest.fixture
def model() -> Model:
    m = Model()

    x = m.add_variables(4, pd.Series([8, 10]), name="x")
    y = m.add_variables(0, pd.DataFrame([[1, 2], [3, 4]]), name="y")

    m.add_constraints(x + y, LESS_EQUAL, 10)

    m.add_objective(2 * x + 3 * y)

    m.parameters["param"] = xr.DataArray([1, 2, 3, 4], dims=["x"])

    return m


@pytest.fixture
def model_with_dash_names() -> Model:
    m = Model()

    x = m.add_variables(4, pd.Series([8, 10]), name="x-var")
    x = m.add_variables(4, pd.Series([8, 10]), name="x-var-2")
    y = m.add_variables(0, pd.DataFrame([[1, 2], [3, 4]]), name="y-var")

    m.add_constraints(x + y, LESS_EQUAL, 10, name="constraint-1")

    m.add_objective(2 * x + 3 * y)

    return m


@pytest.fixture
def model_with_expressions() -> Model:
    m = Model()

    x = m.add_variables(4, pd.Series([8, 10]), name="x")
    y = m.add_variables(0, pd.DataFrame([[1, 2], [3, 4]]), name="y")

    m.add_expressions(x + 1, name="lin")
    m.add_expressions(x * y, name="quad")
    m.add_expressions(2 * x + 3 * y, name="mixed-dims-expr")

    m.add_constraints(x + y, LESS_EQUAL, 10)
    m.add_objective(m.expressions["mixed-dims-expr"])

    return m


@pytest.fixture
def model_with_masked_expression() -> Model:
    m = Model()

    idx = pd.RangeIndex(6, name="i")
    x = m.add_variables(coords=[idx], name="x")
    mask = xr.DataArray([True, True, True, False, False, False], coords=[idx])
    m.add_expressions(x + 1, name="masked", mask=mask)

    m.add_objective(x.sum())

    return m


def test_model_to_netcdf(model: Model, tmp_path: Path) -> None:
    m = model
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert_model_equal(m, p)


def test_read_netcdf_ignores_auto_mask_attr(model: Model, tmp_path: Path) -> None:
    fn = tmp_path / "test.nc"
    model.to_netcdf(fn)
    ds = xr.load_dataset(fn)
    ds.attrs["auto_mask"] = 1
    ds.to_netcdf(fn)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read = read_netcdf(fn)

    assert_model_equal(model, read)


@pytest.fixture
def unsorted_model() -> Model:
    m = Model()
    z = m.add_variables(lower=0, name="z")
    a = m.add_variables(lower=0, name="a")
    m.add_expressions(z - a, name="y")
    m.add_expressions(z + a, name="b")
    m.add_constraints(z + a >= 10, name="con2")
    m.add_constraints(z - a <= 5, name="con1")
    m.add_objective(z + 2 * a)
    return m


def test_model_to_netcdf_keeps_insertion_order(
    unsorted_model: Model, tmp_path: Path
) -> None:
    fn = tmp_path / "test.nc"
    unsorted_model.to_netcdf(fn)
    p = read_netcdf(fn)

    assert list(p.variables) == ["z", "a"]
    assert list(p.expressions) == ["y", "b"]
    assert list(p.constraints) == ["con2", "con1"]
    assert_model_equal(unsorted_model, p)
    A, A_read = unsorted_model.matrices.A, p.matrices.A
    assert A is not None and A_read is not None
    np.testing.assert_array_equal(A.toarray(), A_read.toarray())


def test_model_to_netcdf_scipy_scalar_constraint(tmp_path: Path) -> None:
    m = Model()
    x = m.add_variables(lower=0, name="x")
    m.add_constraints(x >= 1, name="c_ge")
    m.add_constraints(x, "==", 2, name="c_eq")
    m.add_objective(x)

    fn = tmp_path / "scalar_scipy.nc"
    m.to_netcdf(fn, engine="scipy")
    reloaded = read_netcdf(fn, engine="scipy")
    assert_model_equal(m, reloaded)


def test_read_netcdf_inconsistent_order_attr_raises(
    unsorted_model: Model, tmp_path: Path
) -> None:
    fn = tmp_path / "test.nc"
    unsorted_model.to_netcdf(fn)
    ds = xr.load_dataset(fn)
    ds.attrs[CONTAINER_ORDER_ATTR.format("variables")] = json.dumps(["z"])
    ds.to_netcdf(fn)

    with pytest.raises(ValueError, match="Stored variables order"):
        read_netcdf(fn)


@pytest.fixture
def mixed_store_model(backend: Model) -> Model:
    m = backend
    i = pd.RangeIndex(4, name="i")
    x = m.add_variables(0, 10, coords=[i], name="x")
    b = m.add_variables(binary=True, coords=[i], name="b")
    m.add_expressions(3 * x + 1, name="e")
    flipped = m.add_constraints(x - b >= 0, name="flipped")
    (flipped.to_dense if m.sparse else flipped.to_sparse)()
    m.add_expressions(flipped.lhs, name="flipped")
    m.add_objective(2 * x.sum() + b.sum())
    mask = xr.DataArray([True, False, True, True], coords=[i])
    m.add_constraints(2 * x >= 1, name="masked", mask=mask)
    sign = xr.DataArray(["<=", ">=", "=", "<="], coords=[i])
    m.add_constraints(x + b, sign, 3, name="mixed")
    m.add_indicator_constraints(b, 1, x <= 5, name="indicator")
    m.add_constraints(x.sum() <= 20, name="soft").soften(10)
    m.constraints["masked"].dual = xr.DataArray(np.arange(4.0), coords=[i])
    m.constraints.set_blocks(np.arange(m._xCounter) % 2)
    return m


def test_model_to_netcdf_round_trip_keeps_stores(
    mixed_store_model: Model, tmp_path: Path
) -> None:
    m = mixed_store_model
    fn = tmp_path / "stores.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert p.constraints["flipped"].lhs.is_sparse != m.sparse
    assert p.expressions["flipped"].is_sparse != m.sparse
    for name, con in m.constraints.items():
        got = p.constraints[name]
        assert got.lhs.is_sparse == con.lhs.is_sparse
        assert_conequal(con, got, strict=True)
        xr.testing.assert_equal(got.labels, con.labels)
        xr.testing.assert_equal(got.data["blocks"], con.data["blocks"])
    got_data, want_data = p.constraints["masked"].data, m.constraints["masked"].data
    xr.testing.assert_equal(got_data["dual"], want_data["dual"])
    pairs = [
        (p.expressions["e"], m.expressions["e"]),
        (p.expressions["flipped"], m.expressions["flipped"]),
        (p.objective.expression, m.objective.expression),
    ]
    for got_expr, want_expr in pairs:
        assert isinstance(got_expr, LinearExpression)
        assert isinstance(want_expr, LinearExpression)
        assert got_expr.is_sparse == want_expr.is_sparse
        assert_equivalent(got_expr, want_expr)
    assert_model_equal(m, p)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("tz", ["UTC", "Europe/Amsterdam"])
def test_model_to_netcdf_tz_aware_coords(tz: str, sparse: bool, tmp_path: Path) -> None:
    time = pd.date_range("2020-03-29", periods=4, freq="h", tz=tz, name="time")
    m = Model(sparse=sparse)
    x = m.add_variables(lower=0, coords=[time], name="x")
    m.add_constraints(x >= 1, name="c")
    m.add_objective(x.sum())
    m.parameters = m.parameters.assign(snapshots=("snapshot", time.rename(None)))

    fn = tmp_path / "tz.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)
    assert_model_equal(m, p)
    assert p.parameters.equals(m.parameters)
    assert str(pd.DatetimeIndex(p.parameters["snapshots"].values).tz) == tz
    for obj in (p.variables["x"], p.constraints["c"]):
        assert obj.indexes["time"].equals(time)
        assert str(obj.indexes["time"].tz) == tz


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("tz", ["UTC", "Europe/Amsterdam"])
def test_model_to_netcdf_tz_aware_aux_coords(
    tz: str, sparse: bool, tmp_path: Path
) -> None:
    time = pd.date_range("2020-03-29", periods=4, freq="h", tz=tz)
    coords = xr.Coordinates({"snapshot": np.arange(4), "time": ("snapshot", time)})
    m = Model(sparse=sparse)
    x = m.add_variables(lower=0, coords=coords, name="x")
    m.add_constraints(x >= 1, name="c")
    m.add_objective(x.sum())

    fn = tmp_path / "tz_aux.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)
    assert_model_equal(m, p)
    for obj in (p.variables["x"], p.constraints["c"]):
        aux = pd.DatetimeIndex(obj.coords["time"].values)
        assert aux.equals(time)
        assert str(aux.tz) == tz


TUPLE_LEVELS: dict[str, list[Any]] = {
    "str": ["a", "b"],
    "int": [1, 2],
    "datetime": list(pd.date_range("2020-01-01", periods=2, freq="h")),
    "tz": list(pd.date_range("2020-03-29", periods=2, freq="h", tz="Europe/Amsterdam")),
}


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("level", TUPLE_LEVELS)
def test_model_to_netcdf_tuple_labels(level: str, sparse: bool, tmp_path: Path) -> None:
    """Tuples label a flat dimension, e.g. `(period, timestep)` snapshots."""
    tuples = [(period, step) for period in (2030, 2040) for step in TUPLE_LEVELS[level]]
    snapshot = pd.Index(tuples, tupleize_cols=False, name="snapshot")
    m = Model(sparse=sparse)
    x = m.add_variables(lower=0, coords=[snapshot], name="x")
    m.add_constraints(x >= 1, name="c")
    m.add_objective(x.sum())
    values = snapshot.rename(None).to_numpy()
    m.parameters = m.parameters.assign(snapshots=("snapshot", values))

    fn = tmp_path / "tuples.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)
    assert_model_equal(m, p)
    assert p.parameters["snapshots"].values.tolist() == tuples
    for obj in (p.variables["x"], p.constraints["c"]):
        assert obj.indexes["snapshot"].tolist() == tuples

    if "highs" not in available_solvers:
        return
    # as `Model.solve(remote=...)` does with the model solved elsewhere
    p.solve("highs")
    m.status = p.status
    m.variables["x"].solution = p.variables["x"].solution
    m.constraints["c"].dual = p.constraints["c"].dual
    assert m.variables["x"].solution.indexes["snapshot"].tolist() == tuples
    assert m.variables["x"].solution.values.tolist() == [1.0] * 4


@pytest.mark.parametrize(
    ("tuples", "match"),
    [
        ([(1, "a"), (2,)], "unequal length"),
        ([(1, "a"), ("b", 2)], "mixed types"),
        ([(1, "a"), "b"], "other values"),
    ],
)
def test_model_to_netcdf_tuple_labels_invalid(
    tuples: list[tuple], match: str, tmp_path: Path
) -> None:
    m = Model()
    m.add_variables(coords=[pd.Index(tuples, tupleize_cols=False, name="i")], name="x")
    with pytest.raises(TypeError, match=match):
        m.to_netcdf(tmp_path / "invalid.nc")


@pytest.mark.parametrize("missing", [np.nan, None])
def test_model_to_netcdf_tuple_parameter_with_missing(
    missing: float | None, tmp_path: Path
) -> None:
    m = Model()
    m.add_variables(coords=[pd.RangeIndex(4, name="row")], name="x")
    pairs = np.empty(4, dtype=object)
    pairs[:] = [("a", 1), missing, ("b", 2), ("a", 1)]
    m.parameters["pairs"] = ("row", pairs)
    m.to_netcdf(fn := tmp_path / "pairs.nc")

    read = read_netcdf(fn).parameters["pairs"].values.tolist()
    assert pd.isna(read.pop(1))
    assert read == [("a", 1), ("b", 2), ("a", 1)]


def test_model_to_netcdf_tuple_level_name_collision(tmp_path: Path) -> None:
    m = Model()
    m.add_variables(coords=[pd.RangeIndex(2, name="row")], name="x")
    pairs = np.empty(2, dtype=object)
    pairs[:] = [("a", 1), ("b", 2)]
    m.parameters["pairs"] = ("row", pairs)
    m.parameters["pairs__level0"] = ("row", [100, 200])
    original = m.parameters.copy(deep=True)

    with pytest.raises(ValueError, match="pairs__level0' already exists"):
        m.to_netcdf(fn := tmp_path / "pairs.nc")
    assert not fn.exists()
    xr.testing.assert_identical(m.parameters, original)


def test_read_netcdf_pre_1_0_file_raises() -> None:
    with pytest.raises(ValueError, match="linopy <1.0"):
        read_netcdf(Path(__file__).parent / "data" / "pre-1.0-model.nc")


def test_read_netcdf_foreign_file_raises(tmp_path: Path) -> None:
    fn = tmp_path / "foreign.nc"
    xr.Dataset({"x": ("i", [1.0, 2.0])}).to_netcdf(fn)
    with pytest.raises(ValueError, match="not a linopy netcdf"):
        read_netcdf(fn)


def test_read_netcdf_missing_store_kind_raises(model: Model, tmp_path: Path) -> None:
    fn = tmp_path / "test.nc"
    model.to_netcdf(fn)
    ds = xr.load_dataset(fn)
    ds.attrs = {k: v for k, v in ds.attrs.items() if not k.endswith(STORE_KIND_ATTR)}
    ds.to_netcdf(fn)
    with pytest.raises(ValueError, match=STORE_KIND_ATTR):
        read_netcdf(fn)


@pytest.mark.skipif(not HAS_NETCDF4, reason="netCDF4 not installed")
def test_model_to_netcdf_compression(tmp_path: Path) -> None:
    m = Model()
    x = m.add_variables(lower=0, coords=[pd.RangeIndex(2000, name="i")], name="x")
    m.add_constraints(x + x.shift(i=1) >= 1, name="c").to_sparse()
    m.add_constraints(x <= 10, name="d")
    m.add_objective(x.sum())

    plain, packed = tmp_path / "plain.nc", tmp_path / "packed.nc"
    m.to_netcdf(plain, engine="netcdf4", compression=False)
    m.to_netcdf(
        packed,
        engine="netcdf4",
        compression={"zlib": True, "complevel": 4},
        encoding={"variables-x-lower": {"zlib": False}},
    )

    assert packed.stat().st_size < plain.stat().st_size / 2
    with xr.open_dataset(packed, engine="netcdf4") as ds:
        assert ds["variables-x-labels"].encoding["zlib"]
        assert not ds["variables-x-lower"].encoding["zlib"]
    assert_model_equal(m, read_netcdf(packed))


@pytest.mark.skipif(not HAS_NETCDF4, reason="netCDF4 not installed")
def test_model_to_netcdf_compression_non_numeric_coords(tmp_path: Path) -> None:
    m = Model()
    t = pd.date_range("2030", periods=24, freq="h", name="t")
    d = pd.timedelta_range("1h", periods=3, freq="h", name="d")
    n = pd.Index(["north", "south"], name="n")
    x = m.add_variables(lower=0, coords=[t, d, n], name="x")
    m.add_constraints(x >= 1, name="c").to_sparse()
    m.add_objective(x.sum())

    fn = tmp_path / "packed.nc"
    m.to_netcdf(fn, engine="netcdf4", compression={"zlib": True})

    with xr.open_dataset(fn, engine="netcdf4") as ds:
        for k in ["variables-x-t", "variables-x-d", "constraints-c-t"]:
            assert ds[k].encoding["zlib"], k
    assert_model_equal(m, read_netcdf(fn))


@pytest.mark.skipif(not HAS_NETCDF4, reason="netCDF4 not installed")
def test_model_to_netcdf_default_compression(model: Model, tmp_path: Path) -> None:
    def zlib(fn: Path) -> bool:
        with xr.open_dataset(fn, engine="netcdf4") as ds:
            return ds["variables-x-labels"].encoding["zlib"]

    model.to_netcdf(fn := tmp_path / "default.nc")
    assert zlib(fn)
    with xr.open_dataset(fn, engine="netcdf4") as ds:
        assert ds["variables-x-labels"].encoding["complevel"] == 3
    assert_model_equal(model, read_netcdf(fn))

    model.to_netcdf(fn := tmp_path / "off.nc", compression=False)
    assert not zlib(fn)


@pytest.mark.skipif(not HAS_NETCDF4, reason="netCDF4 not installed")
def test_model_to_netcdf_compression_keeps_array_encoding(
    model: Model, tmp_path: Path
) -> None:
    user_encoding = {"dtype": "float32", "complevel": 9}
    model.variables["x"].data["lower"].encoding = dict(user_encoding)

    model.to_netcdf(fn := tmp_path / "packed.nc", engine="netcdf4")

    with xr.open_dataset(fn, engine="netcdf4") as ds:
        enc = ds["variables-x-lower"].encoding
        assert (enc["dtype"], enc["zlib"], enc["complevel"]) == ("float32", True, 9)
    assert model.variables["x"].data["lower"].encoding == user_encoding
    assert model.variables["x"].data["labels"].encoding == {}


@pytest.mark.parametrize("compression", [True, {"zlib": True, "complevel": 4}])
def test_model_to_netcdf_compression_scipy(
    model: Model, tmp_path: Path, compression: bool | dict
) -> None:
    fn = tmp_path / "scipy.nc"
    model.to_netcdf(fn, engine="scipy", compression=compression)
    assert_model_equal(model, read_netcdf(fn))


def test_model_to_netcdf_masked_variable_nan_bounds(tmp_path: Path) -> None:
    m = Model()
    i = pd.RangeIndex(3, name="i")
    lower = xr.DataArray([0.0, np.nan, 2.0], coords=[i])
    mask = xr.DataArray([True, False, True], coords=[i])
    x = m.add_variables(lower, 5, coords=[i], name="x", mask=mask)
    m.add_objective(x.sum())

    fn = tmp_path / "masked_nan_bounds.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert_model_equal(m, p)
    assert_model_equal(m, p.copy())


@pytest.mark.skipif("highs" not in available_solvers, reason="HiGHS not installed")
def test_netcdf_solve_preserves_fractional_solution(tmp_path: Path) -> None:
    """The remote solve writes a model twice, before and after the solve."""
    m = Model()
    x = m.add_variables(lower=1.25, name="x")
    m.add_objective(x)
    m.to_netcdf(tmp_path / "input.nc")

    remote = read_netcdf(tmp_path / "input.nc")
    assert remote.solve(solver_name="highs") == ("ok", "optimal")
    remote.to_netcdf(tmp_path / "result.nc")

    solved = read_netcdf(tmp_path / "result.nc")
    assert solved.variables["x"].solution.item() == 1.25


def test_model_to_netcdf_with_sense(model: Model, tmp_path: Path) -> None:
    m = model
    m.objective.sense = "max"
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert_model_equal(m, p)


def test_model_to_netcdf_with_dash_names(
    model_with_dash_names: Model, tmp_path: Path
) -> None:
    m = model_with_dash_names
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert_model_equal(m, p)


def test_model_to_netcdf_with_dash_named_parameters(
    model: Model, tmp_path: Path
) -> None:
    m = model
    m.parameters["my-param"] = xr.DataArray(
        [5, 6], dims=["my-dim"], coords={"my-dim": ["a", "b"]}
    )
    m.parameters.attrs["my-attr"] = "kept"
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert_model_equal(m, p)
    assert p.parameters.attrs == m.parameters.attrs


@pytest.mark.parametrize(
    "engine",
    [
        "scipy",
        pytest.param(
            "netcdf4",
            marks=pytest.mark.skipif(not HAS_NETCDF4, reason="netCDF4 not installed"),
        ),
    ],
)
@pytest.mark.parametrize("values", [["a", np.nan], ["a", "b"], [np.nan, np.nan]])
def test_object_parameters_round_trip(
    model: Model, tmp_path: Path, values: list[Any], engine: str
) -> None:
    model.parameters["s"] = xr.DataArray(
        np.array(values, dtype=object), dims=["label"], attrs={"unit": "label"}
    )
    model.to_netcdf(fn := tmp_path / "test.nc", engine=engine)

    read = read_netcdf(fn).parameters
    assert read["s"].dtype == object
    xr.testing.assert_identical(read, model.parameters)


@pytest.mark.parametrize("values", [["a", 1], [1, 2.0], ["a", np.nan, b"b"]])
def test_mixed_object_parameters_are_refused(
    model: Model, tmp_path: Path, values: list[Any]
) -> None:
    model.parameters["s"] = xr.DataArray(np.array(values, dtype=object), dims=["label"])
    with pytest.raises(TypeError, match="mixed types"):
        model.to_netcdf(tmp_path / "test.nc")


def test_object_parameter_categories_name_collision(
    model: Model, tmp_path: Path
) -> None:
    model.parameters["s"] = ("label", np.array(["a", "b"], dtype=object))
    model.parameters["s__categories"] = ("label", [100, 200])

    with pytest.raises(ValueError, match="s__categories' already exists"):
        model.to_netcdf(fn := tmp_path / "test.nc")
    assert not fn.exists()


def test_parameter_coords_without_data_round_trip(model: Model, tmp_path: Path) -> None:
    model.parameters = model.parameters.assign_coords(unused=["a", "b"])
    model.to_netcdf(fn := tmp_path / "test.nc")

    xr.testing.assert_identical(read_netcdf(fn).parameters, model.parameters)


def test_model_to_netcdf_with_status_and_condition(
    model_with_dash_names: Model, tmp_path: Path
) -> None:
    m = model_with_dash_names
    fn = tmp_path / "test.nc"
    m._status = "ok"
    m._termination_condition = "optimal"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert_model_equal(m, p)


def test_pickle_model(model_with_dash_names: Model, tmp_path: Path) -> None:
    m = model_with_dash_names
    fn = tmp_path / "test.nc"
    m._status = "ok"
    m._termination_condition = "optimal"

    with open(fn, "wb") as f:
        pickle.dump(m, f)

    with open(fn, "rb") as f:
        p = pickle.load(f)

    assert_model_equal(m, p)


def test_model_to_netcdf_aux_coords(tmp_path: Path, backend: Model) -> None:
    m = backend
    coords = xr.Coordinates(
        {
            "snapshot": np.arange(4),
            "time": ("snapshot", pd.date_range("2020-01-01", periods=4, freq="h")),
            "period": ("snapshot", [2020, 2020, 2030, 2030]),
        }
    )
    x = m.add_variables(lower=0, coords=coords, name="x")
    assert {"time", "period"} <= set(x.coords)
    m.add_constraints(x >= 1, name="c")
    m.add_expressions(2 * x, name="e")
    m.add_constraints(x.sel(snapshot=0) >= 2, name="c-first")
    m.add_objective(x.sum())
    m.parameters["demand"] = xr.DataArray(np.ones(4), coords=coords)
    m.parameters["my-param"] = m.parameters["demand"].sel(snapshot=1)

    fn = tmp_path / "test_aux_coords.nc"
    m.to_netcdf(fn)
    assert_model_equal(m, read_netcdf(fn))


def test_model_to_netcdf_with_expressions(
    model_with_expressions: Model, tmp_path: Path
) -> None:
    m = model_with_expressions
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert set(p.expressions) == {"lin", "quad", "mixed-dims-expr"}
    assert_model_equal(m, p)


def test_model_to_netcdf_linear_expression(
    model_with_expressions: Model, tmp_path: Path
) -> None:
    m = model_with_expressions
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert isinstance(p.expressions["lin"], LinearExpression)
    assert not isinstance(p.expressions["lin"], QuadraticExpression)
    assert_exprequal(m.expressions["lin"], p.expressions["lin"])


def test_model_to_netcdf_quadratic_expression(
    model_with_expressions: Model, tmp_path: Path
) -> None:
    m = model_with_expressions
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert isinstance(p.expressions["quad"], QuadraticExpression)
    assert p.expressions["quad"].data.sizes[FACTOR_DIM] == 2
    assert_exprequal(m.expressions["quad"], p.expressions["quad"])


def test_model_to_netcdf_quadratic_objective(tmp_path: Path) -> None:
    """A quadratic objective survives the round-trip as a QP, not an LP."""
    m = Model()
    x = m.add_variables(4, pd.Series([8, 10]), name="x")
    m.add_objective((x * x + 2 * x).sum())

    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert isinstance(p.objective.expression, QuadraticExpression)
    assert_model_equal(m, p)


def test_model_to_netcdf_expression_dash_name(
    model_with_expressions: Model, tmp_path: Path
) -> None:
    m = model_with_expressions
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert "mixed-dims-expr" in p.expressions
    assert p.expressions["mixed-dims-expr"].name == "mixed-dims-expr"


def test_model_to_netcdf_masked_expression(
    model_with_masked_expression: Model, tmp_path: Path
) -> None:
    m = model_with_masked_expression
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert_model_equal(m, p)

    masked = p.expressions["masked"]
    np.testing.assert_array_equal(
        masked.vars.values, m.expressions["masked"].vars.values
    )
    assert np.isnan(masked.coeffs.values[3:]).all()


def test_model_to_netcdf_expression_labels_stay_valid(
    model_with_expressions: Model, tmp_path: Path
) -> None:
    m = model_with_expressions
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    valid_labels = set(p.variables.flat.labels)
    labels = p.expressions["lin"].vars.values.ravel()
    assert all(label == -1 or label in valid_labels for label in labels)

    # "lin" is `x + 1`, so its single term per element should equal x's own labels.
    x_labels = p.variables["x"].labels
    lin_labels = p.expressions["lin"].vars.isel(_term=0)
    xr.testing.assert_equal(lin_labels.rename(None), x_labels.rename(None))


def test_model_to_netcdf_empty_expressions(model: Model, tmp_path: Path) -> None:
    m = model
    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert len(p.expressions) == 0
    assert_model_equal(m, p)

    raw = xr.load_dataset(fn)
    assert not any(str(k).startswith("expressions") for k in raw)


def test_model_to_netcdf_preserves_exprname_counter(
    model: Model, tmp_path: Path
) -> None:
    m = model
    x = m.variables["x"]
    m.add_expressions(x + 1)
    m.add_expressions(x + 2)

    fn = tmp_path / "test.nc"
    m.to_netcdf(fn)
    p = read_netcdf(fn)

    assert p._exprnameCounter == m._exprnameCounter == 2
    new_expr = p.add_expressions(p.variables["x"] + 3)
    assert new_expr.name == "expr2"


def test_pickle_model_with_expressions(
    model_with_expressions: Model, tmp_path: Path
) -> None:
    m = model_with_expressions
    fn = tmp_path / "test.pkl"

    with open(fn, "wb") as f:
        pickle.dump(m, f)

    with open(fn, "rb") as f:
        p = pickle.load(f)

    assert_model_equal(m, p)
    assert p.expressions["lin"].model is p


@pytest.mark.skipif("gurobi" not in licensed_solvers, reason="Gurobipy not installed")
def test_to_file_lp(model: Model, tmp_path: Path) -> None:
    import gurobipy

    fn = tmp_path / "test.lp"
    model.to_file(fn)

    gurobipy.read(str(fn))


@pytest.mark.skipif("gurobi" not in licensed_solvers, reason="Gurobipy not installed")
def test_to_file_lp_explicit_coordinate_names(model: Model, tmp_path: Path) -> None:
    import gurobipy

    fn = tmp_path / "test.lp"
    model.to_file(fn, io_api="lp", explicit_coordinate_names=True)

    gurobipy.read(str(fn))


@pytest.mark.skipif("gurobi" not in licensed_solvers, reason="Gurobipy not installed")
def test_to_file_lp_None(model: Model) -> None:
    import gurobipy

    fn: str | None = None
    model.to_file(fn)

    fn_path = model.get_problem_file()
    gurobipy.read(str(fn_path))


@pytest.mark.skipif(
    not {"gurobi", "highs"}.issubset(licensed_solvers),
    reason="Gurobipy of highspy not installed",
)
def test_to_file_mps(model: Model, tmp_path: Path) -> None:
    import gurobipy

    fn = tmp_path / "test.mps"
    model.to_file(fn)

    gurobipy.read(str(fn))


def read_mps_with_highs(fn: Path) -> Any:
    """Read an MPS file with HiGHS, keeping every entry HiGHS can hold."""
    import highspy

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("small_matrix_value", 1e-12)
    h.setOptionValue("large_matrix_value", np.inf)
    h.readModel(str(fn))
    return h


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
@pytest.mark.parametrize("coeff", [5e-10, 2e-12, 1e16])
def test_to_file_mps_keeps_small_and_large_coefficients(
    coeff: float, tmp_path: Path
) -> None:
    # HiGHS drops entries with |value| <= 1e-9 by default (#1182)
    m = Model()
    x = m.add_variables(lower=0, name="x")
    y = m.add_variables(lower=0, name="y")
    m.add_constraints(coeff * x + y >= 1e-3, name="c")
    m.add_objective(1.0 * x + coeff * x * x + y * y)

    fn = tmp_path / "test.mps"
    m.to_file(fn, io_api="mps")

    h = read_mps_with_highs(fn)
    assert list(h.getLp().a_matrix_.value_) == [coeff, 1.0]
    # x*x is stored as 0.5 * x' Q x, so the diagonal holds twice the coefficient
    assert list(h.getModel().hessian_.value_) == [2 * coeff, 2.0]


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
@pytest.mark.parametrize("quadratic", [False, True])
def test_to_file_mps_warns_on_unrepresentable_coefficient(
    quadratic: bool, tmp_path: Path
) -> None:
    # 1e-12 is the lowest cut HiGHS allows; it cannot hold entries at or below it
    m = Model()
    x = m.add_variables(lower=0, name="x")
    y = m.add_variables(lower=0, name="y")
    m.add_constraints(x + y >= 1, name="c")
    if quadratic:
        m.add_objective(x + 4e-13 * x * x + y * y)
        match = "quadratic objective"
    else:
        m.add_constraints(5e-13 * x + y >= 1e-3, name="d")
        m.add_objective(1.0 * x)
        match = "constraint matrix"

    fn = tmp_path / "test.mps"
    with pytest.warns(UserWarning, match=match):
        m.to_file(fn, io_api="mps")

    h = read_mps_with_highs(fn)
    if quadratic:
        assert [v for v in h.getModel().hessian_.value_ if v] == [2.0]
    else:
        assert list(h.getLp().a_matrix_.value_) == [1.0, 1.0, 1.0]


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
@pytest.mark.parametrize("quadratic", [False, True])
def test_highs_build_raises_on_rejected_coefficients(quadratic: bool) -> None:
    from linopy.solvers import Highs

    m = Model()
    x = m.add_variables(lower=0, name="x")
    y = m.add_variables(lower=0, upper=1, name="y")
    # Both the constraint matrix and the Hessian are subject to large_matrix_value.
    if quadratic:
        m.add_constraints(x + y >= 1)
        m.add_objective(x + 1e16 * y * y)
        match = "HiGHS rejected the Hessian"
    else:
        m.add_constraints(x + 1e16 * y >= 1)
        m.add_objective(x + y)
        match = "HiGHS rejected the model"

    with pytest.raises(ValueError, match=match):
        Highs._build_solver_model(m.matrices, names=None, sos=[])


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
@pytest.mark.parametrize("io_api", ["lp", "mps"])
def test_highs_raises_on_rejected_model_file(io_api: str) -> None:
    m = Model()
    x = m.add_variables(lower=0, name="x")
    y = m.add_variables(lower=0, upper=1, name="y")
    m.add_constraints(x + 1e16 * y >= 1)
    m.add_objective(x + y)

    with pytest.raises(ValueError, match="HiGHS rejected the model file"):
        m.solve(solver_name="highs", io_api=io_api)


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
def test_highs_without_solution_is_not_ok() -> None:
    m = Model()
    x = m.add_variables(lower=0, upper=1, name="x")
    m.add_constraints(x >= 0)
    m.add_objective(-1 * x * x)

    assert m.solve(solver_name="highs", io_api="direct") == ("unknown", "unknown")


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
def test_highs_direct_accepts_matrix_warning() -> None:
    m = Model()
    x = m.add_variables(lower=0, name="x")
    y = m.add_variables(lower=0, upper=1, name="y")
    # HiGHS warns and drops the tiny coefficient, but accepts the model.
    m.add_constraints(x + 1e-10 * y >= 1)
    m.add_objective(x + y)

    assert m.solve(solver_name="highs", io_api="direct") == ("ok", "optimal")
    assert m.objective.value == pytest.approx(1)


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
@pytest.mark.parametrize(
    ("coefficient", "options"),
    [(2e15, {"large_matrix_value": 1e16}), (1e-10, {"small_matrix_value": 1e-12})],
)
def test_highs_direct_applies_matrix_limits_before_loading(
    coefficient: float, options: dict[str, Any]
) -> None:
    m = Model()
    x = m.add_variables(lower=0, name="x")
    y = m.add_variables(lower=0, upper=1, name="y")
    m.add_constraints(x + coefficient * y >= 1)
    m.add_constraints(y == 0)
    m.add_objective(x + y)

    assert m.solve(solver_name="highs", io_api="direct", **options) == ("ok", "optimal")
    assert coefficient in m.solver_model.getLp().a_matrix_.value_
    assert m.objective.value == pytest.approx(1)


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
def test_highs_direct_raises_on_rejected_named_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import highspy

    # Only the second submission carries names. Accept the initial sparse model.
    original = highspy.Highs.passModel

    def reject_named_model(self: Any, *args: Any) -> Any:
        if len(args) == 1 and args[0].lp_.col_names_:
            return highspy.HighsStatus.kError
        return original(self, *args)

    monkeypatch.setattr(highspy.Highs, "passModel", reject_named_model)
    m = Model(set_names_in_solver_io=True)
    x = m.add_variables(lower=0, name="x")
    m.add_constraints(x >= 1)
    m.add_objective(1.0 * x)
    with pytest.raises(ValueError, match="HiGHS rejected the model with names"):
        m.solve(solver_name="highs", io_api="direct")


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
def test_highs_build_raises_on_rejected_option() -> None:
    from linopy.solvers import Highs

    m = Model()
    x = m.add_variables(lower=0, name="x")
    m.add_constraints(x >= 1, name="c")
    m.add_objective(1.0 * x)

    with pytest.raises(ValueError, match="small_matrix_value"):
        Highs._build_solver_model(
            m.matrices, names=None, sos=[], options={"small_matrix_value": 1e-13}
        )


@pytest.mark.skipif("highs" not in available_solvers, reason="Highspy not installed")
def test_to_file_mps_keeps_row_with_zero_coefficient(tmp_path: Path) -> None:
    m = Model()
    x = m.add_variables(lower=0, name="x")
    m.add_constraints(0 * x >= -1, name="c")
    m.add_objective(1.0 * x)

    fn = tmp_path / "test.mps"
    m.to_file(fn, io_api="mps")

    lp = read_mps_with_highs(fn).getLp()
    assert lp.num_row_ == 1
    assert list(lp.a_matrix_.value_) == []


@pytest.mark.skipif("gurobi" not in available_solvers, reason="Gurobipy not installed")
def test_to_file_invalid(model: Model, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        fn = tmp_path / "test.failedtype"
        model.to_file(fn)


@pytest.mark.skipif("gurobi" not in licensed_solvers, reason="Gurobipy not installed")
def test_to_gurobipy(model: Model) -> None:
    gm = model.to_gurobipy()
    assert gm.NumVars > 0


@pytest.mark.skipif("highs" not in licensed_solvers, reason="Highspy not installed")
@pytest.mark.parametrize("set_names", [True, False])
def test_to_highspy(model: Model, set_names: bool) -> None:
    lp = model.to_highspy(set_names=set_names).getLp()
    assert lp.num_col_ > 0
    assert len(lp.col_names_) == (lp.num_col_ if set_names else 0)
    assert len(lp.row_names_) == (lp.num_row_ if set_names else 0)


@pytest.mark.skipif("mosek" not in available_solvers, reason="Mosek not installed")
def test_to_mosek(model: Model) -> None:
    task = model.to_mosek()
    assert task.getnumvar() > 0


@pytest.mark.skipif("xpress" not in licensed_solvers, reason="Xpress not installed")
def test_to_xpress(model: Model) -> None:
    p = model.to_xpress()
    assert p.attributes.cols > 0
    assert p.attributes.rows > 0


def _gurobi_names(gm: Any) -> tuple[list[str], list[str]]:
    gm.update()
    return [v.VarName for v in gm.getVars()], [c.ConstrName for c in gm.getConstrs()]


SOLVER_IO: dict[
    str, tuple[Callable[..., Any], Callable[[Any], tuple[list[str], list[str]]]]
] = {
    "highs": (
        Model.to_highspy,
        lambda h: (list(h.getLp().col_names_), list(h.getLp().row_names_)),
    ),
    "gurobi": (Model.to_gurobipy, _gurobi_names),
    "xpress": (
        Model.to_xpress,
        lambda p: (
            [v.name for v in p.getVariable()],
            [c.name for c in p.getConstraint()],
        ),
    ),
    "mosek": (
        Model.to_mosek,
        lambda task: (
            [task.getvarname(i) for i in range(task.getnumvar())],
            [task.getconname(i) for i in range(task.getnumcon())],
        ),
    ),
}


@pytest.mark.parametrize("solver", SOLVER_IO)
@pytest.mark.parametrize(
    "model_default,set_names,expected",
    [
        (False, None, False),
        (True, None, True),
        (False, True, True),
        (True, False, False),
    ],
)
def test_to_solver_set_names(
    model: Model,
    solver: str,
    model_default: bool,
    set_names: bool | None,
    expected: bool,
) -> None:
    usable = available_solvers if solver == "mosek" else licensed_solvers
    if solver not in usable:
        pytest.skip(f"{solver} not installed")
    to_solver, names = SOLVER_IO[solver]
    named = to_solver(model, set_names=True)
    model.set_names_in_solver_io = model_default
    built = to_solver(model, set_names=set_names)
    assert (names(built) == names(named)) == expected


@pytest.mark.skipif("cupdlpx" not in licensed_solvers, reason="cuPDLPx not installed")
def test_to_cupdlpx(model: Model) -> None:
    cu = model.to_cupdlpx()
    assert cu is not None


@pytest.mark.skipif("cuopt" not in licensed_solvers, reason="cuOpt not installed")
def test_to_cuopt(model: Model) -> None:
    dm = model.to_cuopt()
    assert len(dm.get_objective_coefficients()) > 0
    assert len(dm.get_constraint_lower_bounds()) > 0


def test_model_set_names_in_solver_io_default() -> None:
    assert Model().set_names_in_solver_io is False


@pytest.mark.skipif("highs" not in licensed_solvers, reason="Highspy not installed")
def test_model_set_names_in_solver_io(model: Model) -> None:
    model.solve(solver_name="highs", io_api="direct")
    expected_obj = model.objective.value

    assert len(model.solver_model.getLp().col_names_) == 0

    model.set_names_in_solver_io = True
    status, _ = model.solve(solver_name="highs", io_api="direct")
    assert status == "ok"
    assert len(model.solver_model.getLp().col_names_) > 0
    assert model.objective.value == pytest.approx(expected_obj)


@pytest.mark.skipif("highs" not in licensed_solvers, reason="Highspy not installed")
def test_highs_direct_qp_keeps_hessian_with_names() -> None:
    m = Model()
    x = m.add_variables(coords=[pd.RangeIndex(2, name="i")], name="x")
    m.add_constraints(x.sum() >= 1)
    m.add_objective((x * x).sum() + x.sum())
    m.solve(solver_name="highs", io_api="direct", set_names=True)
    assert m.objective.value == pytest.approx(1.5)


def _highs_semi_continuous_model() -> Model:
    m = Model()
    s = m.add_variables(lower=2, upper=10, name="s", semi_continuous=True)
    x = m.add_variables(lower=0, upper=10, name="x")
    m.add_constraints(s + x >= 1.5, name="demand")
    m.add_objective(s + 3 * x)
    return m


def _highs_no_constraints_model() -> Model:
    m = Model()
    x = m.add_variables(lower=1, upper=4, coords=[pd.RangeIndex(2, name="i")])
    n = m.add_variables(lower=0, upper=3, integer=True, name="n")
    m.add_objective(x.sum() - 2 * n)
    return m


@pytest.mark.skipif("highs" not in licensed_solvers, reason="Highspy not installed")
@pytest.mark.parametrize(
    "build,expected",
    [(_highs_semi_continuous_model, 2.0), (_highs_no_constraints_model, -4.0)],
)
def test_highs_direct_known_optimum(
    build: Callable[[], Model], expected: float
) -> None:
    m = build()
    assert m.solve(solver_name="highs", io_api="direct")[0] == "ok"
    assert m.objective.value == pytest.approx(expected)


@pytest.mark.parametrize(
    "io_api,fn",
    [("mps", "problem.lp"), ("lp", "problem.mps"), ("lp-polars", "problem.mps")],
)
def test_to_file_rejects_mismatched_extension(
    model: Model, tmp_path: Path, io_api: str, fn: str
) -> None:
    with pytest.raises(ValueError, match="does not match io_api"):
        model.to_file(tmp_path / fn, io_api=io_api)
    assert not (tmp_path / fn).exists()


def test_to_blocks(tmp_path: Path) -> None:
    m: Model = Model()

    lower: pd.Series = pd.Series(range(20))
    upper: pd.Series = pd.Series(range(30, 50))
    x = m.add_variables(lower, upper)
    y = m.add_variables(lower, upper)

    m.add_constraints(x + y, LESS_EQUAL, 10)

    m.add_objective(2 * x + 3 * y)

    m.blocks = xr.DataArray([1] * 10 + [2] * 10)

    with pytest.raises(NotImplementedError):
        m.to_block_files(tmp_path)


class TestSignedNumberExpr:
    """Test the signed_number helper function for LP file formatting."""

    def test_positive_numbers(self) -> None:
        """Positive numbers should get a '+' prefix."""
        df = pl.DataFrame({"value": [1.0, 2.5, 100.0]})
        result = df.select(pl.concat_str(signed_number(pl.col("value"))))
        values = result.to_series().to_list()
        assert values == ["+1.0", "+2.5", "+100.0"]

    def test_negative_numbers(self) -> None:
        """Negative numbers should not get a '+' prefix (already have '-')."""
        df = pl.DataFrame({"value": [-1.0, -2.5, -100.0]})
        result = df.select(pl.concat_str(signed_number(pl.col("value"))))
        values = result.to_series().to_list()
        assert values == ["-1.0", "-2.5", "-100.0"]

    def test_positive_zero(self) -> None:
        """Positive zero should get a '+' prefix."""
        df = pl.DataFrame({"value": [0.0]})
        result = df.select(pl.concat_str(signed_number(pl.col("value"))))
        values = result.to_series().to_list()
        assert values == ["+0.0"]

    def test_negative_zero(self) -> None:
        """Negative zero is normalized to +0.0 - this is the bug fix."""
        # Create negative zero using numpy
        neg_zero = np.float64(-0.0)
        df = pl.DataFrame({"value": [neg_zero]})
        result = df.select(pl.concat_str(signed_number(pl.col("value"))))
        values = result.to_series().to_list()
        # The key assertion: should NOT be "+-0.0", -0.0 is normalized to +0.0
        assert values == ["+0.0"]
        assert "+-" not in values[0]

    def test_mixed_values_including_negative_zero(self) -> None:
        """Test a mix of positive, negative, and zero values."""
        neg_zero = np.float64(-0.0)
        df = pl.DataFrame({"value": [1.0, -1.0, 0.0, neg_zero, 2.5, -2.5]})
        result = df.select(pl.concat_str(signed_number(pl.col("value"))))
        values = result.to_series().to_list()
        # -0.0 is normalized to +0.0
        assert values == ["+1.0", "-1.0", "+0.0", "+0.0", "+2.5", "-2.5"]
        # No value should contain "+-"
        for v in values:
            assert "+-" not in v


@pytest.mark.skipif("gurobi" not in licensed_solvers, reason="Gurobipy not installed")
def test_to_file_lp_with_negative_zero_bounds(tmp_path: Path) -> None:
    """
    Test that LP files with negative zero bounds are valid.

    This is a regression test for the bug where -0.0 bounds would produce
    invalid LP file syntax like "+-0.0 <= x1 <= +0.0".

    See: https://github.com/PyPSA/linopy/issues/XXX
    """
    import gurobipy

    m = Model()

    # Create bounds that could produce -0.0
    # Using numpy to ensure we can create actual negative zeros
    lower = pd.Series([np.float64(-0.0), np.float64(0.0), np.float64(-0.0)])
    upper = pd.Series([np.float64(0.0), np.float64(-0.0), np.float64(1.0)])

    m.add_variables(lower, upper, name="x")
    m.add_objective(m.variables["x"].sum())

    fn = tmp_path / "test_neg_zero.lp"
    m.to_file(fn)

    # Read the LP file content and verify no "+-" appears
    with open(fn) as f:
        content = f.read()
    assert "+-" not in content, f"Found invalid '+-' in LP file: {content}"

    # Verify Gurobi can read it without errors
    gurobipy.read(str(fn))


@pytest.mark.skipif("gurobi" not in licensed_solvers, reason="Gurobipy not installed")
def test_to_file_lp_with_negative_zero_coefficients(tmp_path: Path) -> None:
    """
    Test that LP files with negative zero coefficients are valid.

    Coefficients can also potentially be -0.0 due to floating point arithmetic.
    """
    import gurobipy

    m = Model()

    x = m.add_variables(name="x", lower=0, upper=10)
    y = m.add_variables(name="y", lower=0, upper=10)

    # Create an expression where coefficients could become -0.0
    # through arithmetic operations
    coeff = np.float64(-0.0)
    expr = coeff * x + 1 * y

    m.add_constraints(expr <= 5)
    m.add_objective(x + y)

    fn = tmp_path / "test_neg_zero_coeffs.lp"
    m.to_file(fn)

    # Read the LP file content and verify no "+-" appears
    with open(fn) as f:
        content = f.read()
    assert "+-" not in content, f"Found invalid '+-' in LP file: {content}"

    # Verify Gurobi can read it without errors
    gurobipy.read(str(fn))


def test_to_file_lp_same_sign_constraints(tmp_path: Path) -> None:
    """Test LP writing when all constraints have the same sign operator."""
    m = Model()
    N = np.arange(5)
    x = m.add_variables(coords=[N], name="x")
    # All constraints use <=
    m.add_constraints(x <= 10, name="upper")
    m.add_constraints(x <= 20, name="upper2")
    m.add_objective(x.sum())

    fn = tmp_path / "same_sign.lp"
    m.to_file(fn)
    content = fn.read_text()
    assert "s.t." in content
    assert "<=" in content


def test_to_file_lp_mixed_sign_constraints(tmp_path: Path) -> None:
    """Test LP writing when constraints have different sign operators."""
    m = Model()
    N = np.arange(5)
    x = m.add_variables(coords=[N], name="x")
    # Mix of <= and >= constraints in the same container
    m.add_constraints(x <= 10, name="upper")
    m.add_constraints(x >= 1, name="lower")
    m.add_constraints(2 * x == 8, name="eq")
    m.add_objective(x.sum())

    fn = tmp_path / "mixed_sign.lp"
    m.to_file(fn)
    content = fn.read_text()
    assert "s.t." in content
    assert "<=" in content
    assert ">=" in content
    assert "=" in content


class TestLPBinaryBounds:
    """LP export honors binary bounds tightened below [0, 1] (#776)."""

    @pytest.fixture
    def make_tightened_model(self) -> Callable[[], Model]:
        def build() -> Model:
            m = Model()
            x = m.add_variables(
                binary=True, coords=[pd.RangeIndex(4, name="t")], name="x"
            )
            x.update(upper=pd.Series([1, 1, 0, 0], index=pd.RangeIndex(4, name="t")))
            m.add_constraints(x.sum() >= 2, name="atleast2")
            m.add_objective(-1 * x.sum())
            return m

        return build

    def test_default_bounds_omitted(self, tmp_path: Path) -> None:
        """A binary with the implied [0, 1] bounds gets no bounds section."""
        m = Model()
        b = m.add_variables(binary=True, coords=[pd.RangeIndex(3, name="t")], name="b")
        m.add_constraints(b.sum() >= 1, name="c")
        m.add_objective(b.sum())

        fn = tmp_path / "binary_default.lp"
        m.to_file(fn)
        assert "bounds" not in fn.read_text()

    def test_tightened_bounds_written(
        self, make_tightened_model: Callable[[], Model], tmp_path: Path
    ) -> None:
        """Per-element bounds tighter than [0, 1] reach the LP `bounds` section."""
        m = make_tightened_model()
        fn = tmp_path / "binary_tightened.lp"
        m.to_file(fn)

        bounds_section = fn.read_text().split("bounds")[1].split("binary")[0]
        for label in m.variables["x"].labels.values[2:]:
            assert f"x{label} <= +0.0" in bounds_section

    @pytest.mark.skipif(not licensed_solvers, reason="No solver installed")
    def test_lp_and_direct_agree(
        self, make_tightened_model: Callable[[], Model]
    ) -> None:
        """LP and direct paths see the same feasible set for tightened binaries."""
        solver = licensed_solvers[0]

        m_direct = make_tightened_model()
        m_direct.solve(solver_name=solver, io_api="direct")

        m_lp = make_tightened_model()
        m_lp.solve(solver_name=solver, io_api="lp")

        assert m_direct.objective.value == m_lp.objective.value == -2


def test_to_file_lp_sparse_vs_dense(tmp_path: Path) -> None:
    """Sparse and dense models produce identical LP output."""
    N = np.arange(5)
    texts = []
    for sparse in (True, False):
        m = Model(sparse=sparse)
        x = m.add_variables(coords=[N], name="x")
        y = m.add_variables(coords=[N], name="y")
        m.add_constraints(x + y <= 10, name="upper")
        m.add_constraints(x >= 1, name="lower")
        m.add_constraints(2 * x + y == 8, name="eq")
        m.add_objective(x.sum() + 2 * y.sum())
        fn = tmp_path / f"{sparse}.lp"
        m.to_file(fn)
        texts.append(fn.read_text())
    assert texts[0] == texts[1]


def test_to_file_lp_sparse_mixed_sign(tmp_path: Path) -> None:
    """LP writing for a mixed-sign constraint matches between backends."""
    N = pd.RangeIndex(4, name="i")
    texts = []
    for sparse in (True, False):
        m = Model(sparse=sparse)
        x = m.add_variables(coords=[N], name="x")

        def bound(m: Model, i: int) -> object:
            if i % 2:
                return x.at[i] >= i
            return x.at[i] <= 10

        m.add_constraints(bound, coords=[N], name="mixed")
        assert m.constraints["mixed"].lhs.is_sparse == sparse
        m.add_objective(x.sum())
        fn = tmp_path / f"mixed_{sparse}.lp"
        m.to_file(fn)
        texts.append(fn.read_text())
    assert texts[0] == texts[1]


def _lp_constraint_section(m: Model, path: Path, slice_size: int = 2_000_000) -> str:
    m.to_file(path, progress=False, slice_size=slice_size)
    return path.read_text().split("s.t.\n\n")[1].split("\n\nbounds")[0]


@pytest.mark.parametrize(
    "slice_size",
    [
        pytest.param(2_000_000, id="default-slices"),
        pytest.param(1, id="slice-1"),
    ],
)
@pytest.mark.parametrize(
    ("scaled", "expected"),
    [
        pytest.param(
            True,
            "c0:\n+2.0 x0\n-4.0 x2\n<= 3.0\n"
            "c1:\n+1.0 x1\n-4.0 x3\n<= 3.0\n"
            "c2:\n+2.0 x0\n+1.0 x1\n>= -0.0\n",
            id="scaled",
        ),
        pytest.param(
            False,
            "c0:\n+1.0 x0\n-2.0 x2\n<= 1.5\n"
            "c1:\n+1.0 x1\n-2.0 x3\n<= 1.5\n"
            "c2:\n+1.0 x0\n+1.0 x1\n>= -0.0\n",
            id="unscaled",
        ),
    ],
)
def test_to_file_lp_constraint_section(
    tmp_path: Path,
    backend: Model,
    slice_size: int,
    scaled: bool,
    expected: str,
) -> None:
    m = backend
    i = pd.RangeIndex(2, name="i")
    row_scaling = 2.0 if scaled else 1.0
    x = m.add_variables(coords=[i], name="x", scaling=[1.0, 2.0] if scaled else 1.0)
    y = m.add_variables(coords=[i], name="y")
    m.add_constraints(x - 2 * y <= 1.5, name="a", scaling=row_scaling)
    m.add_constraints(x.sum() >= -0.0, name="b", scaling=row_scaling)
    m.add_objective(x.sum())

    fn = tmp_path / "constraints.lp"
    assert _lp_constraint_section(m, fn, slice_size) == expected


@pytest.mark.parametrize("slice_size", [2_000_000, 1], ids=["default", "slice-1"])
def test_to_file_lp_writes_empty_row_with_a_zero_term(
    tmp_path: Path, backend: Model, slice_size: int
) -> None:
    m = backend
    i = pd.RangeIndex(3, name="i")
    x = m.add_variables(coords=[i], name="x")
    coeffs = xr.DataArray([0, 1, 0], coords=[i])
    m.add_constraints(coeffs * x >= -5, name="a")
    m.add_constraints(LinearExpression(12, m) == 12, name="b")
    m.add_objective(x.sum())

    fn = tmp_path / "empty.lp"
    assert _lp_constraint_section(m, fn, slice_size) == (
        "c0:\n+0.0 x0\n>= -5.0\n"
        "c1:\n+1.0 x1\n>= -5.0\n"
        "c2:\n+0.0 x0\n>= -5.0\n"
        "c3:\n+0.0 x0\n= 0.0\n"
    )


@pytest.mark.skipif("highs" not in available_solvers, reason="highspy not installed")
@pytest.mark.parametrize(
    "io_api,fn",
    [("lp", "empty.lp"), ("lp-polars", "empty.lp"), ("mps", "empty.mps")],
)
def test_to_file_keeps_empty_row(tmp_path: Path, io_api: str, fn: str) -> None:
    import highspy

    m = Model()
    x = m.add_variables(lower=0, coords=[pd.RangeIndex(2, name="i")], name="x")
    m.add_constraints(x >= 1, name="a")
    m.add_constraints(LinearExpression(12, m) >= 1, name="b")
    m.add_objective(x.sum())
    m.to_file(tmp_path / fn, io_api=io_api)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.readModel(str(tmp_path / fn))
    assert h.getNumRow() == 3


def test_to_file_lp_raises_for_empty_row_without_any_variable(tmp_path: Path) -> None:
    m = Model()
    m.add_constraints(LinearExpression(12, m) >= 1, name="con")
    with pytest.raises(ValueError, match="no variable to write them with"):
        m.to_file(tmp_path / "empty.lp")


def test_to_file_lp_unsorted_constraint_labels(tmp_path: Path) -> None:
    m = Model()
    i = pd.RangeIndex(3, name="i")
    x = m.add_variables(coords=[i], name="x")
    y = m.add_variables(coords=[i], name="y")
    m.add_constraints(x + 2 * y <= 1, name="a")
    m.add_objective(x.sum())
    expected = _lp_constraint_section(m, tmp_path / "sorted.lp")

    con = m.constraints["a"]
    m.constraints.data["a"] = Constraint.from_dataset(
        con.data.isel(i=slice(None, None, -1)), m, "a"
    )
    assert not m.constraints["a"].to_polars()["labels"].is_sorted()
    assert _lp_constraint_section(m, tmp_path / "unsorted.lp") == expected


@pytest.mark.parametrize("two_d", [False, True], ids=["grid", "2d-coord"])
def test_named_linear_expression_reads_back_on_the_model_store(
    backend: Model, tmp_path: Path, two_d: bool
) -> None:
    i, j = pd.RangeIndex(3, name="i"), pd.RangeIndex(2, name="j")
    expr = 2 * backend.add_variables(coords=[i, j], name="x") + 1
    if two_d:
        expr = expr.assign_coords(two=(("i", "j"), np.arange(6).reshape(3, 2)))
    want = backend.add_expressions(expr, name="e")
    fn = tmp_path / "e.nc"
    backend.to_netcdf(fn)
    e = read_netcdf(fn).expressions["e"]
    assert isinstance(e, LinearExpression)
    assert e.is_sparse == (backend.sparse and not two_d)
    assert ("two" in e.coords) == two_d
    assert e.attrs["name"] == "e"
    assert isinstance(want, LinearExpression)
    assert_equivalent(e, want)
