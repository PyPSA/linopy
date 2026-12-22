#!/usr/bin/env python3
"""
Created on Wed Mar 17 17:06:36 2021.

@author: fabian
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import xarray as xr
from xarray.core.types import JoinOptions
from xarray.testing import assert_equal

from linopy import (
    ABSENT,
    LinearExpression,
    Model,
    QuadraticExpression,
    Variable,
    merge,
)
from linopy.constants import FACTOR_DIM, HELPER_DIMS, TERM_DIM, PerformanceWarning
from linopy.csr import CSRStore
from linopy.expressions import ScalarLinearExpression
from linopy.testing import assert_linequal, assert_quadequal
from linopy.variables import ScalarVariable

dense = pytest.mark.parametrize("m", [False], ids=["dense"], indirect=True)


def test_empty_linexpr(m: Model) -> None:
    LinearExpression(None, m)


def test_linexpr_with_wrong_data(m: Model) -> None:
    with pytest.raises(ValueError):
        LinearExpression(xr.Dataset({"a": [1]}), m)

    coeffs = xr.DataArray([1, 2], dims=["a"])
    vars = xr.DataArray([1, 2], dims=["a"])
    data = xr.Dataset({"coeffs": coeffs, "vars": vars})
    with pytest.raises(ValueError):
        LinearExpression(data, m)

    # with model as None
    coeffs = xr.DataArray(np.array([1, 2]), dims=[TERM_DIM])
    vars = xr.DataArray(np.array([1, 2]), dims=[TERM_DIM])
    data = xr.Dataset({"coeffs": coeffs, "vars": vars})
    with pytest.raises(ValueError):
        LinearExpression(data, None)  # type: ignore


def test_linexpr_with_helper_dims_as_coords(m: Model) -> None:
    coords = [pd.Index([0], name="a"), pd.Index([1, 2], name=TERM_DIM)]
    coeffs = xr.DataArray(np.array([[1, 2]]), coords=coords)
    vars = xr.DataArray(np.array([[1, 2]]), coords=coords)

    data = xr.Dataset({"coeffs": coeffs, "vars": vars})
    assert set(HELPER_DIMS).intersection(set(data.coords))

    expr = LinearExpression(data, m)
    assert not set(HELPER_DIMS).intersection(set(expr.coords))


def test_linexpr_with_data_without_coords(m: Model) -> None:
    lhs = 1 * m["x"]
    vars = xr.DataArray(lhs.vars.values, dims=["dim_0", TERM_DIM])
    coeffs = xr.DataArray(lhs.coeffs.values, dims=["dim_0", TERM_DIM])
    data = xr.Dataset({"vars": vars, "coeffs": coeffs})
    expr = LinearExpression(data, m)
    assert_linequal(expr, lhs)


def test_linexpr_from_constant_dataarray(m: Model) -> None:
    const = xr.DataArray([1, 2], dims=["dim_0"])
    expr = LinearExpression(const, m)
    assert (expr.const == const).all()
    assert expr.nterm == 0


def test_linexpr_from_constant_pl_series(m: Model) -> None:
    const = pl.Series([1, 2])
    expr = LinearExpression(const, m)
    assert (expr.const == const.to_numpy()).all()
    assert expr.nterm == 0


def test_linexpr_from_constant_pandas_series(m: Model) -> None:
    const = pd.Series([1, 2], index=pd.RangeIndex(2, name="dim_0"))
    expr = LinearExpression(const, m)
    assert (expr.const == const).all()
    assert expr.nterm == 0


def test_linexpr_from_constant_pandas_dataframe(m: Model) -> None:
    const = pd.DataFrame([[1, 2], [3, 4]], columns=["a", "b"])
    expr = LinearExpression(const, m)
    assert (expr.const == const).all()
    assert expr.nterm == 0


def test_linexpr_from_constant_numpy_array(m: Model) -> None:
    const = np.array([1, 2])
    expr = LinearExpression(const, m)
    assert (expr.const == const).all()
    assert expr.nterm == 0


def test_linexpr_from_constant_scalar(m: Model) -> None:
    const = 1
    expr = LinearExpression(const, m)
    assert (expr.const == const).all()
    assert expr.nterm == 0


def test_repr(m: Model) -> None:
    expr = m.linexpr((10, "x"), (1, "y"))
    expr.__repr__()


def test_fill_value() -> None:
    isinstance(LinearExpression._fill_value, dict)


def test_linexpr_with_scalars(m: Model) -> None:
    expr = m.linexpr((10, "x"), (1, "y"))
    target = xr.DataArray(
        [[10, 1], [10, 1]], coords={"dim_0": [0, 1]}, dims=["dim_0", TERM_DIM]
    )
    assert_equal(expr.coeffs, target)


def test_linexpr_with_variables_and_constants(
    m: Model, x: Variable, y: Variable
) -> None:
    expr = m.linexpr((10, x), (1, y), 2)
    assert (expr.const == 2).all()


def test_linexpr_with_series(m: Model, v: Variable) -> None:
    lhs = pd.Series(np.arange(20)), v
    expr = m.linexpr(lhs)
    isinstance(expr, LinearExpression)


def test_linexpr_with_dataframe(m: Model, z: Variable) -> None:
    lhs = pd.DataFrame(z.labels), z
    expr = m.linexpr(lhs)
    isinstance(expr, LinearExpression)


def test_linexpr_duplicated_index(m: Model) -> None:
    expr = m.linexpr((10, "x"), (-1, "x"))
    assert (expr.data._term == [0, 1]).all()


def test_linear_expression_with_multiplication(x: Variable) -> None:
    expr = 1 * x
    assert isinstance(expr, LinearExpression)
    assert expr.nterm == 1
    assert len(expr.vars.dim_0) == x.shape[0]

    expr = x * 1
    assert isinstance(expr, LinearExpression)

    expr2 = x.mul(1)
    assert_linequal(expr, expr2)

    expr3 = expr.mul(1)
    assert_linequal(expr, expr3)

    expr = x / 1
    assert isinstance(expr, LinearExpression)

    expr = x / 1.0
    assert isinstance(expr, LinearExpression)

    expr2 = x.div(1)
    assert_linequal(expr, expr2)

    expr3 = expr.div(1)
    assert_linequal(expr, expr3)

    expr = np.array([1, 2]) * x
    assert isinstance(expr, LinearExpression)

    expr = np.array(1) * x
    assert isinstance(expr, LinearExpression)

    expr = xr.DataArray(np.array([[1, 2], [2, 3]])) * x
    assert isinstance(expr, LinearExpression)

    expr = pd.Series([1, 2], index=pd.RangeIndex(2, name="dim_0")) * x
    assert isinstance(expr, LinearExpression)

    quad = x * x
    assert isinstance(quad, QuadraticExpression)

    with pytest.raises(TypeError):
        quad * quad

    expr = x * 1
    assert isinstance(expr, LinearExpression)
    assert expr.__mul__(object()) is NotImplemented
    assert expr.__rmul__(object()) is NotImplemented


def test_linear_expression_with_addition(m: Model, x: Variable, y: Variable) -> None:
    expr = 10 * x + y
    assert isinstance(expr, LinearExpression)
    assert_linequal(expr, m.linexpr((10, "x"), (1, "y")))

    expr = x + 8 * y
    assert isinstance(expr, LinearExpression)
    assert_linequal(expr, m.linexpr((1, "x"), (8, "y")))

    expr = x + y
    assert isinstance(expr, LinearExpression)
    assert_linequal(expr, m.linexpr((1, "x"), (1, "y")))

    expr2 = x.add(y)
    assert_linequal(expr, expr2)

    expr3 = (x * 1).add(y)
    assert_linequal(expr, expr3)

    expr3 = x + (x * x)
    assert isinstance(expr3, QuadraticExpression)


def test_linear_expression_with_raddition(m: Model, x: Variable) -> None:
    expr = x * 1.0
    expr_2: LinearExpression = 10.0 + expr
    assert isinstance(expr, LinearExpression)
    expr_3: LinearExpression = expr + 10.0
    assert_linequal(expr_2, expr_3)


def test_linear_expression_with_subtraction(m: Model, x: Variable, y: Variable) -> None:
    expr = x - y
    assert isinstance(expr, LinearExpression)
    assert_linequal(expr, m.linexpr((1, "x"), (-1, "y")))

    expr2 = x.sub(y)
    assert_linequal(expr, expr2)

    expr3: LinearExpression = x * 1
    expr4 = expr3.sub(y)
    assert_linequal(expr, expr4)

    expr = -x - 8 * y
    assert isinstance(expr, LinearExpression)
    assert_linequal(expr, m.linexpr((-1, "x"), (-8, "y")))


def test_linear_expression_rsubtraction(x: Variable, y: Variable) -> None:
    expr = x * 1.0
    expr_2: LinearExpression = 10.0 - expr
    assert isinstance(expr_2, LinearExpression)
    expr_3: LinearExpression = (expr - 10.0) * -1
    assert_linequal(expr_2, expr_3)
    assert expr.__rsub__(object()) is NotImplemented


def test_linear_expression_with_constant(m: Model, x: Variable, y: Variable) -> None:
    expr = x + 1
    assert isinstance(expr, LinearExpression)
    assert (expr.const == 1).all()

    expr = -x - 8 * y - 10
    assert isinstance(expr, LinearExpression)
    assert (expr.const == -10).all()
    assert expr.nterm == 2


def test_linear_expression_with_constant_multiplication(
    m: Model, x: Variable, y: Variable
) -> None:
    expr = x + 1

    obs = expr * 10
    assert isinstance(obs, LinearExpression)
    assert (obs.const == 10).all()

    obs = expr * pd.Series([1, 2, 3], index=pd.RangeIndex(3, name="new_dim"))
    assert isinstance(obs, LinearExpression)
    assert obs.shape == (2, 3, 1)


def test_linear_expression_multi_indexed(u: Variable) -> None:
    expr = 3 * u + 1 * u
    assert isinstance(expr, LinearExpression)


def test_multiply_expression_by_level_aux_coord(u: Variable) -> None:
    """v1: weight each entry by its `level1` explicitly via the aux coord."""
    by_level1 = xr.DataArray([10.0, 20.0], coords={"level1": [1, 2]}, dims=["level1"])
    weights = by_level1.sel(level1=u.coords["level1"])
    coeffs = ((1 * u) * weights).coeffs.squeeze("_term")
    assert coeffs.values.tolist() == [10.0, 10.0, 20.0, 20.0]


@pytest.mark.parametrize(
    ("dim", "levels"), [("s", ["dim_0", "b"]), ("s", ["p", "q"]), ("dim_0", ["p", "q"])]
)
@pytest.mark.parametrize("as_expr", [False, True])
@pytest.mark.parametrize(
    "op",
    [
        lambda o, c: o + c,
        lambda o, c: c - o,
        lambda o, c: o * c,
        lambda o, c: o / c,
        lambda o, c: o <= c,
        lambda o, c: o >= c,
        lambda o, c: o == c,
        lambda o, c: c * o,
        lambda o, c: c <= o,
        lambda o, c: o.model.add_constraints(o, "<=", c),
        lambda o, c: o.where(c > 1),
        lambda o, c: (1 * o).fillna(c),
        lambda o, c: merge([1 * o, (1 * o).assign_coords(c.coords)]),
    ],
    ids=[
        "add",
        "sub",
        "mul",
        "div",
        "le",
        "ge",
        "eq",
        "rmul",
        "rle",
        "add_cons",
        "where",
        "fillna",
        "merge",
    ],
)
def test_multiindex_constant_operand_rejected(
    x: Variable,
    op: Callable[[Any, Any], Any],
    as_expr: bool,
    dim: str,
    levels: list[str],
) -> None:
    mi = pd.MultiIndex.from_product([[0, 1], ["u"]], names=levels)
    const = xr.DataArray(np.arange(1, 3), coords={dim: mi}, dims=dim)
    operand = 1 * x if as_expr else x
    with pytest.raises(
        ValueError, match=rf"dimension '{dim}', a `pd.MultiIndex`.*reset_index"
    ):
        op(operand, const)


def test_linear_expression_with_errors(m: Model, x: Variable) -> None:
    with pytest.raises(TypeError):
        x / x

    with pytest.raises(TypeError):
        x / (1 * x)

    with pytest.raises(TypeError):
        m.linexpr((10, x.labels), (1, "y"))

    with pytest.raises(TypeError):
        m.linexpr(a=2)  # type: ignore


def test_linear_expression_from_rule(m: Model, x: Variable, y: Variable) -> None:
    def bound(m: Model, i: int) -> ScalarLinearExpression:
        return (
            (i - 1) * x.at[i - 1] + y.at[i] + 1 * x.at[i]
            if i == 1
            else i * x.at[i] - y.at[i]
        )

    expr = LinearExpression.from_rule(m, bound, x.coords)
    assert isinstance(expr, LinearExpression)
    assert expr.is_sparse == m.sparse
    assert expr.nterm == 3
    repr(expr)  # test repr


def test_linear_expression_from_rule_with_return_none(
    m: Model, x: Variable, y: Variable
) -> None:
    # with return type None
    def bound(m: Model, i: int) -> ScalarLinearExpression | None:
        if i == 1:
            return (i - 1) * x.at[i - 1] + y.at[i]
        return None

    expr = LinearExpression.from_rule(m, bound, x.coords)
    assert isinstance(expr, LinearExpression)
    assert expr.is_sparse == m.sparse
    assert (expr.vars[0] == -1).all()
    assert (expr.vars[1] != -1).all()
    assert expr.coeffs[0].isnull().all()
    assert expr.coeffs[1].notnull().all()
    repr(expr)  # test repr


def test_linear_expression_addition(x: Variable, y: Variable, z: Variable) -> None:
    expr = 10 * x + y
    other = 2 * y + z
    res = expr + other

    assert res.nterm == expr.nterm + other.nterm
    assert (res.coords["dim_0"] == expr.coords["dim_0"]).all()
    assert (res.coords["dim_1"] == other.coords["dim_1"]).all()
    assert res.data.notnull().all().to_array().all()

    res2 = expr.add(other)
    assert_linequal(res, res2)

    assert isinstance(x - expr, LinearExpression)
    assert isinstance(x + expr, LinearExpression)


def test_linear_expression_addition_with_constant(
    x: Variable, y: Variable, z: Variable
) -> None:
    expr = 10 * x + y + 10
    assert (expr.const == 10).all()

    expr = 10 * x + y + np.array([2, 3])
    assert list(expr.const) == [2, 3]

    expr = 10 * x + y + pd.Series([2, 3])
    assert list(expr.const) == [2, 3]


def test_linear_expression_subtraction(x: Variable, y: Variable, z: Variable) -> None:
    expr = 10 * x + y - 10
    assert (expr.const == -10).all()

    expr = 10 * x + y - np.array([2, 3])
    assert list(expr.const) == [-2, -3]

    expr = 10 * x + y - pd.Series([2, 3])
    assert list(expr.const) == [-2, -3]


def test_linear_expression_substraction(
    x: Variable, y: Variable, z: Variable, v: Variable
) -> None:
    expr = 10 * x + y
    other = 2 * y - z
    res = expr - other

    assert res.nterm == expr.nterm + other.nterm
    assert (res.coords["dim_0"] == expr.coords["dim_0"]).all()
    assert (res.coords["dim_1"] == other.coords["dim_1"]).all()
    assert res.data.notnull().all().to_array().all()


@pytest.mark.parametrize("dim", ["line", ["line", "cycle"], None])
@dense
def test_linear_expression_sum_with_empty_sibling_dim(
    m: Model, dim: str | list[str] | None
) -> None:
    coords = [
        pd.RangeIndex(4, name="t"),
        pd.Index([], name="cycle"),
        pd.Index(["a", "b"], name="line"),
    ]
    x = m.add_variables(coords=coords, name="xe")
    expr = 2 * x

    summed = expr.sum(dim)
    reduced = expr.const.sum(dim)
    assert summed.sizes == {**reduced.sizes, TERM_DIM: summed.nterm}
    assert_linequal(summed, LinearExpression.from_constant(m, reduced))
    quad = (x * x).sum(dim)
    assert quad.sizes == {**reduced.sizes, FACTOR_DIM: 2, TERM_DIM: quad.nterm}
    assert quad.nterm == summed.nterm


@dense
def test_linear_expression_sum_drop_zeros(z: Variable) -> None:
    coeff = xr.zeros_like(z.labels)
    coeff[1, 0] = 3
    coeff[0, 2] = 5
    expr = coeff * z

    res = expr.sum("dim_0", drop_zeros=True)
    assert res.nterm == 1

    res = expr.sum("dim_1", drop_zeros=True)
    assert res.nterm == 1

    coeff[1, 2] = 4
    expr.data["coeffs"] = coeff
    res = expr.sum()

    res = expr.sum("dim_0", drop_zeros=True)
    assert res.nterm == 2

    res = expr.sum("dim_1", drop_zeros=True)
    assert res.nterm == 2


@dense
def test_densify_terms_compacts_rows_in_order(
    x: Variable, y: Variable, z: Variable
) -> None:
    mask = xr.DataArray([[1.0, 0, 1], [0, 1, 0]], dims=["dim_0", "dim_1"])
    expr = x + y * mask + z
    res = expr.densify_terms()

    assert res.nterm == 3
    assert res.vars.dtype == x.labels.dtype
    assert (res.vars.isel(_term=0) == x.labels).all()
    assert (res.vars.isel(_term=1) == z.labels.where(mask == 0, y.labels)).all()
    assert (res.vars.isel(_term=2) == z.labels.where(mask == 1, -1)).all()
    assert (res.coeffs.isel(_term=[0, 1]) == 1).all()
    assert (res.coeffs.isel(_term=2) == mask).all()
    pd.testing.assert_frame_equal(res.flat, expr.flat)


def test_densify_terms_no_zeros_is_noop(x: Variable, y: Variable) -> None:
    expr = x + y
    assert expr.densify_terms() is expr


@dense
def test_densify_terms_scalar_and_all_zero(x: Variable) -> None:
    res = (0 * x + x).sum(drop_zeros=True)
    assert res.nterm == 2
    assert_linequal(res, x.sum())

    res = (0 * x).sum(drop_zeros=True)
    assert res.nterm == 0
    assert res.const.item() == 0


def test_densify_terms_quadratic(x: Variable, y: Variable) -> None:
    mask = xr.DataArray([1.0, 0], dims=["dim_0"])
    expr = x * y + x * x * mask + y * y

    res = expr.densify_terms()
    assert res.nterm == 3
    assert res.vars.dims == expr.vars.dims
    assert res.sel(dim_0=1).nterm == 3
    assert (res.sel(dim_0=1).coeffs.isel(_term=2) == 0).all()
    assert (res.sel(dim_0=1).vars.isel(_term=2) == -1).all()
    pd.testing.assert_frame_equal(res.flat, expr.flat)

    res = expr.sum(drop_zeros=True)
    assert res.nterm == 5
    pd.testing.assert_frame_equal(res.flat, expr.sum().flat)


class TestCollapseAuxCoords:
    # collapsing a dimension carrying an auxiliary coordinate must drop it, not
    # leak it onto the term dimension where it breaks later arithmetic with a
    # CoordinateValidationError, see https://github.com/PyPSA/linopy/issues/295

    @pytest.fixture
    def expr(self) -> LinearExpression:
        m = Model()
        v = m.add_variables(coords=[[1, 2, 3], [1, 2]], dims=["A", "k"], name="v")
        v = v.assign_coords({"B": ("A", [311, 311, 322]), "C": ("k", ["p", "q"])})
        return 1 * v

    @pytest.mark.parametrize(
        "collapse",
        [
            pytest.param(lambda e: e.sum("A"), id="sum"),
            pytest.param(
                lambda e: (
                    e
                    @ xr.DataArray([1.0, 1.0, 1.0], dims=["A"], coords={"A": [1, 2, 3]})
                ),
                id="matmul",
            ),
        ],
    )
    def test_contracting_a_dim_drops_its_aux_coord(
        self, expr: LinearExpression, collapse: Any
    ) -> None:
        res = collapse(expr)
        assert "B" not in res.coords
        assert res.coords["C"].dims == ("k",)
        con = res >= xr.DataArray(10)
        assert "B" not in con.coords

    @pytest.mark.parametrize("use_fallback", [False, True])
    def test_groupby_sum_keeps_aux_coord_on_kept_dim(
        self, expr: LinearExpression, use_fallback: bool
    ) -> None:
        grouped = expr.groupby("B").sum(use_fallback=use_fallback)
        assert "A" not in grouped.coords
        assert grouped.coords["C"].dims == ("k",)
        con = grouped >= xr.DataArray(10)
        assert set(con.coords) == {"B", "k", "C"}

    def test_summing_all_dims_drops_all_aux_coords(
        self, expr: LinearExpression
    ) -> None:
        summed = expr.sum()
        assert "B" not in summed.coords
        assert "C" not in summed.coords


def test_linear_expression_sum_rejects_dims_kwarg(z: Variable) -> None:
    with pytest.raises(TypeError):
        (1 * z).sum(dims="dim_0")  # type: ignore[call-arg]


def test_linear_expression_power(x: Variable) -> None:
    expr: LinearExpression = x * 1.0
    qd_expr = expr**2
    assert isinstance(qd_expr, QuadraticExpression)

    qd_expr2 = expr.pow(2)
    assert_quadequal(qd_expr, qd_expr2)

    with pytest.raises(ValueError):
        expr**3


def test_linear_expression_multiplication(
    x: Variable, y: Variable, z: Variable
) -> None:
    expr = 10 * x + y + z
    mexpr = expr * 10
    assert (mexpr.coeffs.sel(dim_1=0, dim_0=0, _term=0) == 100).item()

    mexpr = 10 * expr
    assert (mexpr.coeffs.sel(dim_1=0, dim_0=0, _term=0) == 100).item()

    mexpr = expr / 100
    assert (mexpr.coeffs.sel(dim_1=0, dim_0=0, _term=0) == 1 / 10).item()

    mexpr = expr / 100.0
    assert (mexpr.coeffs.sel(dim_1=0, dim_0=0, _term=0) == 1 / 10).item()


@pytest.mark.filterwarnings(
    "ignore:Sparse \\(CSR\\) backing densified:linopy.PerformanceWarning"
)
def test_constant_expression_times_multi_term_expression(backend: Model) -> None:
    # A constant LinearExpression acts like a scalar factor on either side (#1055).
    x = backend.add_variables(name="x")
    y = backend.add_variables(name="y")
    c = LinearExpression(3, backend)
    expr = 2 * x + 3 * y

    left = c * expr
    assert isinstance(left, LinearExpression)
    assert_linequal(left, expr * c)
    assert_linequal(left, 3 * expr)


@pytest.mark.filterwarnings(
    "ignore:Sparse \\(CSR\\) backing densified:linopy.PerformanceWarning"
)
def test_one_term_expression_times_multi_term_expression(backend: Model) -> None:
    # A one-term factor gives the same quadratic expression on either side (#1055).
    x = backend.add_variables(name="x")
    y = backend.add_variables(name="y")
    one_term = 4 * x + 3
    expr = 2 * x + 3 * y

    left = one_term * expr
    assert isinstance(left, QuadraticExpression)
    assert_quadequal(left, expr * one_term)


@pytest.mark.filterwarnings(
    "ignore:Sparse \\(CSR\\) backing densified:linopy.PerformanceWarning"
)
def test_multi_term_times_multi_term_expression_raises(backend: Model) -> None:
    x = backend.add_variables(name="x")
    y = backend.add_variables(name="y")
    with pytest.raises(TypeError):
        (x + y) * (x + y)


def test_matmul_variable_and_const(x: Variable, y: Variable) -> None:
    const = np.array([1, 2])
    expr = x @ const
    assert expr.nterm == 2
    assert_linequal(expr, (x * const).sum())

    assert_linequal(x @ const, (x * const).sum())

    assert_linequal(x.dot(const), x @ const)


def test_matmul_expr_and_const(x: Variable, y: Variable) -> None:
    expr = 10 * x + y
    const = np.array([1, 2])
    res = expr @ const
    target = (10 * x) @ const + y @ const
    assert res.nterm == 4
    assert_linequal(res, target)

    assert_linequal(expr.dot(const), target)


def backed(expr: LinearExpression, backing: str) -> LinearExpression:
    """The same expression, dense or CSR-backed."""
    if backing == "dense":
        return expr
    csr = CSRStore.from_dense(expr.data, expr.model)
    return LinearExpression._from_store(csr, expr.model)


def assert_matmul_equal(res: LinearExpression, reference: LinearExpression) -> None:
    """``assert_linequal`` up to the term layout, which ``@`` does not promise."""
    width = max(res.nterm, reference.nterm)
    normed = []
    for expr in (res, reference):
        pad = {TERM_DIM: (0, width - expr.nterm)}
        ds = expr.data.pad(pad, constant_values={"vars": -1, "coeffs": np.nan})
        ds = ds.assign(coeffs=ds.coeffs.where(ds.vars != -1))
        normed.append(LinearExpression(ds, expr.model))
    assert_linequal(*normed)


def matmul_backed(expr: LinearExpression, backing: str, other: Any) -> LinearExpression:
    """``@`` on the given backing, asserting the backing survives the product."""
    res = backed(expr, backing) @ other
    assert res.is_sparse == (backing == "csr")
    return res


backings = pytest.mark.parametrize("backing", ["dense", "csr"])


@dense
@backings
def test_matmul_contracts_only_shared_dims(z: Variable, backing: str) -> None:
    """
    A @ b contracts the genuinely shared dims and keeps the rest.

    ``z`` has dims (dim_0, dim_1); ``b`` has (dim_1, location). Only dim_1
    is shared, so the result must keep dim_0 and location. A conversion that
    broadcast ``b`` to ``z``'s coords would expand dim_0 into ``b`` and
    contract it away too — collapsing the result to (location,) only.
    """
    expr = 1 * z
    b = xr.DataArray(
        np.ones((3, 2)),
        coords={"dim_1": expr.indexes["dim_1"], "location": ["L1", "L2"]},
        dims=["dim_1", "location"],
    )

    res = matmul_backed(expr, backing, b)

    assert set(res.coord_dims) == {"dim_0", "location"}
    assert_matmul_equal(res, (expr * b).sum("dim_1"))


@dense
@backings
def test_matmul_contracts_all_dims_when_const_covers_them(
    z: Variable, backing: str
) -> None:
    """B covering all of a's dims (and more) contracts a's dims, keeping b's extras."""
    expr = 1 * z  # dims (dim_0, dim_1)
    b = xr.DataArray(
        np.ones((2, 3, 2)),
        coords={
            "dim_0": expr.indexes["dim_0"],
            "dim_1": expr.indexes["dim_1"],
            "location": ["L1", "L2"],
        },
        dims=["dim_0", "dim_1", "location"],
    )

    res = matmul_backed(expr, backing, b)

    assert set(res.coord_dims) == {"location"}
    assert_matmul_equal(res, (expr * b).sum(["dim_0", "dim_1"]))


@dense
@backings
def test_matmul_sparse_operand_drops_zero_terms(z: Variable, backing: str) -> None:
    """
    ``@`` against a zero-containing constant compacts the term dimension to
    the widest non-zero cell instead of one term per contracted member (#748).
    """
    expr = 1 * z  # dims (dim_0, dim_1); contracting dim_1 (size 3)
    b = xr.DataArray(
        [[1.0, 0.0], [2.0, 3.0], [0.0, 0.0]],
        coords={"dim_1": expr.indexes["dim_1"], "location": ["L1", "L2"]},
        dims=["dim_1", "location"],
    )

    res = matmul_backed(expr, backing, b)

    assert res.nterm == 2 < b.sizes["dim_1"]
    assert_matmul_equal(res, (expr * b).sum("dim_1").densify_terms())


@dense
@backings
def test_matmul_dense_operand_keeps_all_terms(z: Variable, backing: str) -> None:
    """A constant without zeros contracts to the full term dimension, untouched."""
    expr = 1 * z
    b = xr.DataArray(
        np.arange(1, 7).reshape(3, 2),
        coords={"dim_1": expr.indexes["dim_1"], "location": ["L1", "L2"]},
        dims=["dim_1", "location"],
    )

    res = matmul_backed(expr, backing, b)

    assert res.nterm == b.sizes["dim_1"]
    assert_matmul_equal(res, (expr * b).sum("dim_1"))


@dense
@backings
def test_matmul_all_zero_operand_yields_no_terms(z: Variable, backing: str) -> None:
    """An all-zero constant contracts to the zero expression, not a crash (#748)."""
    expr = 1 * z
    b = xr.DataArray(
        np.zeros((3, 2)),
        coords={"dim_1": expr.indexes["dim_1"], "location": ["L1", "L2"]},
        dims=["dim_1", "location"],
    )

    res = matmul_backed(expr, backing, b)

    assert (res.data.vars == -1).all()
    assert (res.const == 0).all()


@dense
@backings
def test_matmul_full_contraction_with_zero_operand(x: Variable, backing: str) -> None:
    """
    ``variable @ vector`` contracting away every coord dim compacts a
    zero-containing operand without crashing on the term-only shape (#748).
    """
    b = xr.DataArray([2.0, 0.0], coords={"dim_0": x.indexes["dim_0"]})

    res = matmul_backed(1 * x, backing, b)

    assert res.nterm == 1
    assert_matmul_equal(res, (x * b).sum("dim_0").densify_terms())


@dense
@backings
def test_matmul_sums_duplicate_variables(x: Variable, backing: str) -> None:
    """A variable repeated across contracted cells collapses to one summed term."""
    s = x.model.add_variables(name="dup_scalar")
    expr = 1.0 * x + 2.0 * s
    b = xr.DataArray(
        [[1.0, 2.0], [1.0, 3.0]],
        coords={"dim_0": expr.indexes["dim_0"], "loc": ["L1", "L2"]},
    )

    res = matmul_backed(expr, backing, b)

    assert res.nterm == len(expr.indexes["dim_0"]) + 1
    assert (res.data.vars.values == [*x.labels.values, s.labels.item()]).all()
    assert np.allclose(res.data.coeffs.values, [[1.0, 1.0, 4.0], [2.0, 3.0, 10.0]])
    assert (res.const == 0).all()


def test_matmul_wrong_input(x: Variable, y: Variable, z: Variable) -> None:
    expr = 10 * x + y + z
    with pytest.raises(TypeError):
        expr @ expr


def test_linear_expression_multiplication_invalid(
    x: Variable, y: Variable, z: Variable
) -> None:
    expr = 10 * x + y + z

    with pytest.raises(TypeError):
        expr = 10 * x + y + z
        expr * expr

    with pytest.raises(TypeError):
        expr = 10 * x + y + z
        expr / x


def test_expression_inherited_properties(x: Variable, y: Variable) -> None:
    expr = 10 * x + y
    assert isinstance(expr.attrs, dict)
    assert isinstance(expr.coords, xr.Coordinates)
    assert isinstance(expr.indexes, xr.core.indexes.Indexes)
    assert isinstance(expr.sizes, xr.core.utils.Frozen)


def test_linear_expression_getitem_single(x: Variable, y: Variable) -> None:
    expr = 10 * x + y + 3
    sel = expr[0]
    assert isinstance(sel, LinearExpression)
    assert sel.nterm == 2
    # one expression with two terms (constant is not counted)
    assert sel.size == 2


def test_linear_expression_getitem_slice(x: Variable, y: Variable) -> None:
    expr = 10 * x + y + 3
    sel = expr[:1]

    assert isinstance(sel, LinearExpression)
    assert sel.nterm == 2
    # one expression with two terms (constant is not counted)
    assert sel.size == 2


def test_linear_expression_getitem_list(x: Variable, y: Variable, z: Variable) -> None:
    expr = 10 * x + z + 10
    sel = expr[:, [0, 2]]
    assert isinstance(sel, LinearExpression)
    assert sel.nterm == 2
    # four expressions with two terms (constant is not counted)
    assert sel.size == 8


def test_linear_expression_loc(x: Variable, y: Variable) -> None:
    expr = x + y
    assert expr.loc[0].size < expr.loc[:5].size


def test_linear_expression_empty(v: Variable) -> None:
    expr = 7 * v
    assert not expr.empty
    assert expr.loc[[]].empty is True


def test_linear_expression_isnull(v: Variable) -> None:
    expr = np.arange(20) * v
    filter = (expr.coeffs >= 10).any(TERM_DIM)
    expr = expr.where(filter)
    assert expr.isnull().sum() == 10


class TestHasTerms:
    """has_terms: true at slots with at least one live term, regardless of the constant."""

    def test_basic_and_masking(self, v: Variable) -> None:
        expr = np.arange(20) * v
        assert expr.has_terms.all()

        filter = (expr.coeffs >= 10).any(TERM_DIM)
        masked = expr.where(filter)
        assert_equal(masked.has_terms, filter.rename("has_terms"))

    def test_ignores_const(self, v: Variable) -> None:
        # has_terms differs from isnull() at slots whose constant was revived by
        # fillna: no longer null, but still without terms
        expr = np.arange(20) * v
        filter = (expr.coeffs >= 10).any(TERM_DIM)
        masked = expr.where(filter)
        assert_equal(masked.isnull(), ~masked.has_terms)

        filled = masked.fillna(0)
        assert not filled.isnull().any()
        assert_equal(filled.has_terms, filter.rename("has_terms"))

    @pytest.mark.parametrize("build", ["linear", "quadratic"])
    @pytest.mark.parametrize("revive", ["construct", "vars-setter"])
    def test_absent_cell_drops_terms(
        self, x: Variable, build: str, revive: str
    ) -> None:
        keep = xr.DataArray([True, False], coords=[x.indexes["dim_0"]])
        expr = 2 * x if build == "linear" else x * x
        if revive == "construct":
            data = expr.data.assign(const=expr.const.where(keep))
            res = type(expr)(data, expr.model)
        else:
            res = expr.where(keep)
            res.vars = expr.vars
        assert res.has_terms.values.tolist() == [True, False]
        assert (res.vars.sel(dim_0=1) == -1).all()

    def test_merge_reindex(self, x: Variable, y: Variable) -> None:
        # the nodal-balance pattern: outer merge, then reindex to a superset of
        # coordinates; slots beyond the original coordinates carry no terms
        lhs = merge([1 * x, 1 * y], join="outer").reindex(
            dim_0=pd.RangeIndex(4, name="dim_0")
        )
        assert lhs.has_terms.values.tolist() == [True, True, False, False]

    def test_constant_only(self, m: Model) -> None:
        expr = LinearExpression(xr.DataArray([1, 2], dims=["dim_0"]), m)
        assert expr.nterm == 0
        assert not expr.has_terms.any()

    def test_quadratic(self, v: Variable) -> None:
        # linear terms inside a quadratic expression carry one factor == -1;
        # they must still count as live terms
        quad = v * v + 2 * v
        assert quad.has_terms.all()
        assert TERM_DIM not in quad.has_terms.dims

        filter = xr.DataArray(
            np.arange(20) >= 10, dims="dim_2", coords={"dim_2": range(20)}
        )
        masked = quad.where(filter)
        assert_equal(masked.has_terms, filter.rename("has_terms"))


def test_linear_expression_flat(v: Variable) -> None:
    coeff = np.arange(1, 21)  # use non-zero coefficients
    expr = coeff * v
    df = expr.flat
    assert isinstance(df, pd.DataFrame)
    assert (df.coeffs == coeff).all()


def test_iterate_slices(x: Variable, y: Variable) -> None:
    expr = x + 10 * y
    for s in expr.iterate_slices(slice_size=2):
        assert isinstance(s, LinearExpression)
        assert s.nterm == expr.nterm
        assert s.coord_dims == expr.coord_dims


def test_linear_expression_to_polars(v: Variable) -> None:
    coeff = np.arange(1, 21)  # use non-zero coefficients
    expr = coeff * v
    df = expr.to_polars()
    assert isinstance(df, pl.DataFrame)
    assert (df["coeffs"].to_numpy() == coeff).all()


def test_linear_expression_where(v: Variable) -> None:
    expr = np.arange(20) * v
    filter = (expr.coeffs >= 10).any(TERM_DIM)
    expr = expr.where(filter)
    assert isinstance(expr, LinearExpression)
    assert expr.nterm == 1

    expr = np.arange(20) * v
    expr = expr.where(filter, drop=True).sum()
    assert isinstance(expr, LinearExpression)
    assert expr.nterm == 10


def test_linear_expression_where_with_const(v: Variable) -> None:
    expr = np.arange(20) * v + 10
    filter = (expr.coeffs >= 10).any(TERM_DIM)
    expr = expr.where(filter)
    assert isinstance(expr, LinearExpression)
    assert expr.nterm == 1
    assert expr.const[:10].isnull().all()
    assert (expr.const[10:] == 10).all()

    expr = np.arange(20) * v + 10
    expr = expr.where(filter, drop=True).sum()
    assert isinstance(expr, LinearExpression)
    assert expr.nterm == 10
    assert expr.const == 100


def test_linear_expression_where_scalar_fill_value(v: Variable) -> None:
    expr = np.arange(20) * v + 10
    filter = (expr.coeffs >= 10).any(TERM_DIM)
    expr = expr.where(filter, 200)
    assert isinstance(expr, LinearExpression)
    assert expr.nterm == 1
    assert (expr.const[:10] == 200).all()
    assert (expr.const[10:] == 10).all()


def test_linear_expression_where_array_fill_value(v: Variable) -> None:
    expr = np.arange(20) * v + 10
    filter = (expr.coeffs >= 10).any(TERM_DIM)
    other = expr.coeffs
    expr = expr.where(filter, other)
    assert isinstance(expr, LinearExpression)
    assert expr.nterm == 1
    assert (expr.const[:10] == other[:10]).all()
    assert (expr.const[10:] == 10).all()


def test_linear_expression_where_expr_fill_value(v: Variable) -> None:
    expr = np.arange(20) * v + 10
    expr2 = np.arange(20) * v + 5
    filter = (expr.coeffs >= 10).any(TERM_DIM)
    res = expr.where(filter, expr2)
    assert isinstance(res, LinearExpression)
    assert res.nterm == 1
    assert (res.const[:10] == expr2.const[:10]).all()
    assert (res.const[10:] == 10).all()


def test_where_with_helper_dim_false(v: Variable) -> None:
    expr = np.arange(20) * v
    with pytest.raises(ValueError):
        filter = expr.coeffs >= 10
        expr.where(filter)


def test_linear_expression_shift(v: Variable) -> None:
    shifted = v.to_linexpr().shift(dim_2=2)
    assert shifted.nterm == 1
    assert shifted.coeffs.loc[:1].isnull().all()
    assert (shifted.vars.loc[:1] == -1).all()


def test_linear_expression_swap_dims(v: Variable) -> None:
    expr = v.to_linexpr()
    expr = expr.assign_coords({"second": ("dim_2", expr.indexes["dim_2"] + 100)})
    expr = expr.swap_dims({"dim_2": "second"})
    assert isinstance(expr, LinearExpression)
    assert expr.coord_dims == ("second",)


def test_linear_expression_fillna(v: Variable) -> None:
    expr = np.arange(20) * v + 10
    assert expr.const.sum() == 200

    filter = (expr.coeffs >= 10).any(TERM_DIM)
    filtered = expr.where(filter)
    assert isinstance(filtered, LinearExpression)
    assert filtered.const.sum() == 100

    filled = filtered.fillna(10)
    assert isinstance(filled, LinearExpression)
    assert filled.const.sum() == 200
    assert filled.coeffs.isnull().sum() == 10


def test_variable_expand_dims(v: Variable) -> None:
    result = v.to_linexpr().expand_dims("new_dim")
    assert isinstance(result, LinearExpression)
    assert result.coord_dims == ("new_dim", "dim_2")


def test_variable_stack(v: Variable) -> None:
    result = v.to_linexpr().expand_dims("new_dim").stack(new=("new_dim", "dim_2"))
    assert isinstance(result, LinearExpression)
    assert result.coord_dims == ("new",)


def test_linear_expression_unstack(v: Variable) -> None:
    result = v.to_linexpr().expand_dims("new_dim").stack(new=("new_dim", "dim_2"))
    result = result.unstack("new")
    assert isinstance(result, LinearExpression)
    assert result.coord_dims == ("new_dim", "dim_2")


def test_linear_expression_diff(v: Variable) -> None:
    diff = v.to_linexpr().diff("dim_2")
    assert diff.nterm == 2


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby(v: Variable, use_fallback: bool) -> None:
    expr = 1 * v
    dim = v.dims[0]
    groups = xr.DataArray([1] * 10 + [2] * 10, coords=v.coords, name=dim)
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert dim in grouped.dims
    assert (grouped.data[dim] == [1, 2]).all()
    assert grouped.nterm == 10


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_on_same_name_as_target_dim(
    v: Variable, use_fallback: bool
) -> None:
    expr = 1 * v
    groups = xr.DataArray([1] * 10 + [2] * 10, coords=v.coords)
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "group" in grouped.dims
    assert (grouped.data.group == [1, 2]).all()
    assert grouped.nterm == 10


class TestMultiKeyFastPath:
    """
    Group a LinearExpression by a list of coordinate names: takes the fast
    reindex path and returns one dimension per key, like the xarray fallback.
    """

    @staticmethod
    def _expr(period_vals: list, season_vals: list) -> LinearExpression:
        n = len(period_vals)
        s = pd.RangeIndex(n, name="s")
        m = Model()
        x = m.add_variables(coords=[s], name="x")
        return (1.0 * x).assign_coords(
            period=xr.DataArray(period_vals, dims="s", coords={"s": s}, name="period"),
            season=xr.DataArray(season_vals, dims="s", coords={"s": s}, name="season"),
        )

    @pytest.mark.parametrize("spelling", [list, tuple], ids=["list", "tuple"])
    def test_matches_fallback(self, spelling: type) -> None:
        # the fast path must equal the slow fallback, sparse cells included
        expr = self._expr([2020, 2020, 2030, 2030, 2030], list("wswws"))
        group = spelling(["period", "season"])

        fast = expr.groupby(group).sum()
        slow = expr.groupby(group).sum(use_fallback=True)

        assert_linequal(fast, slow)

    def test_separate_dims_not_stacked(self) -> None:
        # built via a stacked index internally, but returns one dim per key
        expr = self._expr([2020, 2020, 2030, 2030], list("wsws"))

        grouped = expr.groupby(["period", "season"]).sum()

        assert {"period", "season"} <= set(grouped.dims)
        assert "group" not in grouped.dims
        assert not isinstance(grouped.indexes.get("period"), pd.MultiIndex)

    def test_sparse_combination_filled(self) -> None:
        # (2020, "s") never occurs -> empty term in the grid
        expr = self._expr([2020, 2020, 2030, 2030], list("wwws"))

        grouped = expr.groupby(["period", "season"]).sum()

        cell = grouped.sel(period=2020, season="s")
        assert (cell.vars == -1).all()
        assert cell.coeffs.isnull().all()

    def test_dataframe_grouper_stays_compact(self) -> None:
        """v1 gives a flat `group` dim with aux coords, still observed-only."""
        expr = self._expr([2020, 2020, 2030, 2030], list("wwws"))
        df = expr.data[["period", "season"]].to_dataframe()[["period", "season"]]
        grouped = expr.groupby(df).sum()
        assert not isinstance(grouped.indexes["group"], pd.MultiIndex)
        assert {"period", "season"} <= set(grouped.coords)
        assert grouped.sizes["group"] == 3

    def test_namelist_observed_flat(self) -> None:
        expr = self._expr([2020, 2020, 2030, 2030], list("wwws"))
        grouped = expr.groupby(["period", "season"]).sum(observed=True)
        assert not isinstance(grouped.indexes["group"], pd.MultiIndex)
        assert {"period", "season"} <= set(grouped.coords)

    def test_blowup_warns_when_sparse(self) -> None:
        # 200 observed combos, 200x200 grid -> nudge toward observed=True
        expr = self._expr(list(range(200)), list(range(200)))

        with pytest.warns(UserWarning, match="dense .* grid"):
            expr.groupby(["period", "season"]).sum()

    def test_no_warning_when_dense(self) -> None:
        expr = self._expr([2020, 2020, 2030, 2030], list("wsws"))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            expr.groupby(["period", "season"]).sum()

    def test_observed_keeps_stacked(self) -> None:
        # observed=True skips the unstack: compact stacked group dim,
        # identical to the DataFrame grouper output
        expr = self._expr([2020, 2020, 2030, 2030], list("wwws"))
        df = expr.data[["period", "season"]].to_dataframe()[["period", "season"]]

        grouped = expr.groupby(["period", "season"]).sum(observed=True)

        assert_linequal(grouped, expr.groupby(df).sum())
        assert grouped.sizes["group"] == 3

    def test_observed_silences_blowup_warning(self) -> None:
        expr = self._expr(list(range(200)), list(range(200)))

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            grouped = expr.groupby(["period", "season"]).sum(observed=True)

        assert not any("dense" in str(w.message) for w in record)
        assert grouped.sizes["group"] == 200

    def test_observed_with_fallback_raises(self) -> None:
        expr = self._expr([2020, 2020], list("ws"))

        with pytest.raises(ValueError, match="observed"):
            expr.groupby(["period", "season"]).sum(use_fallback=True, observed=True)


class TestGroupbyByAttachedCoordinate:
    """
    Group by an attached non-dimension coordinate.

    Asserts grouping against hard-coded ``vars``/``coeffs`` to catch regressions.
    """

    @pytest.fixture
    def t(self) -> pd.RangeIndex:
        return pd.RangeIndex(4, name="t")

    @pytest.fixture
    def period(self, t: pd.RangeIndex) -> xr.DataArray:
        return xr.DataArray(
            [2020, 2020, 2030, 2030], dims="t", coords={"t": t}, name="period"
        )

    @pytest.fixture
    def season(self, t: pd.RangeIndex) -> xr.DataArray:
        return xr.DataArray(list("wsws"), dims="t", coords={"t": t}, name="season")

    @pytest.fixture
    def expr(
        self, t: pd.RangeIndex, period: xr.DataArray, season: xr.DataArray
    ) -> LinearExpression:
        m = Model()
        x = m.add_variables(coords=[t], name="x")
        return (2.0 * x).assign_coords(period=period, season=season)

    @pytest.mark.parametrize("use_fallback", [True, False])
    @pytest.mark.parametrize("by", ["name", "dataarray"])
    def test_single_key(
        self,
        expr: LinearExpression,
        period: xr.DataArray,
        by: str,
        use_fallback: bool,
    ) -> None:
        group = "period" if by == "name" else period

        grouped = expr.groupby(group).sum(use_fallback=use_fallback)

        assert grouped.data.period.values.tolist() == [2020, 2030]
        assert grouped.vars.transpose("period", TERM_DIM).values.tolist() == [
            [0, 1],
            [2, 3],
        ]
        assert grouped.coeffs.transpose("period", TERM_DIM).values.tolist() == [
            [2.0, 2.0],
            [2.0, 2.0],
        ]

    @pytest.mark.parametrize("spelling", [list, tuple], ids=["list", "tuple"])
    def test_multi_key(self, expr: LinearExpression, spelling: type) -> None:
        # A multi-key group always goes through the xarray fallback (a list is
        # not a fast-path type), so there is no separate use_fallback case.
        group = spelling(["period", "season"])

        grouped = expr.groupby(group).sum()

        assert dict(grouped.sizes) == {"period": 2, "season": 2, TERM_DIM: 1}
        assert grouped.data.period.values.tolist() == [2020, 2030]
        assert grouped.data.season.values.tolist() == ["s", "w"]
        assert grouped.vars.transpose("period", "season", TERM_DIM).values.tolist() == [
            [[1], [0]],
            [[3], [2]],
        ]
        assert (grouped.coeffs == 2.0).all()

    def test_extra_aux_coord_does_not_change_result(
        self, t: pd.RangeIndex, period: xr.DataArray
    ) -> None:
        # A second auxiliary coord on the grouped dimension must neither break
        # the reshape (it raised ``KeyError`` before the fix) nor change the sum.
        m = Model()
        x = m.add_variables(coords=[t], name="x")
        timestep = xr.DataArray(
            list("abab"), dims="t", coords={"t": t}, name="timestep"
        )
        expr = (2.0 * x).assign_coords(period=period, timestep=timestep)

        grouped = expr.groupby("period").sum()

        assert "timestep" not in grouped.coords
        assert grouped.vars.transpose("period", TERM_DIM).values.tolist() == [
            [0, 1],
            [2, 3],
        ]
        assert (grouped.coeffs == 2.0).all()

    @pytest.mark.parametrize("by", ["name", "dataarray"])
    def test_two_dimensional(self, by: str) -> None:
        # Grouping one dimension of a 2-D variable by an aux coord must keep the
        # other dimension intact and pair up the right variable labels.
        m = Model()
        snapshot = pd.RangeIndex(4, name="snapshot")
        gen = pd.Index(["g1", "g2"], name="gen")
        y = m.add_variables(coords=[snapshot, gen], name="y")  # labels 0..7
        period = xr.DataArray(
            [2020, 2020, 2030, 2030],
            dims="snapshot",
            coords={"snapshot": snapshot},
            name="period",
        )
        expr = (1.0 * y).assign_coords(period=period)
        group = "period" if by == "name" else period

        grouped = expr.groupby(group).sum()

        assert grouped.data.period.values.tolist() == [2020, 2030]
        assert grouped.data.gen.values.tolist() == ["g1", "g2"]
        assert grouped.vars.transpose("period", "gen", TERM_DIM).values.tolist() == [
            [[0, 2], [1, 3]],
            [[4, 6], [5, 7]],
        ]
        assert (grouped.coeffs == 1.0).all()

    @pytest.mark.parametrize("use_fallback", [True, False])
    def test_dimension_coordinate_by_name(self, use_fallback: bool) -> None:
        # A dimension coordinate may also be grouped by name; it collapses that
        # dimension and keeps the other one.
        m = Model()
        snapshot = pd.RangeIndex(4, name="snapshot")
        gen = pd.Index(["g1", "g2"], name="gen")
        y = m.add_variables(coords=[snapshot, gen], name="y")  # labels 0..7

        grouped = (1 * y).groupby("gen").sum(use_fallback=use_fallback)

        assert grouped.data.gen.values.tolist() == ["g1", "g2"]
        assert grouped.sizes["snapshot"] == 4
        assert grouped.vars.transpose("gen", "snapshot", TERM_DIM).values.tolist() == [
            [[0], [2], [4], [6]],
            [[1], [3], [5], [7]],
        ]

    @pytest.mark.parametrize("use_fallback", [True, False])
    def test_single_element_list_groups_like_scalar(
        self, expr: LinearExpression, use_fallback: bool
    ) -> None:
        # ``groupby(["period"])`` groups like the scalar key, mirroring xarray.
        grouped = expr.groupby(["period"]).sum(use_fallback=use_fallback)

        assert grouped.data.period.values.tolist() == [2020, 2030]
        assert grouped.vars.transpose("period", TERM_DIM).values.tolist() == [
            [0, 1],
            [2, 3],
        ]
        assert (grouped.coeffs == 2.0).all()

    def test_multi_key_dataarrays_unsupported(
        self, expr: LinearExpression, period: xr.DataArray, season: xr.DataArray
    ) -> None:
        # Multi-key grouping must be spelled with names; a list of DataArrays
        # is unhashable and raises in xarray itself, so linopy mirrors that.
        with pytest.raises(TypeError, match="unhashable"):
            expr.groupby([period, season]).sum()


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_ndim(z: Variable, use_fallback: bool) -> None:
    expr = 1 * z
    groups = xr.DataArray([[1, 1, 2], [1, 3, 3]], coords=z.coords)
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "group" in grouped.dims
    # there are three groups, 1, 2 and 3, the largest group has 3 elements
    assert (grouped.data.group == [1, 2, 3]).all()
    assert grouped.nterm == 3
    assert_linequal(grouped, expr.groupby(groups).sum(use_fallback=True))


def test_linear_expression_groupby_multidim_preserves_extra_dim() -> None:
    # a 2-D grouper reduces over both its dims jointly, leaving unrelated dims
    # untouched, see https://github.com/PyPSA/linopy/issues/823
    m = Model()
    v = m.add_variables(coords=[[0, 1], [0, 1], [0, 1]], dims=["i", "j", "k"])
    groups = xr.DataArray(
        [[1, 1], [2, 2]], dims=["i", "j"], coords={"i": [0, 1], "j": [0, 1]}, name="g"
    )
    expr = 1 * v
    grouped = expr.groupby(groups).sum()
    assert set(grouped.dims) == {"g", "k", "_term"}
    assert (grouped.data.g == [1, 2]).all()
    assert_linequal(grouped, expr.groupby(groups).sum(use_fallback=True))


@pytest.mark.parametrize("group_name", ["bus", "name"])
@pytest.mark.parametrize("use_fallback", [False, True])
def test_linear_expression_groupby_preserves_dim_position(
    use_fallback: bool, group_name: str
) -> None:
    # Grouping must replace the grouped dim in place, like xarray. `name` sits
    # between `scenario` and `snapshot`, so the group dim must stay in the
    # middle — also when the grouper reuses the grouped dim's name.
    m = Model()
    coords = [
        pd.Index(["s1", "s2"], name="scenario"),
        pd.Index(["a", "b", "c"], name="name"),
        pd.RangeIndex(2, name="snapshot"),
    ]
    v = m.add_variables(coords=coords, name="x")
    groups = xr.DataArray(
        ["g1", "g1", "g2"], coords={"name": ["a", "b", "c"]}, name=group_name
    )

    reference = (
        xr.DataArray(np.zeros((2, 3, 2)), coords=coords, dims=[c.name for c in coords])
        .groupby(groups)
        .sum()
    )
    grouped = (1 * v).groupby(groups).sum(use_fallback=use_fallback)

    result_dims = tuple(d for d in grouped.dims if d != TERM_DIM)
    assert result_dims == reference.dims


class TestGroupbyGrouperAlignment:
    """
    A ``pd.Series``/``DataArray`` grouper whose labels are reordered or a
    different set relative to the expression must raise, not silently regroup
    by position. See https://github.com/PyPSA/linopy/issues/827.
    """

    @staticmethod
    def _expr() -> LinearExpression:
        m = Model()
        v = m.add_variables(coords=[[0, 1, 2, 3]], dims=["i"], name="v")
        return 1 * v

    @pytest.mark.parametrize("use_fallback", [True, False])
    def test_reordered_series_raises(self, use_fallback: bool) -> None:
        expr = self._expr()
        s = pd.Series([1, 1, 2, 2], index=pd.Index([0, 1, 2, 3], name="i"), name="g")
        with pytest.raises(ValueError, match="different order"):
            expr.groupby(s.iloc[::-1]).sum(use_fallback=use_fallback)

    @pytest.mark.parametrize("use_fallback", [True, False])
    def test_reordered_dataarray_raises(self, use_fallback: bool) -> None:
        expr = self._expr()
        da = xr.DataArray([1, 1, 2, 2], coords={"i": [0, 1, 2, 3]}, name="g")
        with pytest.raises(ValueError, match="different order"):
            expr.groupby(da.isel(i=slice(None, None, -1))).sum(
                use_fallback=use_fallback
            )

    @pytest.mark.parametrize("use_fallback", [True, False])
    def test_mismatched_label_set_raises(self, use_fallback: bool) -> None:
        expr = self._expr()
        s = pd.Series([1, 1, 2, 2], index=pd.Index([0, 1, 2, 9], name="i"), name="g")
        with pytest.raises(ValueError, match="different set of labels"):
            expr.groupby(s).sum(use_fallback=use_fallback)

    def test_reordered_dataframe_raises(self) -> None:
        # the DataFrame grouper path aligns by label like Series/DataArray
        expr = self._expr()
        df = pd.DataFrame({"g": [1, 1, 2, 2]}, index=pd.Index([0, 1, 2, 3], name="i"))
        with pytest.raises(ValueError, match="different order"):
            expr.groupby(df.iloc[::-1]).sum()

    def test_reordered_ndim_dataarray_raises(self) -> None:
        m = Model()
        v = m.add_variables(coords=[[0, 1], [0, 1]], dims=["i", "j"], name="v")
        groups = xr.DataArray(
            [[1, 1], [2, 2]], dims=["i", "j"], coords={"i": [1, 0], "j": [0, 1]}
        )
        with pytest.raises(ValueError, match="dimension 'i'"):
            (1 * v).groupby(groups).sum()

    @pytest.mark.parametrize("use_fallback", [True, False])
    def test_aligned_grouper_unaffected(self, use_fallback: bool) -> None:
        # an aligned grouper still groups by label as before
        expr = self._expr()
        s = pd.Series([1, 1, 2, 2], index=pd.Index([0, 1, 2, 3], name="i"), name="g")
        grouped = expr.groupby(s).sum(use_fallback=use_fallback)
        assert (grouped.data.g == [1, 2]).all()
        assert grouped.nterm == 2

    def test_unindexed_grouper_matches_positionally(self) -> None:
        # a grouper without an index along the dim has nothing to align by
        expr = self._expr()
        da = xr.DataArray([1, 1, 2, 2], dims=["i"], name="g")  # no "i" coordinate
        grouped = expr.groupby(da).sum()
        assert (grouped.data.g == [1, 2]).all()


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_with_name(v: Variable, use_fallback: bool) -> None:
    expr = 1 * v
    groups = xr.DataArray([1] * 10 + [2] * 10, coords=v.coords, name="my_group")
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "my_group" in grouped.dims
    assert (grouped.data.my_group == [1, 2]).all()
    assert grouped.nterm == 10


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_with_series(v: Variable, use_fallback: bool) -> None:
    expr = 1 * v
    groups = pd.Series([1] * 10 + [2] * 10, index=v.indexes["dim_2"])
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "group" in grouped.dims
    assert (grouped.data.group == [1, 2]).all()
    assert grouped.nterm == 10


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_series_with_name(
    v: Variable, use_fallback: bool
) -> None:
    expr = 1 * v
    groups = pd.Series([1] * 10 + [2] * 10, index=v.indexes[v.dims[0]], name="my_group")
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "my_group" in grouped.dims
    assert (grouped.data.my_group == [1, 2]).all()
    assert grouped.nterm == 10


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_with_series_with_same_group_name(
    v: Variable, use_fallback: bool
) -> None:
    """
    Test that the group by works with a series whose name is the same as
    the dimension to group.
    """
    expr = 1 * v
    groups = pd.Series([1] * 10 + [2] * 10, index=v.indexes["dim_2"])
    groups.name = "dim_2"
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "dim_2" in grouped.dims
    assert (grouped.data.dim_2 == [1, 2]).all()
    assert grouped.nterm == 10


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_with_series_on_aux_coords(
    u: Variable, use_fallback: bool
) -> None:
    expr = 1 * u
    len_grouped_dim = len(u.data["dim_3"])
    groups = pd.Series([1] * len_grouped_dim, index=u.indexes["dim_3"])
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "group" in grouped.dims
    assert (grouped.data.group == [1]).all()
    assert grouped.nterm == len_grouped_dim


def test_linear_expression_groupby_with_dataframe(v: Variable) -> None:
    """v1: a frame grouper yields a flat `group` dim with the keys as aux coords."""
    expr = 1 * v
    groups = pd.DataFrame(
        {"a": [1] * 10 + [2] * 10, "b": list(range(4)) * 5}, index=v.indexes["dim_2"]
    )
    with pytest.raises(ValueError, match="only supported for"):
        expr.groupby(groups).sum(use_fallback=True)
    grouped = expr.groupby(groups).sum()
    assert not isinstance(grouped.indexes["group"], pd.MultiIndex)
    keys = set(zip(grouped.data.a.values, grouped.data.b.values))
    assert keys == set(pd.MultiIndex.from_frame(groups).values)
    assert grouped.nterm == 3


def test_linear_expression_groupby_with_dataframe_with_same_group_name(
    v: Variable,
) -> None:
    expr = 1 * v
    groups = pd.DataFrame(
        {"dim_2": [1] * 10 + [2] * 10, "b": list(range(4)) * 5},
        index=v.indexes["dim_2"],
    )
    grouped = expr.groupby(groups).sum()
    assert not isinstance(grouped.indexes["group"], pd.MultiIndex)
    keys = set(zip(grouped.data["dim_2"].values, grouped.data["b"].values))
    assert keys == set(pd.MultiIndex.from_frame(groups).values)
    assert grouped.nterm == 3


def test_linear_expression_groupby_multikey_is_sorted(v: Variable) -> None:
    expr = 1 * v
    groups = pd.DataFrame(
        {"a": [2, 1, 3, 1] * 5, "b": list("yxxy") * 5}, index=v.indexes["dim_2"]
    )
    grouped = expr.groupby(groups).sum()
    keys = list(zip(grouped.data["a"].values, grouped.data["b"].values))
    assert keys == [(1, "x"), (1, "y"), (2, "y"), (3, "x")]


def test_linear_expression_groupby_with_dataframe_on_aux_coords(
    backend: Model,
) -> None:
    index = pd.RangeIndex(4, name="dim_3")
    u = backend.add_variables(coords=[index], name="u").assign_coords(
        level1=("dim_3", [1, 1, 2, 2]), level2=("dim_3", ["a", "b", "a", "b"])
    )
    expr = 1 * u
    n = len(index)
    groups = pd.DataFrame({"a": [1] * n}, index=index)
    grouped = expr.groupby(groups).sum()
    assert not isinstance(grouped.indexes["group"], pd.MultiIndex)
    assert set(grouped.coords["a"].values) == {1}
    assert grouped.nterm == n


def test_linear_expression_groupby_with_dataarray(v: Variable) -> None:
    expr = 1 * v
    df = pd.DataFrame(
        {"a": [1] * 10 + [2] * 10, "b": list(range(4)) * 5}, index=v.indexes["dim_2"]
    )
    grouped = expr.groupby(xr.DataArray(df)).sum()
    assert not isinstance(grouped.indexes["group"], pd.MultiIndex)
    keys = set(zip(grouped.data.a.values, grouped.data.b.values))
    assert keys == set(pd.MultiIndex.from_frame(df).values)
    assert grouped.nterm == 3


def test_linear_expression_groupby_with_dataframe_non_aligned(v: Variable) -> None:
    # a DataFrame grouper aligns by label like Series/DataArray: a reordered
    # index raises instead of silently regrouping. See issue #827.
    expr = 1 * v
    groups = pd.DataFrame(
        {"a": [1] * 10 + [2] * 10, "b": list(range(4)) * 5}, index=v.indexes["dim_2"]
    )
    expr.groupby(groups).sum()  # aligned: fine

    with pytest.raises(ValueError, match="different order"):
        expr.groupby(groups[::-1]).sum()


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_with_const(v: Variable, use_fallback: bool) -> None:
    expr = 1 * v + 15
    groups = xr.DataArray([1] * 10 + [2] * 10, coords=v.coords)
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "group" in grouped.dims
    assert (grouped.data.group == [1, 2]).all()
    assert grouped.nterm == 10
    assert (grouped.const == 150).all()


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_asymmetric(v: Variable, use_fallback: bool) -> None:
    expr = 1 * v
    # now asymetric groups which result in different nterms
    groups = xr.DataArray([1] * 12 + [2] * 8, coords=v.coords)
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "group" in grouped.dims
    # first group must be full with vars
    assert (grouped.data.sel(group=1) > 0).all()
    # the last 4 entries of the second group must be empty, i.e. -1
    assert (grouped.data.sel(group=2).isel(_term=slice(None, -4)).vars >= 0).all()
    assert (grouped.data.sel(group=2).isel(_term=slice(-4, None)).vars == -1).all()
    assert grouped.nterm == 12


@pytest.mark.parametrize("use_fallback", [True, False])
def test_linear_expression_groupby_asymmetric_with_const(
    v: Variable, use_fallback: bool
) -> None:
    expr = 1 * v + 15
    # now asymetric groups which result in different nterms
    groups = xr.DataArray([1] * 12 + [2] * 8, coords=v.coords)
    grouped = expr.groupby(groups).sum(use_fallback=use_fallback)
    assert "group" in grouped.dims
    # first group must be full with vars
    assert (grouped.data.sel(group=1) > 0).all()
    # the last 4 entries of the second group must be empty, i.e. -1
    assert (grouped.data.sel(group=2).isel(_term=slice(None, -4)).vars >= 0).all()
    assert (grouped.data.sel(group=2).isel(_term=slice(-4, None)).vars == -1).all()
    assert grouped.nterm == 12
    assert list(grouped.const) == [180, 120]


def test_linear_expression_groupby_roll(v: Variable) -> None:
    expr = 1 * v
    groups = xr.DataArray([1] * 10 + [2] * 10, coords=v.coords)
    grouped = expr.groupby(groups).roll(dim_2=1)
    assert grouped.nterm == 1
    assert grouped.vars[0].item() == 19


def test_linear_expression_groupby_roll_with_const(v: Variable) -> None:
    expr = 1 * v + np.arange(20)
    groups = xr.DataArray([1] * 10 + [2] * 10, coords=v.coords)
    grouped = expr.groupby(groups).roll(dim_2=1)
    assert grouped.nterm == 1
    assert grouped.vars[0].item() == 19
    assert grouped.const[0].item() == 9


@pytest.mark.parametrize("boundary", ["cyclic", "non-cyclic", "ramp"])
def test_groupby_roll_by_aux_coord_period_boundary(
    tmp_path: Path, boundary: str
) -> None:
    """
    A per-period roll over an auxiliary ``period`` coord builds the same LP as
    an explicit per-period positional roll, for each period-start boundary:
    ``cyclic`` wraps, ``non-cyclic`` drops the previous term, ``ramp`` drops
    the row. A period-unaware global roll differs for ``cyclic``.
    """
    period_of = np.repeat([2020, 2030], 3)
    s = pd.RangeIndex(6, name="snapshot")
    period = xr.DataArray(period_of, dims="snapshot", coords={"snapshot": s})
    demand = xr.DataArray(
        [1.0, 3.0, 2.0, 2.0, 1.0, 3.0], dims="snapshot", coords={"snapshot": s}
    )
    is_start = xr.DataArray(
        np.isin(np.arange(6), [0, 3]), dims="snapshot", coords={"snapshot": s}
    )
    prev_pos = np.array([2, 0, 1, 5, 3, 4])

    def lp(kind: str, bnd: str) -> str:
        m = Model()
        soc = m.add_variables(lower=0, coords=[s], name="soc")
        charge = m.add_variables(lower=0, coords=[s], name="charge")
        if kind == "flat":
            grouped = (1.0 * soc).assign_coords(period=period).groupby("period")
            prev = grouped.roll(snapshot=1)
            if "period" in prev.coords:
                prev = prev.drop_vars("period")
        elif kind == "oracle":
            prev = (1.0 * soc).isel(snapshot=prev_pos).assign_coords(snapshot=s)
        else:
            prev = (1.0 * soc).roll(snapshot=1)
        if bnd == "non-cyclic":
            prev = prev.where(~is_start)
        con = 1.0 * soc - prev - 1.0 * charge == -demand
        mask = ~is_start if bnd == "ramp" else None
        m.add_constraints(con, name="soc", mask=mask)
        path = tmp_path / f"{kind}_{bnd}.lp"
        m.to_file(path, io_api="lp")
        return path.read_text()

    contrast = {"cyclic": "non-cyclic", "non-cyclic": "cyclic", "ramp": "cyclic"}
    assert lp("flat", boundary) == lp("oracle", boundary)
    assert lp("flat", boundary) != lp("flat", contrast[boundary])
    if boundary == "cyclic":
        assert lp("global", "cyclic") != lp("oracle", "cyclic")


def test_linear_expression_groupby_from_variable(v: Variable) -> None:
    groups = xr.DataArray([1] * 10 + [2] * 10, coords=v.coords)
    grouped = v.groupby(groups).sum()
    assert "group" in grouped.dims
    assert (grouped.data.group == [1, 2]).all()
    assert grouped.nterm == 10


@pytest.fixture
def groupby_ctx() -> SimpleNamespace:
    """Shared 60-element building blocks for the groupby-sum case table."""
    m = Model(sparse=False)
    rng = np.random.default_rng(0)
    idx = pd.RangeIndex(60, name="elem")
    other = pd.Index(list("abc"), name="other")
    p, q = pd.Index(list("pq"), name="p"), pd.Index([10, 20, 30], name="q")

    const = xr.DataArray(rng.normal(size=(3, 60)), coords=[other, idx])
    skewed = pd.Series(rng.choice(8, 60, p=[0.5] + [0.5 / 7] * 7), index=idx, name="g")

    return SimpleNamespace(
        m=m,
        x=m.add_variables(coords=[idx], name="x"),
        y=m.add_variables(coords=[other, idx], name="y"),
        y3=m.add_variables(coords=[p, q, idx], name="y3"),
        mx=m.add_variables(
            coords=[idx], name="mx", mask=xr.DataArray(np.arange(60) % 4 != 0, [idx])
        ),
        const=const,
        cond2d=xr.DataArray(rng.random((3, 60)) > 0.3, coords=[other, idx]),
        skewed=skewed,
        one_group=pd.Series(1, index=idx, name="g"),
        identity=pd.Series(np.arange(60), index=idx, name="g"),
    )


# (expr, groups) builders keyed by structure; `c` is the groupby_ctx fixture.
# Cases the old use_fallback=True engine also reproduces. ``where_absent``
# scatters NaN constants (with their variables dropped) over a 2-D const
# through ``.where`` — the construction v1 sanctions
# for intended absence — so the kernel's NaN-skip path stays covered there.
FALLBACK_SUM_CASES = {
    "skewed_int_groups": lambda c: (3 * c.x - 2 * c.x + 7, c.skewed),
    "multidim_with_const": lambda c: (2 * c.y + 1 * c.y + c.const, c.skewed),
    "where_absent": lambda c: (
        (2 * c.y - 3 * c.y + 1 * c.y + c.const).where(c.cond2d),
        c.skewed,
    ),
    "masked_vars": lambda c: (1 * c.mx, c.skewed),
    "single_group": lambda c: (1 * c.x, c.one_group),
    "identity_groups": lambda c: (1 * c.x, c.identity),
    "three_dims": lambda c: (4 * c.y3 + 1 * c.y3, c.skewed),
}


def _grouped_sum_on_backend(
    expr: LinearExpression, groups: pd.Series, backend: str
) -> LinearExpression:
    """
    Group-sum ``expr`` on the numpy or the lazy (dask) kernel via the public API.

    For dask the input is chunked with :meth:`LinearExpression.chunk`; the grouped
    result stays lazy until the tests read ``.vars``/``.coeffs``/``.const`` values.
    """
    if backend == "dask":
        pytest.importorskip("dask")
        expr = expr.chunk({groups.index.name: 2})
    grouped = expr.groupby(groups).sum()
    if backend == "dask":
        assert grouped.vars.chunks is not None  # stayed lazy until values are read
    return grouped


class TestGroupbySumKernel:
    """
    ``groupby(...).sum()`` builds the padded result with a single
    :func:`xarray.apply_ufunc` kernel (``_grouped_sum``) over numpy and chunked
    (dask) data. The cases the old engine also reproduces are guarded against
    ``use_fallback=True``; the ones it cannot (quadratics, masked multi-dim vars,
    coords on the grouped dim) get concrete, hand-pinned layout tests.
    """

    @dense
    def test_skewed_unsorted_groups(self, v: Variable) -> None:
        """
        The kernel must match the xarray fallback for groups that are unsorted,
        non-contiguous and of very different sizes.
        """
        expr = 2 * v + 5
        # 'b' appears 14 times, 'c' 5 times, 'a' once, scattered over the dimension
        labels = ["b"] * 4 + ["c", "a"] + ["b"] * 5 + ["c"] * 4 + ["b"] * 5
        groups = pd.Series(labels, index=v.indexes["dim_2"], name="letter")

        grouped = expr.groupby(groups).sum()
        fallback = expr.groupby(groups.to_xarray()).sum(use_fallback=True)

        assert list(grouped.coords["letter"].values) == ["a", "b", "c"]
        # padded to the largest group times the number of terms of the input
        assert grouped.nterm == 14 * expr.nterm
        assert_linequal(grouped, fallback)

        # every group carries exactly the variables of its members, rest is fill
        for letter in ["a", "b", "c"]:
            members = np.where(np.array(labels) == letter)[0]
            vars_of_group = grouped.vars.sel(letter=letter).values
            present = set(vars_of_group[vars_of_group >= 0])
            assert present == set(v.labels.values[members])
            assert (vars_of_group >= 0).sum() == len(members) * expr.nterm
            assert grouped.const.sel(letter=letter).item() == 5 * len(members)

    @dense
    @pytest.mark.parametrize("chunks", [{"dim_2": 5}, {"dim_2": 5, "_term": 1}])
    def test_chunked_runs_lazily(self, v: Variable, chunks: dict) -> None:
        """
        The kernel handles chunked (dask) data, staying lazy until computed. It
        gathers both the grouped and term dimensions into single chunks, so a
        split ``_term`` (a core dim of the scatter) is handled too -- a case the
        group-dim chunking in ``_grouped_sum_on_backend`` does not exercise.
        """
        pytest.importorskip("dask")
        expr = 2 * v + 3 * v + 5  # nterm 2, so `_term` can be split
        groups = pd.Series([1] * 12 + [2] * 8, index=v.indexes["dim_2"], name="group")

        grouped_chunked = expr.chunk(chunks).groupby(groups).sum()
        # the result stays a lazy dask graph until its values are read
        assert grouped_chunked.vars.chunks is not None

        grouped = expr.groupby(groups).sum()
        assert grouped_chunked.nterm == grouped.nterm
        assert_linequal(grouped_chunked, grouped)

    @dense
    def test_nan_groups_raise(self, v: Variable) -> None:
        expr = 1 * v
        groups = pd.Series(
            [1.0, np.nan] * 10, index=v.indexes["dim_2"], name="with_nans"
        )
        with pytest.raises(ValueError, match="NaN"):
            expr.groupby(groups).sum()

    def test_exact_padded_layout(self) -> None:
        """
        Pin the concrete padded layout the property checks abstract away: member
        order within a group, fill at the end of a short group's block, the
        ``(g, _term)`` dim order, and the per-group constant sum.
        """
        m = Model(sparse=False)
        idx = pd.RangeIndex(4, name="elem")
        x = m.add_variables(coords=[idx], name="x")
        groups = pd.Series([0, 0, 1, 0], index=idx, name="g")

        grouped = (2 * x + 5).groupby(groups).sum()
        lab = x.labels.values

        assert grouped.vars.dims == ("g", "_term")
        assert list(grouped.coords["g"].values) == [0, 1]
        assert grouped.nterm == 3  # max group size (3) * input nterm (1)
        # group 0 holds members 0, 1, 3 in order; group 1 holds member 2 then fill
        np.testing.assert_array_equal(
            grouped.vars.values, [[lab[0], lab[1], lab[3]], [lab[2], -1, -1]]
        )
        np.testing.assert_array_equal(
            grouped.coeffs.values, [[2.0, 2.0, 2.0], [2.0, np.nan, np.nan]]
        )
        np.testing.assert_array_equal(grouped.const.values, [15.0, 5.0])

    def test_exact_padded_layout_multidim(self) -> None:
        """
        Anchor the layout with a non-grouped dim and two input terms: the
        ``(nterm, max_size)`` interleaving and per-slice padding must hold.
        """
        m = Model(sparse=False)
        other = pd.Index(list("ab"), name="other")
        idx = pd.RangeIndex(4, name="elem")
        y = m.add_variables(coords=[other, idx], name="y")
        groups = pd.Series([0, 0, 1, 0], index=idx, name="g")

        grouped = (2 * y + 3 * y + 1).groupby(groups).sum()
        lab = y.labels.values  # (other, elem)

        assert set(grouped.vars.dims) == {"g", "other", "_term"}
        # the non-grouped coord survives; the group coord holds the sorted keys
        assert list(grouped.coords["other"].values) == ["a", "b"]
        assert list(grouped.coords["g"].values) == [0, 1]
        assert grouped.nterm == 6  # max group size (3) * input nterm (2)
        # group 0 holds members 0, 1, 3 in order; group 1 holds member 2 then fill
        m0 = [0, 1, 3]
        exp_vars = [
            [list(lab[o, m0]) * 2 for o in (0, 1)],
            [[lab[o, 2], -1, -1] * 2 for o in (0, 1)],
        ]
        np.testing.assert_array_equal(
            grouped.vars.transpose("g", "other", "_term").values, exp_vars
        )
        term, pad = [2.0, 2, 2, 3, 3, 3], [2.0, np.nan, np.nan, 3, np.nan, np.nan]
        np.testing.assert_array_equal(
            grouped.coeffs.transpose("g", "other", "_term").values,
            [[term, term], [pad, pad]],
        )
        np.testing.assert_array_equal(
            grouped.const.transpose("g", "other").values, [[3.0, 3], [1, 1]]
        )

    def test_exact_padded_layout_quadratic(self) -> None:
        """
        Anchor the layout for a quadratic: the ``_factor`` axis must scatter
        through to the padded result alongside the term positions.
        """
        m = Model(sparse=False)
        idx = pd.RangeIndex(4, name="elem")
        x = m.add_variables(coords=[idx], name="x")
        y = m.add_variables(coords=[idx], name="y")
        groups = pd.Series([0, 0, 1, 0], index=idx, name="g")

        grouped = (x * y).groupby(groups).sum()
        lx, ly = x.labels.values, y.labels.values

        assert set(grouped.vars.dims) == {"g", "_factor", "_term"}
        assert grouped.nterm == 3
        # factor 0 carries x, factor 1 carries y; members 0, 1, 3 then fill
        m0 = [0, 1, 3]
        exp_vars = [
            [list(lx[m0]), list(ly[m0])],
            [[lx[2], -1, -1], [ly[2], -1, -1]],
        ]
        np.testing.assert_array_equal(
            grouped.vars.transpose("g", "_factor", "_term").values, exp_vars
        )
        np.testing.assert_array_equal(
            grouped.coeffs.transpose("g", "_term").values,
            [[1.0, 1, 1], [1, np.nan, np.nan]],
        )

    def test_empty_groups(self) -> None:
        """An empty group dimension produces an empty, well-formed result."""
        m = Model(sparse=False)
        idx = pd.RangeIndex(0, name="elem")
        x = m.add_variables(coords=[idx], name="x")
        groups = pd.Series([], index=idx, name="g", dtype=int)

        grouped = (1 * x).groupby(groups).sum()
        assert grouped.nterm == 0
        assert dict(grouped.sizes) == {"g": 0, "_term": 0}

    @pytest.mark.parametrize("backend", ["numpy", "dask"])
    @pytest.mark.parametrize("case", FALLBACK_SUM_CASES)
    def test_grouped_sum_matches_fallback(
        self, groupby_ctx: SimpleNamespace, case: str, backend: str
    ) -> None:
        """
        Equivalence guard: on the cases the old engine reproduces, the scatter
        kernel must match ``use_fallback=True``, on both numpy and dask backends.
        The fallback oracle always runs on numpy.
        """
        expr, groups = FALLBACK_SUM_CASES[case](groupby_ctx)
        fallback = expr.groupby(groups).sum(use_fallback=True)
        scatter = _grouped_sum_on_backend(expr, groups, backend)
        assert_linequal(scatter, fallback)

    @pytest.mark.parametrize("backend", ["numpy", "dask"])
    def test_masked_multidim_drops_masked_members(self, backend: str) -> None:
        """
        A masked member drops out of its group (its variable never appears),
        while live members scatter as usual, across unsorted, non-contiguous
        groups. The fallback diverges here, so the expected live-variable sets
        are pinned by hand; runs on numpy and the lazy (dask) kernel.
        """
        m = Model(sparse=False)
        other = pd.Index(["a", "b"], name="other")
        idx = pd.RangeIndex(5, name="elem")
        # mask out (a, elem 2), (b, elem 0) and (b, elem 4)
        mask = xr.DataArray(
            [[True, True, False, True, True], [False, True, True, True, False]],
            coords=[other, idx],
        )
        my = m.add_variables(coords=[other, idx], name="my", mask=mask)
        # unsorted, non-contiguous groups: g0 = {1, 3}, g1 = {0, 2, 4}
        groups = pd.Series([1, 0, 1, 0, 1], index=idx, name="g")
        lab = my.labels.values  # (other, elem), masked positions are -1

        grouped = _grouped_sum_on_backend(5 * my - 2 * my, groups, backend)
        assert list(grouped.coords["g"].values) == [0, 1]

        vars_ = grouped.vars.transpose("g", "other", "_term")

        def live(g: int, o: str) -> set:
            v = vars_.sel(g=g, other=o).values
            return set(v[v >= 0].tolist())

        # masked members contribute no variable to their group's block
        assert live(0, "a") == {lab[0, 1], lab[0, 3]}
        assert live(0, "b") == {lab[1, 1], lab[1, 3]}
        assert live(1, "a") == {lab[0, 0], lab[0, 4]}  # elem 2 masked out
        assert live(1, "b") == {lab[1, 2]}  # elems 0 and 4 masked out
        # ``5*my - 2*my`` gives every live member one 5-term and one -2-term
        live_coeffs = grouped.coeffs.where(grouped.vars >= 0).values
        live_coeffs = live_coeffs[~np.isnan(live_coeffs)]
        assert (
            (live_coeffs == 5.0).sum()
            == (live_coeffs == -2.0).sum()
            == (live_coeffs.size // 2)
        )

    @pytest.mark.parametrize("backend", ["numpy", "dask"])
    def test_aux_coords_on_group_dim_dropped(self, backend: str) -> None:
        """
        Non-dimension coordinates aligned to the grouped dimension are dropped
        (they no longer have a meaning once members are collapsed), while coords
        on the surviving dimensions are kept. The fallback diverges here; runs on
        numpy and the lazy (dask) kernel.
        """
        m = Model(sparse=False)
        other = pd.Index(["a", "b"], name="other")
        idx = pd.RangeIndex(4, name="elem")
        y = m.add_variables(coords=[other, idx], name="y")
        expr = (2 * y + 1 * y).assign_coords(
            carrier=("elem", ["P", "Q", "P", "P"]),  # on the grouped dim -> dropped
            tag=(("other", "elem"), [[10, 11, 12, 13], [20, 21, 22, 23]]),  # dropped
        )
        groups = pd.Series([0, 0, 1, 0], index=idx, name="g")
        lab = y.labels.values  # (other, elem)

        grouped = _grouped_sum_on_backend(expr, groups, backend)
        assert "carrier" not in grouped.coords
        assert "tag" not in grouped.coords
        assert "other" in grouped.coords  # the surviving dim is untouched
        assert list(grouped.coords["g"].values) == [0, 1]

        # group 0 holds members 0, 1, 3 in order; group 1 holds member 2 then fill
        m0 = [0, 1, 3]
        exp_vars = [
            [list(lab[o, m0]) * 2 for o in (0, 1)],
            [[lab[o, 2], -1, -1] * 2 for o in (0, 1)],
        ]
        np.testing.assert_array_equal(
            grouped.vars.transpose("g", "other", "_term").values, exp_vars
        )

    @pytest.mark.parametrize("backend", ["numpy", "dask"])
    def test_exact_padded_layout_quadratic_with_const(self, backend: str) -> None:
        """
        Pin a mixed quadratic + linear + constant layout: the ``_factor`` axis
        carries ``-1`` for the linear term's missing second factor, padding fills
        the short group, and the per-group constant is the members' sum. Runs on
        numpy and the lazy (dask) kernel.
        """
        m = Model(sparse=False)
        idx = pd.RangeIndex(4, name="elem")
        x = m.add_variables(coords=[idx], name="x")
        y = m.add_variables(coords=[idx], name="y")
        groups = pd.Series([0, 0, 1, 0], index=idx, name="g")
        lx, ly = x.labels.values, y.labels.values

        grouped = _grouped_sum_on_backend(x * y + 2 * x + 7, groups, backend)
        assert set(grouped.vars.dims) == {"g", "_factor", "_term"}
        assert grouped.nterm == 6  # max group size (3) * input nterm (2)

        # group 0 holds members 0, 1, 3; group 1 holds member 2 then fill. Term
        # block 0 is the quadratic x*y, block 1 the linear 2*x (2nd factor -1)
        m0 = [0, 1, 3]
        exp_vars = [
            [[*lx[m0], *lx[m0]], [*ly[m0], -1, -1, -1]],
            [[lx[2], -1, -1, lx[2], -1, -1], [ly[2], -1, -1, -1, -1, -1]],
        ]
        np.testing.assert_array_equal(
            grouped.vars.transpose("g", "_factor", "_term").values, exp_vars
        )
        np.testing.assert_array_equal(
            grouped.coeffs.transpose("g", "_term").values,
            [[1.0, 1, 1, 2, 2, 2], [1, np.nan, np.nan, 2, np.nan, np.nan]],
        )
        np.testing.assert_array_equal(grouped.const.values, [21.0, 7.0])


def test_linear_expression_rolling(v: Variable) -> None:
    expr = 1 * v
    rolled = expr.rolling(dim_2=2).sum()
    assert rolled.nterm == 2

    rolled = expr.rolling(dim_2=3).sum()
    assert rolled.nterm == 3

    with pytest.raises(ValueError):
        expr.rolling().sum()


def test_linear_expression_rolling_with_const(v: Variable) -> None:
    expr = 1 * v + 15
    rolled = expr.rolling(dim_2=2).sum()
    assert rolled.nterm == 2
    assert rolled.const[0].item() == 15
    assert (rolled.const[1:] == 30).all()

    rolled = expr.rolling(dim_2=3).sum()
    assert rolled.nterm == 3
    assert rolled.const[0].item() == 15
    assert rolled.const[1].item() == 30
    assert (rolled.const[2:] == 45).all()


def test_linear_expression_rolling_from_variable(v: Variable) -> None:
    rolled = v.rolling(dim_2=2).sum()
    assert rolled.nterm == 2


def test_linear_expression_from_tuples(x: Variable, y: Variable) -> None:
    expr = LinearExpression.from_tuples((10, x), (1, y))
    assert isinstance(expr, LinearExpression)

    with pytest.raises(ValueError, match="length 2"):
        LinearExpression.from_tuples((10, x), (1,))

    expr3 = LinearExpression.from_tuples((10, x), 1)
    assert isinstance(expr3, LinearExpression)
    assert (expr3.const == 1).all()

    expr4 = LinearExpression.from_tuples((10, x), (1, y), 1)
    assert isinstance(expr4, LinearExpression)
    assert (expr4.const == 1).all()

    expr5 = LinearExpression.from_tuples(1, model=x.model)
    assert isinstance(expr5, LinearExpression)


def test_linear_expression_from_tuples_bad_calls(
    m: Model, x: Variable, y: Variable
) -> None:
    with pytest.raises(ValueError):
        LinearExpression.from_tuples((10, x), (1, y), x)

    with pytest.raises(ValueError):
        LinearExpression.from_tuples((10, x, 3), (1, y), 1)

    sv = ScalarVariable(label=0, model=m)
    with pytest.raises(TypeError):
        LinearExpression.from_tuples((np.array([1, 1]), sv))

    with pytest.raises(TypeError):
        LinearExpression.from_tuples((x, x))

    with pytest.raises(ValueError):
        LinearExpression.from_tuples(10)


def test_linear_expression_from_constant_scalar(m: Model) -> None:
    expr = LinearExpression.from_constant(model=m, constant=10)
    assert expr.is_constant
    assert isinstance(expr, LinearExpression)
    assert (expr.const == 10).all()


@dense
def test_linear_expression_from_constant_1D(m: Model) -> None:
    arr = pd.Series(index=pd.Index([0, 1], name="t"), data=[10, 20])
    expr = LinearExpression.from_constant(model=m, constant=arr)
    assert isinstance(expr, LinearExpression)
    assert list(expr.coords.keys())[0] == "t"
    assert expr.nterm == 0
    assert (expr.const.values == [10, 20]).all()
    assert expr.is_constant


@pytest.mark.parametrize(
    ("constant", "const"),
    [(10, [10, 10]), (pd.Series([10, 20], index=pd.Index([0, 1], name="t")), [10, 20])],
    ids=["scalar", "1D"],
)
def test_linear_expression_from_constant_is_built_on_the_model_store(
    backend: Model, constant: int | pd.Series, const: list[int]
) -> None:
    """A sparse model built the constant dense, so adding it to a term sparsified it with a notice."""
    expr = LinearExpression.from_constant(model=backend, constant=constant)
    assert expr.is_sparse == backend.sparse
    x = backend.add_variables(coords=[pd.Index([0, 1], name="t")], name="x")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        total = x + expr
    assert total.is_sparse == backend.sparse
    np.testing.assert_allclose(total.const.values, const)


def test_linear_expression_from_dataset_selects_on_full_coordinates(
    x: Variable,
) -> None:
    """An expression made by the constructor had no attributes to copy on a no-op ``sel``."""
    expr = LinearExpression((2 * x).data, x.model)
    full = {dim: expr.indexes[dim] for dim in expr.coord_dims}
    assert_linequal(expr.sel(full), expr)


def test_constant_linear_expression_to_polars_2D(backend: Model) -> None:
    m = backend
    index_a = pd.Index([0, 1], name="a")
    index_b = pd.Index([0, 1, 2], name="b")
    arr = np.array([[10, 20, 30], [40, 50, 60]])
    const = xr.DataArray(data=arr, coords=[index_a, index_b])

    le_variable = m.add_variables(name="var", coords=[index_a, index_b]) * 1 + const
    assert not le_variable.is_constant
    le_const = LinearExpression.from_constant(model=m, constant=const)
    assert le_const.is_constant

    var_pol = le_variable.to_polars()
    const_pol = le_const.to_polars()
    assert var_pol.shape == const_pol.shape
    assert var_pol.columns == const_pol.columns
    assert all(const_pol["const"] == var_pol["const"])
    assert all(const_pol["coeffs"].is_null())
    assert all(const_pol["vars"].is_null())


@pytest.mark.parametrize(
    ("mask", "expected"),
    [([True, False, True], [1.0, 3.0]), ([False, False, False], [])],
    ids=["partly-masked", "fully-masked"],
)
def test_masked_constant_linear_expression_to_polars_drops_absent_rows(
    backend: Model, mask: list[bool], expected: list[float]
) -> None:
    t = pd.Index([0, 1, 2], name="t")
    const = pd.Series([1.0, 2.0, 3.0], index=t)
    expr = LinearExpression.from_constant(model=backend, constant=const)
    df = expr.where(xr.DataArray(mask, coords=[t])).to_polars()
    assert df.columns == ["vars", "coeffs", "const"]
    assert df["const"].to_list() == expected


def test_reindex_from_non_unique_index_raises(backend: Model) -> None:
    x = backend.add_variables(coords=[pd.Index(["a", "a", "b"], name="d")], name="x")
    with pytest.raises(ValueError, match="duplicate values"):
        (2 * x).reindex(d=["a", "b"])


def test_reindex_onto_non_unique_index(backend: Model) -> None:
    x = backend.add_variables(coords=[pd.Index(["a", "b"], name="d")], name="x")
    res = (2 * x).reindex(d=["a", "a", "b"])
    assert res.indexes["d"].tolist() == ["a", "a", "b"]
    assert res.vars.values.ravel().tolist() == [0, 0, 1]
    assert res.coeffs.values.ravel().tolist() == [2.0, 2.0, 2.0]


def test_merge(x: Variable, y: Variable, z: Variable) -> None:
    expr1 = (10 * x + y).sum("dim_0")
    expr2 = z.sum("dim_0")

    res = merge([expr1, expr2], cls=LinearExpression)
    assert res.nterm == 6

    res: LinearExpression = merge([expr1, expr2])  # type: ignore
    assert isinstance(res, LinearExpression)

    # now concat with same length of terms
    expr1 = z.sel(dim_0=0, drop=True).sum("dim_1")
    expr2 = z.sel(dim_0=1, drop=True).sum("dim_1")

    res = merge([expr1, expr2], dim="dim_1", cls=LinearExpression)
    assert res.nterm == 3

    # now with different length of terms
    expr1 = z.sel(dim_0=0, dim_1=slice(0, 1), drop=True).sum("dim_1")
    expr2 = z.sel(dim_0=1, drop=True).sum("dim_1")

    res = merge([expr1, expr2], dim="dim_1", cls=LinearExpression)
    assert res.nterm == 3
    assert res.sel(dim_1=0).vars[2].item() == -1

    with pytest.raises(TypeError):
        merge(expr1, expr2)  # type: ignore[call-overload]


def test_linear_expression_outer_sum(x: Variable, y: Variable) -> None:
    expr = x + y
    expr2: LinearExpression = sum([x, y])  # type: ignore
    assert_linequal(expr, expr2)

    expr = 1 * x + 2 * y
    expr2: LinearExpression = sum([1 * x, 2 * y])  # type: ignore
    assert_linequal(expr, expr2)

    assert isinstance(expr.sum(), LinearExpression)


def test_rename(x: Variable, y: Variable, z: Variable) -> None:
    expr = 10 * x + y + z
    renamed = expr.rename({"dim_0": "dim_5"})
    assert set(renamed.dims) == {"dim_1", "dim_5", TERM_DIM}
    assert renamed.nterm == 3

    renamed = expr.rename({"dim_0": "dim_1", "dim_1": "dim_2"})
    assert set(renamed.dims) == {"dim_1", "dim_2", TERM_DIM}
    assert renamed.nterm == 3


@pytest.mark.parametrize("multiple", [1.0, 0.5, 2.0, 0.0])
def test_cumsum(m: Model, multiple: float) -> None:
    # Test cumsum on variable x
    var = m.variables["x"]
    cumsum = (multiple * var).cumsum()
    cumsum.nterm == 2

    # Test cumsum on sum of variables
    expr = m.variables["x"] + m.variables["y"]
    cumsum = (multiple * expr).cumsum()
    cumsum.nterm == 2


def test_simplify_basic(x: Variable) -> None:
    """Test basic simplification with duplicate terms."""
    expr = 2 * x + 3 * x + 1 * x
    simplified = expr.simplify()
    assert simplified.nterm == 1, f"Expected 1 term, got {simplified.nterm}"

    x_len = len(x.coords["dim_0"])
    # Check that the coefficient is 6 (2 + 3 + 1)
    coeffs: np.ndarray = simplified.coeffs.values
    assert len(coeffs) == x_len, f"Expected {x_len} coefficients, got {len(coeffs)}"
    assert all(coeffs == 6.0), f"Expected coefficient 6.0, got {coeffs[0]}"


def test_simplify_multiple_dimensions() -> None:
    model = Model()
    a_index = pd.Index([0, 1, 2, 3], name="a")
    b_index = pd.Index([0, 1, 2], name="b")
    coords = [a_index, b_index]
    x = model.add_variables(name="x", coords=coords)

    expr = 2 * x + 3 * x + x
    # Simplify
    simplified = expr.simplify()
    assert simplified.nterm == 1, f"Expected 1 term, got {simplified.nterm}"
    assert simplified.ndim == 2, f"Expected 2 dimensions, got {simplified.ndim}"
    assert all(simplified.coeffs.values.reshape(-1) == 6), (
        f"Expected coefficients of 6, got {simplified.coeffs.values}"
    )


def test_simplify_with_different_variables(x: Variable, y: Variable) -> None:
    """Test that different variables are kept separate."""
    # Create expression: 2*x + 3*x + 4*y
    expr = 2 * x + 3 * x + 4 * y

    # Simplify
    simplified = expr.simplify()
    # Should have 2 terms (one for x with coeff 5, one for y with coeff 4)
    assert simplified.nterm == 2, f"Expected 2 terms, got {simplified.nterm}"

    coeffs: list[float] = simplified.coeffs.values.flatten().tolist()
    assert set(coeffs) == {5.0, 4.0}, (
        f"Expected coefficients {{5.0, 4.0}}, got {set(coeffs)}"
    )


def test_simplify_with_constant(x: Variable) -> None:
    """Test that constants are preserved."""
    expr = 2 * x + 3 * x + 10

    # Simplify
    simplified = expr.simplify()

    # Check constant is preserved
    assert all(simplified.const.values == 10.0), (
        f"Expected constant 10.0, got {simplified.const.values}"
    )

    # Check coefficients
    assert all(simplified.coeffs.values == 5.0), (
        f"Expected coefficient 5.0, got {simplified.coeffs.values}"
    )


def test_simplify_cancellation(x: Variable) -> None:
    """Test that terms cancel out correctly when coefficients sum to zero."""
    expr = x - x
    simplified = expr.simplify()

    assert not simplified.has_terms.any()


def test_simplify_partial_cancellation(x: Variable, y: Variable) -> None:
    """Test partial cancellation where some terms cancel but others remain."""
    expr = 2 * x - 2 * x + 3 * y
    simplified = expr.simplify()

    assert simplified.nterm == 1, f"Expected 1 term, got {simplified.nterm}"
    assert all(simplified.coeffs.values == 3.0), (
        f"Expected coefficient 3.0, got {simplified.coeffs.values}"
    )


def test_constant_only_expression_mul_dataarray(m: Model) -> None:
    const_arr = xr.DataArray([2, 3], dims=["dim_0"])
    const_expr = LinearExpression(const_arr, m)
    assert const_expr.is_constant
    assert const_expr.nterm == 0

    data_arr = xr.DataArray([10, 20], dims=["dim_0"])
    expected_const = const_arr * data_arr

    result = const_expr * data_arr
    assert isinstance(result, LinearExpression)
    assert result.is_constant
    assert (result.const == expected_const).all()

    result_rev = data_arr * const_expr
    assert isinstance(result_rev, LinearExpression)
    assert result_rev.is_constant
    assert (result_rev.const == expected_const).all()


def test_constant_only_expression_mul_linexpr_with_vars(m: Model, x: Variable) -> None:
    const_arr = xr.DataArray([2, 3], dims=["dim_0"])
    const_expr = LinearExpression(const_arr, m)
    assert const_expr.is_constant
    assert const_expr.nterm == 0

    expr_with_vars = 1 * x + 5
    expected_coeffs = const_arr
    expected_const = const_arr * 5

    result = const_expr * expr_with_vars
    assert isinstance(result, LinearExpression)
    assert (result.coeffs == expected_coeffs).all()
    assert (result.const == expected_const).all()

    result_rev = expr_with_vars * const_expr
    assert isinstance(result_rev, LinearExpression)
    assert (result_rev.coeffs == expected_coeffs).all()
    assert (result_rev.const == expected_const).all()


def test_constant_only_expression_mul_constant_only(m: Model) -> None:
    const_arr = xr.DataArray([2, 3], dims=["dim_0"])
    const_arr2 = xr.DataArray([4, 5], dims=["dim_0"])
    const_expr = LinearExpression(const_arr, m)
    const_expr2 = LinearExpression(const_arr2, m)
    assert const_expr.is_constant
    assert const_expr2.is_constant

    expected_const = const_arr * const_arr2

    result = const_expr * const_expr2
    assert isinstance(result, LinearExpression)
    assert result.is_constant
    assert (result.const == expected_const).all()

    result_rev = const_expr2 * const_expr
    assert isinstance(result_rev, LinearExpression)
    assert result_rev.is_constant
    assert (result_rev.const == expected_const).all()


def test_constant_only_expression_mul_linexpr_with_vars_and_const(
    m: Model, x: Variable
) -> None:
    const_arr = xr.DataArray([2, 3], dims=["dim_0"])
    const_expr = LinearExpression(const_arr, m)
    assert const_expr.is_constant

    expr_with_vars_and_const = 4 * x + 10
    expected_coeffs = const_arr * 4
    expected_const = const_arr * 10

    result = const_expr * expr_with_vars_and_const
    assert isinstance(result, LinearExpression)
    assert not result.is_constant
    assert (result.coeffs == expected_coeffs).all()
    assert (result.const == expected_const).all()

    result_rev = expr_with_vars_and_const * const_expr
    assert isinstance(result_rev, LinearExpression)
    assert not result_rev.is_constant
    assert (result_rev.coeffs == expected_coeffs).all()
    assert (result_rev.const == expected_const).all()


def test_variable_names() -> None:
    m = Model(sparse=False)
    time = pd.Index(range(3), name="time")

    a = m.add_variables(name="a", coords=[time])
    b = m.add_variables(name="b", coords=[time])

    expr = a + b
    assert expr.nterm == 2
    assert expr.variable_names == {"a", "b"}

    expr = LinearExpression.from_constant(model=m, constant=5)
    assert expr.nterm == 0
    assert expr.variable_names == set()

    # Single variable expression
    expr = 1 * a
    assert expr.variable_names == {"a"}

    # Repeated variable across terms (a + a)
    expr = a + a
    assert expr.variable_names == {"a"}


def test_nterm() -> None:
    m = Model(sparse=False)
    time = pd.Index(range(3), name="time")
    all_false = xr.DataArray(False, coords=[time])
    not_0 = xr.DataArray([False, True, True], coords=[time])
    not_1 = xr.DataArray([True, False, True], coords=[time])
    not_2 = xr.DataArray([True, True, False], coords=[time])

    a = m.add_variables(name="a", coords=[time])
    b = m.add_variables(name="b", coords=[time])
    c = m.add_variables(name="c", coords=[time])

    expr = (a.where(not_0) + b.where(not_1) + c.where(not_2)).densify_terms()
    assert expr.nterm == 3

    expr = a + b.where(all_false)
    assert expr.nterm == 2


class TestJoinParameter:
    @pytest.fixture
    def m2(self) -> Model:
        m = Model()
        m.add_variables(coords=[pd.Index([0, 1, 2], name="i")], name="a")
        m.add_variables(coords=[pd.Index([1, 2, 3], name="i")], name="b")
        m.add_variables(coords=[pd.Index([0, 1, 2], name="i")], name="c")
        return m

    @pytest.fixture
    def a(self, m2: Model) -> Variable:
        return m2.variables["a"]

    @pytest.fixture
    def b(self, m2: Model) -> Variable:
        return m2.variables["b"]

    @pytest.fixture
    def c(self, m2: Model) -> Variable:
        return m2.variables["c"]

    class TestAddition:
        def test_add_expr_join_inner(self, a: Variable, b: Variable) -> None:
            result = a.to_linexpr().add(b.to_linexpr(), join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_add_expr_join_outer(self, a: Variable, b: Variable) -> None:
            result = a.to_linexpr().add(b.to_linexpr(), join="outer")
            assert list(result.indexes["i"]) == [0, 1, 2, 3]

        def test_add_expr_join_left(self, a: Variable, b: Variable) -> None:
            result = a.to_linexpr().add(b.to_linexpr(), join="left")
            assert list(result.indexes["i"]) == [0, 1, 2]

        def test_add_expr_join_right(self, a: Variable, b: Variable) -> None:
            result = a.to_linexpr().add(b.to_linexpr(), join="right")
            assert list(result.indexes["i"]) == [1, 2, 3]

        def test_add_constant_join_inner(self, a: Variable) -> None:
            const = xr.DataArray([10, 20, 30], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.to_linexpr().add(const, join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_add_constant_join_outer(self, a: Variable) -> None:
            const = xr.DataArray([10, 20, 30], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.to_linexpr().add(const, join="outer")
            assert list(result.indexes["i"]) == [0, 1, 2, 3]

        def test_add_constant_join_override(self, a: Variable, c: Variable) -> None:
            expr = a.to_linexpr()
            const = xr.DataArray([10, 20, 30], dims=["i"], coords={"i": [0, 1, 2]})
            result = expr.add(const, join="override")
            assert list(result.indexes["i"]) == [0, 1, 2]
            assert (result.const.values == const.values).all()

        def test_add_same_coords_all_joins(self, a: Variable, c: Variable) -> None:
            expr_a = 1 * a + 5
            const = xr.DataArray([1, 2, 3], dims=["i"], coords={"i": [0, 1, 2]})
            joins: list[JoinOptions] = ["override", "outer", "inner"]
            for join in joins:
                result = expr_a.add(const, join=join)
                assert list(result.coords["i"].values) == [0, 1, 2]
                np.testing.assert_array_equal(result.const.values, [6, 7, 8])

        def test_add_scalar_with_explicit_join(self, a: Variable) -> None:
            expr = 1 * a + 5
            result = expr.add(10, join="override")
            np.testing.assert_array_equal(result.const.values, [15, 15, 15])
            assert list(result.coords["i"].values) == [0, 1, 2]

    class TestSubtraction:
        def test_sub_expr_join_inner(self, a: Variable, b: Variable) -> None:
            result = a.to_linexpr().sub(b.to_linexpr(), join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_sub_constant_override(self, a: Variable) -> None:
            expr = 1 * a + 5
            other = xr.DataArray([10, 20, 30], dims=["i"], coords={"i": [5, 6, 7]})
            result = expr.sub(other, join="override")
            assert list(result.coords["i"].values) == [0, 1, 2]
            np.testing.assert_array_equal(result.const.values, [-5, -15, -25])

    class TestMultiplication:
        def test_mul_constant_join_inner(self, a: Variable) -> None:
            const = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.to_linexpr().mul(const, join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_mul_constant_join_outer(self, a: Variable) -> None:
            const = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.to_linexpr().mul(const, join="outer")
            assert list(result.indexes["i"]) == [0, 1, 2, 3]
            assert result.coeffs.sel(i=0).item() == 0
            assert result.coeffs.sel(i=1).item() == 2
            assert result.coeffs.sel(i=2).item() == 3

        def test_mul_expr_with_join_raises(self, a: Variable, b: Variable) -> None:
            with pytest.raises(TypeError, match="join parameter is not supported"):
                a.to_linexpr().mul(b.to_linexpr(), join="inner")

    class TestDivision:
        def test_div_constant_join_inner(self, a: Variable) -> None:
            const = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.to_linexpr().div(const, join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_div_constant_join_outer(self, a: Variable) -> None:
            const = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.to_linexpr().div(const, join="outer")
            assert list(result.indexes["i"]) == [0, 1, 2, 3]

        def test_div_expr_with_join_raises(self, a: Variable, b: Variable) -> None:
            with pytest.raises(TypeError):
                a.to_linexpr().div(b.to_linexpr(), join="outer")

    class TestVariableOperations:
        def test_variable_add_join(self, a: Variable, b: Variable) -> None:
            result = a.add(b, join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_variable_sub_join(self, a: Variable, b: Variable) -> None:
            result = a.sub(b, join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_variable_mul_join(self, a: Variable) -> None:
            const = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.mul(const, join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_variable_div_join(self, a: Variable) -> None:
            const = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [1, 2, 3]})
            result = a.div(const, join="inner")
            assert list(result.indexes["i"]) == [1, 2]

        def test_variable_add_outer_values(self, a: Variable, b: Variable) -> None:
            result = a.add(b, join="outer")
            assert isinstance(result, LinearExpression)
            assert set(result.coords["i"].values) == {0, 1, 2, 3}
            assert result.nterm == 2

        def test_variable_mul_override(self, a: Variable) -> None:
            other = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [5, 6, 7]})
            result = a.mul(other, join="override")
            assert isinstance(result, LinearExpression)
            assert list(result.coords["i"].values) == [0, 1, 2]
            np.testing.assert_array_equal(result.coeffs.squeeze().values, [2, 3, 4])

        def test_variable_div_override(self, a: Variable) -> None:
            other = xr.DataArray([2.0, 5.0, 10.0], dims=["i"], coords={"i": [5, 6, 7]})
            result = a.div(other, join="override")
            assert isinstance(result, LinearExpression)
            assert list(result.coords["i"].values) == [0, 1, 2]
            np.testing.assert_array_almost_equal(
                result.coeffs.squeeze().values, [0.5, 0.2, 0.1]
            )

        def test_same_shape_add_join_override(self, a: Variable, c: Variable) -> None:
            result = a.to_linexpr().add(c.to_linexpr(), join="override")
            assert list(result.indexes["i"]) == [0, 1, 2]

    class TestMerge:
        def test_merge_join_parameter(self, a: Variable, b: Variable) -> None:
            result = merge(
                [a.to_linexpr(), b.to_linexpr()], cls=LinearExpression, join="inner"
            )
            assert list(result.indexes["i"]) == [1, 2]

        def test_merge_outer_join(self, a: Variable, b: Variable) -> None:
            result = merge(
                [a.to_linexpr(), b.to_linexpr()], cls=LinearExpression, join="outer"
            )
            assert set(result.coords["i"].values) == {0, 1, 2, 3}

        def test_merge_join_left(self, a: Variable, b: Variable) -> None:
            result = merge(
                [a.to_linexpr(), b.to_linexpr()], cls=LinearExpression, join="left"
            )
            assert list(result.indexes["i"]) == [0, 1, 2]

        def test_merge_join_right(self, a: Variable, b: Variable) -> None:
            result = merge(
                [a.to_linexpr(), b.to_linexpr()], cls=LinearExpression, join="right"
            )
            assert list(result.indexes["i"]) == [1, 2, 3]

    class TestValueVerification:
        def test_add_expr_outer_const_values(self, a: Variable, b: Variable) -> None:
            expr_a = 1 * a + 5
            expr_b = 2 * b + 10
            result = expr_a.add(expr_b, join="outer")
            assert set(result.coords["i"].values) == {0, 1, 2, 3}
            assert result.const.sel(i=0).item() == 5
            assert result.const.sel(i=1).item() == 15
            assert result.const.sel(i=2).item() == 15
            assert result.const.sel(i=3).item() == 10

        def test_add_expr_inner_const_values(self, a: Variable, b: Variable) -> None:
            expr_a = 1 * a + 5
            expr_b = 2 * b + 10
            result = expr_a.add(expr_b, join="inner")
            assert list(result.coords["i"].values) == [1, 2]
            assert result.const.sel(i=1).item() == 15
            assert result.const.sel(i=2).item() == 15

        def test_add_constant_outer_fill_values(self, a: Variable) -> None:
            expr = 1 * a + 5
            const = xr.DataArray([10, 20], dims=["i"], coords={"i": [1, 3]})
            result = expr.add(const, join="outer")
            assert set(result.coords["i"].values) == {0, 1, 2, 3}
            assert result.const.sel(i=0).item() == 5
            assert result.const.sel(i=1).item() == 15
            assert result.const.sel(i=2).item() == 5
            assert result.const.sel(i=3).item() == 20

        def test_add_constant_inner_fill_values(self, a: Variable) -> None:
            expr = 1 * a + 5
            const = xr.DataArray([10, 20], dims=["i"], coords={"i": [1, 3]})
            result = expr.add(const, join="inner")
            assert list(result.coords["i"].values) == [1]
            assert result.const.sel(i=1).item() == 15

        def test_add_constant_override_positional(self, a: Variable) -> None:
            expr = 1 * a + 5
            other = xr.DataArray([10, 20, 30], dims=["i"], coords={"i": [5, 6, 7]})
            result = expr.add(other, join="override")
            assert list(result.coords["i"].values) == [0, 1, 2]
            np.testing.assert_array_equal(result.const.values, [15, 25, 35])

        def test_sub_expr_outer_const_values(self, a: Variable, b: Variable) -> None:
            expr_a = 1 * a + 5
            expr_b = 2 * b + 10
            result = expr_a.sub(expr_b, join="outer")
            assert set(result.coords["i"].values) == {0, 1, 2, 3}
            assert result.const.sel(i=0).item() == 5
            assert result.const.sel(i=1).item() == -5
            assert result.const.sel(i=2).item() == -5
            assert result.const.sel(i=3).item() == -10

        def test_mul_constant_override_positional(self, a: Variable) -> None:
            expr = 1 * a + 5
            other = xr.DataArray([2, 3, 4], dims=["i"], coords={"i": [5, 6, 7]})
            result = expr.mul(other, join="override")
            assert list(result.coords["i"].values) == [0, 1, 2]
            np.testing.assert_array_equal(result.const.values, [10, 15, 20])
            np.testing.assert_array_equal(result.coeffs.squeeze().values, [2, 3, 4])

        def test_mul_constant_outer_fill_values(self, a: Variable) -> None:
            expr = 1 * a + 5
            other = xr.DataArray([2, 3], dims=["i"], coords={"i": [1, 3]})
            result = expr.mul(other, join="outer")
            assert set(result.coords["i"].values) == {0, 1, 2, 3}
            assert result.const.sel(i=0).item() == 0
            assert result.const.sel(i=1).item() == 10
            assert result.const.sel(i=2).item() == 0
            assert result.const.sel(i=3).item() == 0
            assert result.coeffs.squeeze().sel(i=1).item() == 2
            assert result.coeffs.squeeze().sel(i=0).item() == 0

        def test_div_constant_override_positional(self, a: Variable) -> None:
            expr = 1 * a + 10
            other = xr.DataArray([2.0, 5.0, 10.0], dims=["i"], coords={"i": [5, 6, 7]})
            result = expr.div(other, join="override")
            assert list(result.coords["i"].values) == [0, 1, 2]
            np.testing.assert_array_equal(result.const.values, [5.0, 2.0, 1.0])

        def test_div_constant_outer_fill_values(self, a: Variable) -> None:
            expr = 1 * a + 10
            other = xr.DataArray([2.0, 5.0], dims=["i"], coords={"i": [1, 3]})
            result = expr.div(other, join="outer")
            assert set(result.coords["i"].values) == {0, 1, 2, 3}
            assert result.const.sel(i=1).item() == pytest.approx(5.0)
            assert result.coeffs.squeeze().sel(i=1).item() == pytest.approx(0.5)
            assert result.const.sel(i=0).item() == 0
            assert result.coeffs.squeeze().sel(i=0).item() == 0

    class TestQuadratic:
        def test_quadratic_add_expr_join_inner(self, a: Variable) -> None:
            quad = a.to_linexpr() * a.to_linexpr()
            const = xr.DataArray([10, 20], dims=["i"], coords={"i": [0, 1]})
            result = quad.add(const, join="inner")
            assert list(result.indexes["i"]) == [0, 1]


class TestOuterJoinFill:
    @pytest.fixture
    def operands(self) -> dict[str, Any]:
        m = Model(sparse=False)
        full = m.add_variables(coords=[pd.Index([0, 1], name="i")], name="full")
        part = m.add_variables(coords=[pd.Index([1], name="i")], name="part")
        return {
            "expr_full": 1 * full + 2,
            "expr_part": 1 * part + 2,
            "const_full": xr.DataArray([2.0, 2.0], dims=["i"], coords={"i": [0, 1]}),
            "const_part": xr.DataArray([2.0], dims=["i"], coords={"i": [1]}),
        }

    @pytest.mark.parametrize(
        ("op", "const", "coeffs"),
        [
            pytest.param(
                lambda o: o["expr_full"].add(o["expr_part"], join="outer"),
                2.0,
                [1.0, np.nan],
                id="add-expr-missing-right",
            ),
            pytest.param(
                lambda o: o["expr_part"].add(o["expr_full"], join="outer"),
                2.0,
                [np.nan, 1.0],
                id="add-expr-missing-left",
            ),
            pytest.param(
                lambda o: o["expr_full"].add(o["const_part"], join="outer"),
                2.0,
                [1.0],
                id="add-const-missing",
            ),
            pytest.param(
                lambda o: o["expr_part"].add(o["const_full"], join="outer"),
                2.0,
                [np.nan],
                id="add-expr-missing",
            ),
            pytest.param(
                lambda o: o["expr_full"].sub(o["expr_part"], join="outer"),
                2.0,
                [1.0, np.nan],
                id="sub-expr-missing-right",
            ),
            pytest.param(
                lambda o: o["expr_part"].sub(o["expr_full"], join="outer"),
                -2.0,
                [np.nan, -1.0],
                id="sub-expr-missing-left",
            ),
            pytest.param(
                lambda o: o["expr_full"].sub(o["const_part"], join="outer"),
                2.0,
                [1.0],
                id="sub-const-missing",
            ),
            pytest.param(
                lambda o: o["expr_part"].sub(o["const_full"], join="outer"),
                -2.0,
                [np.nan],
                id="sub-expr-missing",
            ),
            pytest.param(
                lambda o: o["expr_full"].mul(o["const_part"], join="outer"),
                0.0,
                [0.0],
                id="mul-factor-missing",
            ),
            pytest.param(
                lambda o: o["expr_part"].mul(o["const_full"], join="outer"),
                0.0,
                [np.nan],
                id="mul-expr-missing",
            ),
            pytest.param(
                lambda o: o["expr_full"].div(o["const_part"], join="outer"),
                0.0,
                [0.0],
                id="div-divisor-missing",
            ),
            pytest.param(
                lambda o: o["expr_part"].div(o["const_full"], join="outer"),
                0.0,
                [np.nan],
                id="div-numerator-missing",
            ),
        ],
    )
    def test_value_at_created_position(
        self,
        operands: dict[str, Any],
        op: Callable[[dict[str, Any]], LinearExpression],
        const: float,
        coeffs: list[float],
    ) -> None:
        result = op(operands)
        assert list(result.indexes["i"]) == [0, 1]
        assert result.const.sel(i=0).item() == const
        np.testing.assert_array_equal(result.coeffs.sel(i=0).values, coeffs)

    @pytest.mark.parametrize(
        ("op", "const", "coeff"),
        [
            pytest.param(
                lambda o: o["expr_full"].add(
                    o["const_part"], join="outer", fill_value=10
                ),
                12.0,
                1.0,
                id="add",
            ),
            pytest.param(
                lambda o: o["expr_full"].sub(
                    o["const_part"], join="outer", fill_value=10
                ),
                -8.0,
                1.0,
                id="sub",
            ),
            pytest.param(
                lambda o: o["expr_full"].mul(
                    o["const_part"], join="outer", fill_value=1
                ),
                2.0,
                1.0,
                id="mul",
            ),
            pytest.param(
                lambda o: o["expr_full"].div(
                    o["const_part"], join="outer", fill_value=1
                ),
                2.0,
                1.0,
                id="div",
            ),
        ],
    )
    def test_fill_value_overrides_the_default(
        self,
        operands: dict[str, Any],
        op: Callable[[dict[str, Any]], LinearExpression],
        const: float,
        coeff: float,
    ) -> None:
        result = op(operands)
        assert result.const.sel(i=0).item() == const
        assert result.coeffs.sel(i=0).item() == coeff

    def test_fill_value_without_join_raises(self, operands: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="requires an explicit join="):
            operands["expr_full"].mul(operands["const_full"], fill_value=1)

    def test_fill_value_with_expression_raises(self, operands: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="constant operands only"):
            operands["expr_full"].add(operands["expr_part"], join="outer", fill_value=1)

    @pytest.mark.parametrize(
        "op",
        [
            pytest.param(
                lambda o: o["expr_full"].add(
                    o["expr_part"], join="outer", fill_value=ABSENT
                ),
                id="add-expr",
            ),
            pytest.param(
                lambda o: o["expr_full"].sub(
                    o["expr_part"], join="outer", fill_value=ABSENT
                ),
                id="sub-expr",
            ),
            pytest.param(
                lambda o: o["expr_full"].add(
                    o["const_part"], join="outer", fill_value=ABSENT
                ),
                id="add-const",
            ),
            pytest.param(
                lambda o: o["expr_part"].add(
                    o["const_full"], join="outer", fill_value=ABSENT
                ),
                id="add-const-expr-missing",
            ),
            pytest.param(
                lambda o: o["expr_full"].sub(
                    o["const_part"], join="outer", fill_value=ABSENT
                ),
                id="sub-const",
            ),
            pytest.param(
                lambda o: o["expr_full"].mul(
                    o["const_part"], join="outer", fill_value=ABSENT
                ),
                id="mul-const",
            ),
            pytest.param(
                lambda o: o["expr_full"].div(
                    o["const_part"], join="outer", fill_value=ABSENT
                ),
                id="div-const",
            ),
        ],
    )
    def test_absent_keeps_created_position_absent(
        self,
        operands: dict[str, Any],
        op: Callable[[dict[str, Any]], LinearExpression],
    ) -> None:
        result = op(operands)
        assert list(result.indexes["i"]) == [0, 1]
        assert np.isnan(result.const.sel(i=0).item())
        assert np.isnan(result.coeffs.sel(i=0).values).all()
        assert not np.isnan(result.const.sel(i=1).item())

    def test_absent_drops_the_row_from_the_constraint(
        self, operands: dict[str, Any]
    ) -> None:
        lhs = operands["expr_full"].add(
            operands["expr_part"], join="outer", fill_value=ABSENT
        )
        con = lhs.model.add_constraints(lhs >= 10, name="joint")
        np.testing.assert_array_equal(con.mask.values, [False, True])

    def test_absent_matches_the_reindex_workaround(
        self, operands: dict[str, Any]
    ) -> None:
        union = pd.Index([0, 1], name="i")
        expected = operands["expr_full"].reindex(i=union) + operands[
            "expr_part"
        ].reindex(i=union)
        result = operands["expr_full"].add(
            operands["expr_part"], join="outer", fill_value=ABSENT
        )
        assert_linequal(result, expected)

    def test_absent_slot_reports_isnull(self, operands: dict[str, Any]) -> None:
        result = operands["expr_full"].add(
            operands["expr_part"], join="outer", fill_value=ABSENT
        )
        np.testing.assert_array_equal(result.isnull().values, [True, False])
        np.testing.assert_array_equal((result * 3).isnull().values, [True, False])
        filled = operands["expr_full"].add(operands["expr_part"], join="outer")
        np.testing.assert_array_equal(filled.isnull().values, [False, False])

    def test_nan_fill_value_raises(self, operands: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="fill_value=NaN is ambiguous"):
            operands["expr_full"].add(
                operands["const_part"], join="outer", fill_value=np.nan
            )

    def test_absent_via_merge(self, operands: dict[str, Any]) -> None:
        merged = merge(
            [operands["expr_full"], operands["expr_part"]],
            join="outer",
            fill_value=ABSENT,
            cls=LinearExpression,
        )
        expected = operands["expr_full"].add(
            operands["expr_part"], join="outer", fill_value=ABSENT
        )
        assert_linequal(merged, expected)

    def test_merge_rejects_a_numeric_fill_value(self, operands: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="only accepts fill_value=linopy.ABSENT"):
            merge(
                [operands["expr_full"], operands["expr_part"]],
                join="outer",
                fill_value=1,
            )

    def test_carried_absence_still_propagates(self) -> None:
        m = Model()
        x = m.add_variables(coords=[pd.Index([0, 1], name="i")], name="x")
        shifted = (1 * x).shift(i=1)
        const = xr.DataArray([2.0, 2.0], dims=["i"], coords={"i": [1, 2]})
        result = shifted.add(const, join="outer")
        assert list(result.indexes["i"]) == [0, 1, 2]
        assert np.isnan(result.const.sel(i=0).item())
        assert result.const.sel(i=2).item() == 2.0


@pytest.mark.parametrize("quadratic", [False, True], ids=["linear", "quadratic"])
def test_broadcast_like_keeps_const_off_helper_dims(
    backend: Model, quadratic: bool
) -> None:
    t, n = pd.RangeIndex(2, name="t"), pd.RangeIndex(3, name="n")
    x = backend.add_variables(coords=[t, n], name="x")
    expr = ((x * x if quadratic else x) + 1).sum("n")
    res = expr.broadcast_like(xr.DataArray(np.ones((2, 3)), coords=[t, n]))
    assert set(res.const.dims) == {"t", "n"}
    assert (res.const == 3).all()


def test_linear_expression_from_rule_matches_across_layouts() -> None:
    i, j = pd.RangeIndex(4, name="i"), pd.Index(["a", "b"], name="j")

    def build(sparse: bool) -> LinearExpression:
        m = Model(sparse=sparse)
        x = m.add_variables(coords=[i, j], name="x")

        def rule(m: Model, i: int, j: str) -> ScalarLinearExpression | None:
            if i == 0:
                return None
            if i == 1:
                return 2 * x.at[i, j]
            return 2 * x.at[i, j] + 3 * x.at[i - 1, j] - x.at[i, j]

        return LinearExpression.from_rule(m, rule, [i, j])

    sparse = build(sparse=True)
    assert sparse.is_sparse
    assert_linequal(sparse, build(sparse=False))
