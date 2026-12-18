"""
Conformance of the dense and the sparse (CSR) backend: every operation either
keeps the sparse backing, names why it falls back to dense, or converts to a
quadratic expression, which has no sparse backing. Both backends agree on the
result.
"""

from __future__ import annotations

import inspect
import re
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import linopy
from linopy import LinearExpression, Model, QuadraticExpression, Variable
from linopy.constants import TERM_DIM
from linopy.constraints import Constraint
from linopy.csr import CSRStore
from linopy.store import DenseStore
from linopy.testing import (
    assert_conequal,
    assert_equivalent,
    assert_linequal,
    assert_model_equal,
    assert_quadequal,
)

KEPT = "kept"
CONVERTED = "converted"
ELLIPSIS: Any = ...
RENAME = "rename(non-dimension names)"
DROP_VARS = "drop_vars(dimension or data variable)"
ASSIGNMENT = "assignment(const)"
ASSIGN_COEFFS = "assignment(coeffs)"
SPARSIFIED = "sparsified: merge with a sparse operand"

A = pd.Index([0, 1, 2], name="a")
B = pd.Index(["p", "q"], name="b")
C = pd.Index([10, 20], name="c")
TAG = ("a", ["u", "v", "u"])
COND = xr.DataArray([True, False, True], coords=[A])
OVER_A = xr.DataArray([1.0, 2.0, 3.0], coords=[A])
OVER_AB = xr.DataArray(np.arange(6.0).reshape(3, 2), coords=[A, B])
OVER_B = xr.DataArray([1.0, 2.0], coords=[B])
OVER_BC = xr.DataArray(np.arange(4.0).reshape(2, 2), coords=[B, C])
OVER_C = xr.DataArray([1.0, 2.0], coords=[C])
SHIFTED_A = xr.DataArray([1.0, 2.0], coords=[pd.Index([1, 5], name="a")])
COEFFS = OVER_AB.expand_dims({TERM_DIM: 2}, axis=-1)
SERIES = pd.Series([0, 1, 0], index=A, name="g")
FRAME = pd.DataFrame({"k1": [0, 1, 0], "k2": [1, 1, 2]}, index=A)
RELATION_FRAME = pd.DataFrame({"a": [0, 0, 1, 2, 2], "g": ["u", "v", "v", "u", "w"]})
RELATION = linopy.Relation(RELATION_FRAME, "a", "g")
GROUPS = pd.Index(["u", "v", "w", "z"], name="g")
RELATION_GROUPS = linopy.Relation(RELATION_FRAME, "a", "g", groups=GROUPS)
RELATION_EMPTY = linopy.Relation(RELATION_FRAME.iloc[:0], "a", "g", groups=GROUPS)
R = pd.RangeIndex(3, name="r")
AT_R = xr.DataArray([2, 0, 2], coords=[R])
MULTI_R = xr.Coordinates.from_pandas_multiindex(
    pd.MultiIndex.from_tuples([("x", 1), ("y", 2)], names=["k1", "k2"]), "r"
)
PAIRS = pd.Index([(2020, 0), (2030, 0), (2040, 1)], name="a", tupleize_cols=False)


def var(e: LinearExpression, name: str) -> Variable:
    return e.model.variables[name]


def dense_linexpr(v: Variable) -> LinearExpression:
    return v._linexpr(DenseStore)


def dense_merged(e: LinearExpression) -> pd.DataFrame:
    res = dense_linexpr(var(e, "x")) + dense_linexpr(var(e, "y"))
    assert not res.is_sparse
    return frame(res.flat)


def grid(m: Model) -> LinearExpression:
    x = m.add_variables(coords=[A, B], name="x").assign_coords(tag=TAG)
    y = m.add_variables(coords=[A], name="y").assign_coords(tag=TAG)
    return 2 * x + y


def single(m: Model) -> LinearExpression:
    return 1 * m.add_variables(coords=[A], name="y")


def non_unique(m: Model) -> LinearExpression:
    a = pd.Index([0, 0, 1], name="a")
    m.add_variables(coords=[a, B], name="w")
    return 1 * m.add_variables(coords=[a], name="n")


def zero_size(m: Model) -> LinearExpression:
    return 1 * m.add_variables(coords=[pd.Index([], dtype=int, name="a")], name="n")


def tupled(m: Model) -> LinearExpression:
    return 2 * m.add_variables(coords=[PAIRS, B], name="x")


def without_tag(e: LinearExpression) -> LinearExpression:
    return e.drop_vars("tag")


def with_2d_coord(e: LinearExpression) -> LinearExpression:
    return e.assign_coords(two=(("a", "b"), np.arange(6).reshape(3, 2)))


def with_key(e: LinearExpression) -> LinearExpression:
    return e.assign_coords(g=("a", [0, 1, 0]))


def coords_reassigned(e: LinearExpression) -> LinearExpression:
    named = e.model.add_expressions(e, name="named")
    e.model.assign_coords(a=[7, 8, 9])
    assert isinstance(named, LinearExpression)
    return named


def frame(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(list(df.columns), ignore_index=True)


def const_assigned(value: xr.DataArray) -> Callable[[LinearExpression], Any]:
    def op(e: LinearExpression) -> LinearExpression:
        e.const = value
        return e.fillna(0.0)

    return op


def picked(
    indexers: dict[str, Any], drop: bool
) -> Callable[[LinearExpression], LinearExpression]:
    return lambda e: e.isel(indexers, drop=drop)


def coeffs_assigned(e: LinearExpression) -> LinearExpression:
    e.coeffs = COEFFS
    return e


def merged_along_a(e: LinearExpression) -> LinearExpression:
    other = 1 * var(e, "y")
    res = linopy.merge([e.drop_vars("tag"), other], dim="a")
    assert other.is_sparse == e.is_sparse
    assert isinstance(res, LinearExpression)
    return res


def override_merge_raises(e: LinearExpression) -> LinearExpression:
    with pytest.raises(xr.AlignmentError):
        linopy.merge([e, e.sel(a=[0, 1])], join="override")
    return e


class Case(NamedTuple):
    build: Callable[[Model], LinearExpression]
    op: Callable[[LinearExpression], Any]
    expected: str


CASES: dict[str, Case] = {
    "sel": Case(grid, lambda e: e.sel(a=[0, 2]), KEPT),
    "isel": Case(grid, lambda e: e.isel(a=slice(0, 2)), KEPT),
    "isel-scalar": Case(grid, lambda e: e.isel(b=0), KEPT),
    "isel-scalar-coord": Case(
        grid, lambda e: e.assign_coords(s=5).isel(a=1, drop=True), KEPT
    ),
    "isel-scalar-tuple": Case(tupled, lambda e: e.isel(a=1), KEPT),
    "isel-scalar-tuple-coord": Case(
        grid, lambda e: e.assign_coords(pair=("a", PAIRS.to_numpy())).isel(a=1), KEPT
    ),
    "getitem": Case(grid, lambda e: e[0:2], KEPT),
    "roll": Case(grid, lambda e: e.roll(a=1), KEPT),
    "roll-coords": Case(grid, lambda e: e.roll(a=1, roll_coords=True), KEPT),
    "sel-scalar": Case(grid, lambda e: e.sel(a=1), KEPT),
    "sel-pointwise": Case(
        grid,
        lambda e: e.sel(a=xr.DataArray([0, 1], dims="c")),
        "sel(new dimensions or coordinates)",
    ),
    "isel-pointwise": Case(
        grid,
        lambda e: e.isel(a=xr.DataArray([0, 1], dims="c")),
        "isel(new dimensions or coordinates)",
    ),
    "isel-vectorised": Case(
        grid, lambda e: e.isel(a=AT_R, b=xr.DataArray([0, 1, 1], coords=[R])), KEPT
    ),
    "sel-vectorised": Case(grid, lambda e: e.sel(a=AT_R), KEPT),
    "sel-multiindex-indexer": Case(
        grid,
        lambda e: e.sel(a=xr.DataArray([2, 0], coords=MULTI_R)),
        "sel(new dimensions or coordinates)",
    ),
    "getitem-new-dim": Case(grid, lambda e: e[xr.DataArray([0, 1], coords=[C])], KEPT),
    "shift": Case(grid, lambda e: e.shift(a=1), KEPT),
    "shift-negative": Case(grid, lambda e: e.shift(a=-1), KEPT),
    "shift-fill-value": Case(
        grid, lambda e: e.shift(a=1, fill_value=0), "shift(fill_value)"
    ),
    "where": Case(grid, lambda e: e.where(COND), KEPT),
    "where-scalar-other": Case(grid, lambda e: e.where(COND, 1.0), KEPT),
    "where-drop": Case(grid, lambda e: e.where(COND, drop=True), KEPT),
    "where-callable": Case(
        grid, lambda e: e.where(lambda _: COND), "where(condition no DataArray)"
    ),
    "where-array-other": Case(
        grid, lambda e: e.where(COND, OVER_AB), "where(non-scalar other)"
    ),
    "where-expression-other": Case(
        grid, lambda e: e.where(COND, 3 * e), "where(non-scalar other)"
    ),
    "where-new-dim": Case(
        grid, lambda e: e.where(xr.DataArray([True, False], coords=[C])), KEPT
    ),
    "where-drop-scalar-other": Case(
        grid, lambda e: e.where(COND, 1.0, drop=True), "where(other with drop)"
    ),
    "sum-dim": Case(grid, lambda e: e.sum("a"), KEPT),
    "sum-dims": Case(grid, lambda e: e.sum(["b", "a"]), KEPT),
    "sum-all": Case(grid, lambda e: e.sum(), KEPT),
    "sum-ellipsis": Case(grid, lambda e: e.sum(ELLIPSIS), KEPT),
    "sum-term": Case(grid, lambda e: e.sum(TERM_DIM), KEPT),
    "sum-drop-zeros": Case(grid, lambda e: (0 * e).sum("b", drop_zeros=True), KEPT),
    "fillna-scalar": Case(grid, lambda e: e.where(COND).fillna(1.0), KEPT),
    "fillna-array": Case(
        grid, lambda e: e.where(COND).fillna(OVER_AB), "fillna(non-scalar value)"
    ),
    "fillna-expression": Case(
        grid, lambda e: e.where(COND).fillna(3 * e), "fillna(non-scalar value)"
    ),
    "reindex": Case(grid, lambda e: e.reindex(a=[0, 1, 5]), KEPT),
    "reindex-method": Case(
        grid, lambda e: e.reindex(a=[0, 1, 3], method="nearest"), "reindex(method=...)"
    ),
    "reindex-tolerance": Case(
        grid,
        lambda e: e.reindex(a=[0, 1, 3], method="nearest", tolerance=1),
        "reindex(method=...)",
    ),
    "reindex-fill-value": Case(
        grid,
        lambda e: e.reindex(a=[0, 5], fill_value={"vars": -1, "coeffs": 0, "const": 0}),
        "reindex(fill_value=...)",
    ),
    "reindex-copy": Case(
        grid, lambda e: e.reindex(a=[0, 1, 5], copy=False), "reindex(copy=False)"
    ),
    "reindex-off-grid": Case(
        grid, lambda e: e.reindex(c=C), "reindex(indexers off the grid)"
    ),
    "reindex-non-unique": Case(
        grid, lambda e: e.reindex(a=[0, 0, 1]), "reindex(non-unique index)"
    ),
    "rename-dim": Case(grid, lambda e: e.rename(a="d"), KEPT),
    "rename-aux": Case(grid, lambda e: e.rename(tag="label"), RENAME),
    "rename-const": Case(grid, lambda e: e.rename(const="k"), RENAME),
    "drop-vars-aux": Case(grid, lambda e: e.drop_vars("tag"), KEPT),
    "drop-vars-dim": Case(grid, lambda e: e.drop_vars("b"), DROP_VARS),
    "drop-vars-callable": Case(
        grid, lambda e: e.drop_vars(lambda ds: "tag"), "drop_vars(callable)"
    ),
    "drop-vars-const": Case(grid, lambda e: e.drop_vars("const"), DROP_VARS),
    "add-scalar": Case(grid, lambda e: e + 1.5, KEPT),
    "rsub-scalar": Case(grid, lambda e: 3 - e, KEPT),
    "div-scalar": Case(grid, lambda e: e / 2, KEPT),
    "add-array": Case(grid, lambda e: e + OVER_A, KEPT),
    "mul-array": Case(grid, lambda e: e * OVER_AB, KEPT),
    "div-array": Case(grid, lambda e: e / OVER_B, KEPT),
    "sub-join-outer": Case(grid, lambda e: e.sub(SHIFTED_A, join="outer"), KEPT),
    "mul-join-inner": Case(grid, lambda e: e.mul(SHIFTED_A, join="inner"), KEPT),
    "add-join-left": Case(grid, lambda e: e.add(SHIFTED_A, join="left"), KEPT),
    "add-array-new-dim": Case(grid, lambda e: e + OVER_C, KEPT),
    "mul-array-new-dim": Case(grid, lambda e: e * OVER_C, KEPT),
    "div-array-new-dim": Case(grid, lambda e: e / OVER_C, KEPT),
    "add-array-new-dim-join-outer": Case(
        grid, lambda e: e.add(SHIFTED_A * OVER_C, join="outer"), KEPT
    ),
    "neg": Case(grid, lambda e: -e, KEPT),
    "mul-scalar": Case(grid, lambda e: e * 3, KEPT),
    "mul-constant-expression": Case(
        grid, lambda e: e * LinearExpression(OVER_A, e.model), KEPT
    ),
    "rmul-constant-expression": Case(
        single, lambda e: LinearExpression(OVER_A, e.model) * e, KEPT
    ),
    "matmul-shared-dim": Case(grid, lambda e: e @ OVER_B, KEPT),
    "matmul-new-dim": Case(grid, lambda e: e @ OVER_BC, KEPT),
    "matmul-zero-dim": Case(
        grid, lambda e: e.sum() @ 2, "matmul(zero-dimensional expression)"
    ),
    "matmul-non-unique": Case(
        non_unique,
        lambda e: e @ xr.DataArray([1.0, 2.0, 3.0], coords=[e.indexes["a"]]),
        "matmul(non-unique labels)",
    ),
    "matmul-zero-size": Case(
        zero_size,
        lambda e: e @ xr.DataArray([], coords=[e.indexes["a"]]),
        "matmul(zero-size grid)",
    ),
    "matmul-no-shared-dim": Case(
        grid,
        lambda e: e @ OVER_C,
        "matmul(operand sharing no dimension or with an unlabelled one)",
    ),
    "add-expr-same-grid": Case(grid, lambda e: e + 2 * e, KEPT),
    "add-expr-cross-grid": Case(grid, lambda e: e + 1 * var(e, "y"), KEPT),
    "add-expr-join-outer": Case(
        grid,
        lambda e: e.add(1 * var(e, "y").sel(a=[1, 2]), join="outer"),
        KEPT,
    ),
    "add-dense-operand": Case(
        grid, lambda e: e + dense_linexpr(var(e, "y")), SPARSIFIED
    ),
    "add-dense-operands": Case(grid, dense_merged, KEPT),
    "merge-along-grid-dim": Case(
        grid, lambda e: linopy.merge([e.sel(a=[0]), e.sel(a=[1, 2])], dim="a"), KEPT
    ),
    "merge-kwargs": Case(
        grid,
        lambda e: linopy.merge([e, e], combine_attrs="drop"),
        "merge(extra arguments)",
    ),
    "merge-dataset-operand": Case(
        grid,
        lambda e: linopy.merge([e, dense_linexpr(var(e, "y")).data]),
        "merge(operand not a LinearExpression)",
    ),
    "merge-spread-along-dim": Case(
        grid,
        merged_along_a,
        "merge(operands over different dimensions)",
    ),
    "merge-new-dim": Case(
        grid, lambda e: linopy.merge([e, e], dim="c"), "merge(new dimension)"
    ),
    "merge-non-unique": Case(
        non_unique, lambda e: e + 1 * var(e, "w"), "merge(non-unique labels)"
    ),
    "merge-non-unique-dense-operand": Case(
        non_unique,
        lambda e: e + dense_linexpr(var(e, "w")),
        "merge(non-unique labels)",
    ),
    "merge-dense-operands-around-sparse": Case(
        grid,
        lambda e: linopy.merge(
            [dense_linexpr(var(e, "y")), e, dense_linexpr(var(e, "x"))]
        ),
        SPARSIFIED,
    ),
    "merge-differing-grids": Case(
        lambda m: without_tag(grid(m)),
        lambda e: linopy.merge([e.sum("a"), e.sel(a=[0, 1]), e.sel(a=[1, 2])]),
        "merge(differing grids with join=None)",
    ),
    "merge-override-differing-shapes": Case(
        lambda m: without_tag(grid(m)),
        override_merge_raises,
        'merge(join="override" with differently shaped grids)',
    ),
    "merge-dense-2d-coord": Case(
        grid,
        lambda e: e + with_2d_coord(dense_linexpr(var(e, "x"))),
        "merge(coordinates the Grid cannot hold: two)",
    ),
    "merge-factor-dim": Case(
        grid,
        lambda e: linopy.merge([e, e], dim="_factor", cls=QuadraticExpression),
        CONVERTED,
    ),
    "to-constraint-scalar": Case(grid, lambda e: e.to_constraint("<=", 1), KEPT),
    "to-constraint-array": Case(grid, lambda e: e.to_constraint(">=", OVER_A), KEPT),
    "to-constraint-expression": Case(
        grid, lambda e: e.to_constraint("<=", 1 * var(e, "y")), KEPT
    ),
    "to-constraint-expression-eq": Case(
        grid, lambda e: e.to_constraint("==", 1 * var(e, "y")), KEPT
    ),
    "to-constraint-update-coeffs": Case(
        grid,
        lambda e: e.to_constraint("<=", 1).update(coeffs=2.0),
        "update(coeffs=, variables=)",
    ),
    "to-constraint-update-lhs-off-grid": Case(
        grid,
        lambda e: e.to_constraint("<=", 1).update(
            lhs=with_2d_coord(dense_linexpr(var(e, "x")))
        ),
        "update(lhs=)",
    ),
    "constraint-data": Case(grid, lambda e: e.to_constraint("<=", 1).data, KEPT),
    "constraint-coeffs": Case(grid, lambda e: e.to_constraint("<=", 1).coeffs, KEPT),
    "constraint-sel": Case(
        grid, lambda e: e.to_constraint("<=", 1).sel(a=[0, 1]), KEPT
    ),
    "constraint-sel-unlabelled": Case(
        grid,
        lambda e: e.to_constraint("<=", 1).sel(a=xr.DataArray([0, 2], dims="r")),
        "sel(new dimensions or coordinates)",
    ),
    "constraint-assign-coords": Case(
        grid, lambda e: e.to_constraint("<=", 1).assign_coords(a=[7, 8, 9]), KEPT
    ),
    "constraint-getitem": Case(
        grid, lambda e: e.to_constraint("<=", 1)[{"a": [0, 1]}], KEPT
    ),
    "constraint-expand-dims": Case(
        grid,
        lambda e: e.to_constraint("<=", 1).expand_dims(c=C),
        "expand_dims(no sparse path)",
    ),
    "to-constraint-array-sign": Case(
        grid,
        lambda e: e.to_constraint(xr.DataArray(["<=", ">=", "<="], coords=[A]), 1),
        "to_constraint(non-scalar sign)",
    ),
    "to-constraint-rhs-off-grid": Case(
        grid, lambda e: e.to_constraint("<=", OVER_C), KEPT
    ),
    "to-constraint-rhs-unlabelled-off-grid": Case(
        grid,
        lambda e: e.to_constraint("<=", xr.DataArray([1.0, 2.0], dims="c")),
        KEPT,
    ),
    "groupby-series": Case(grid, lambda e: e.groupby(SERIES).sum(), KEPT),
    "groupby-dataframe": Case(grid, lambda e: e.groupby(FRAME).sum(), KEPT),
    "groupby-dataframe-observed": Case(
        grid, lambda e: e.groupby(FRAME).sum(observed=True), KEPT
    ),
    "groupby-dataarray": Case(
        grid, lambda e: e.groupby(xr.DataArray(SERIES)).sum(), KEPT
    ),
    "groupby-roll": Case(
        grid, lambda e: e.groupby(SERIES).roll(a=1), "groupby.map(no sparse path)"
    ),
    "groupby-use-fallback": Case(
        grid,
        lambda e: e.groupby(SERIES).sum(use_fallback=True),
        "groupby.sum(grouper without a sparse path)",
    ),
    "groupby-2d-grouper": Case(
        grid, lambda e: e.groupby(xr.DataArray(OVER_AB % 2, name="g")).sum(), KEPT
    ),
    "groupby-2d-grouper-transposed": Case(
        grid, lambda e: e.groupby((OVER_AB.T % 3).rename("g")).sum(), KEPT
    ),
    "groupby-2d-grouper-unnamed": Case(
        grid, lambda e: e.groupby((OVER_AB % 2).rename(None)).sum(), KEPT
    ),
    "data": Case(grid, lambda e: e.data, KEPT),
    "coeffs": Case(grid, lambda e: e.coeffs.sum(TERM_DIM), KEPT),
    "vars": Case(grid, lambda e: e.vars.max(TERM_DIM), KEPT),
    "variable-names": Case(grid, lambda e: sorted(e.variable_names), KEPT),
    "to-quadexpr": Case(grid, lambda e: e.to_quadexpr(), CONVERTED),
    "add-quadratic": Case(grid, lambda e: e + var(e, "y") * var(e, "y"), CONVERTED),
    "quadratic-sub": Case(grid, lambda e: var(e, "y") * var(e, "y") - e, CONVERTED),
    "simplify": Case(grid, lambda e: (e + 2 * var(e, "y")).simplify(), KEPT),
    "densify-terms": Case(grid, lambda e: (e + 0 * e).densify_terms(), KEPT),
    "reset-const": Case(grid, lambda e: (e + 1).where(COND).reset_const(), KEPT),
    "equals": Case(grid, lambda e: e.equals(e), KEPT),
    "expand-dims": Case(
        grid, lambda e: e.expand_dims(c=C), "expand_dims(no sparse path)"
    ),
    "assign": Case(grid, lambda e: e.assign(const=OVER_AB), ASSIGNMENT),
    "align": Case(grid, lambda e: linopy.align(e, OVER_A)[0], "align(no sparse path)"),
    "iter": Case(grid, lambda e: list(e), KEPT),
    "assign-coords": Case(grid, coords_reassigned, KEPT),
    "assign-coords-aux": Case(grid, with_key, KEPT),
    "assign-coords-aux-replace": Case(
        grid, lambda e: e.assign_coords(tag=("a", ["x", "y", "z"])), KEPT
    ),
    "assign-coords-scalar": Case(grid, lambda e: e.assign_coords(s=5), KEPT),
    "assign-coords-dim": Case(grid, lambda e: e.assign_coords(a=[7, 8, 9]), KEPT),
    "assign-coords-2d": Case(
        grid, with_2d_coord, "assign_coords(new dimensions or coordinates)"
    ),
    "groupby-aux-name": Case(grid, lambda e: with_key(e).groupby("g").sum(), KEPT),
    "groupby-aux-names": Case(
        grid, lambda e: with_key(e).groupby(["tag", "g"]).sum(), KEPT
    ),
    "groupby-aux-names-observed": Case(
        grid, lambda e: with_key(e).groupby(["tag", "g"]).sum(observed=True), KEPT
    ),
    "groupby-picked-rows": Case(
        grid,
        lambda e: (
            e.isel(a=AT_R)
            .assign_coords(g=("r", [0, 1, 0]), h=("r", ["u", "u", "v"]))
            .groupby(["g", "h"])
            .sum()
        ),
        KEPT,
    ),
    "loc": Case(grid, lambda e: e.loc[[0, 1]], KEPT),
    "cumsum": Case(grid, lambda e: e.cumsum("a"), KEPT),
    "rolling": Case(grid, lambda e: e.rolling(a=2).sum(), KEPT),
    "rolling-center": Case(grid, lambda e: e.rolling(a=3, center=True).sum(), KEPT),
    "rolling-absent": Case(grid, lambda e: e.where(COND).rolling(a=2).sum(), KEPT),
    "diff": Case(grid, lambda e: e.diff("a"), KEPT),
    "mul-variable": Case(grid, lambda e: e * var(e, "y"), CONVERTED),
    "pow": Case(single, lambda e: e**2, CONVERTED),
    "to-polars": Case(
        grid, lambda e: frame(pd.DataFrame(e.to_polars().to_dict())), KEPT
    ),
    "flat": Case(grid, lambda e: frame(e.flat), KEPT),
    "linear-terms": Case(
        grid, lambda e: frame(pd.DataFrame(dict(zip("vc", e.linear_terms())))), KEPT
    ),
    "has-terms": Case(grid, lambda e: e.where(COND).has_terms, KEPT),
    "isnull": Case(grid, lambda e: e.where(COND).isnull(), KEPT),
    "const": Case(grid, lambda e: (e + OVER_A).const, KEPT),
    "const-assign-new-dim": Case(grid, const_assigned(OVER_C), ASSIGNMENT),
    "coeffs-assign": Case(grid, coeffs_assigned, ASSIGN_COEFFS),
    "groupby-relation": Case(grid, lambda e: e.groupby(RELATION).sum(), KEPT),
    "groupby-relation-groups": Case(
        grid, lambda e: e.groupby(RELATION_GROUPS).sum(), KEPT
    ),
    "groupby-relation-empty": Case(
        grid, lambda e: e.groupby(RELATION_EMPTY).sum(), KEPT
    ),
}

ISEL_INDEXERS: dict[str, tuple[dict[str, Any], bool]] = {
    "none": ({}, False),
    "slice-step": ({"a": slice(None, None, -2)}, False),
    "scalar-negative": ({"b": -1}, True),
    "scalar-tagged": ({"a": 1}, False),
    "scalar-tagged-drop": ({"a": 1}, True),
    "scalars-drop": ({"a": np.int64(2), "b": 0}, True),
    "scalar-and-slice": ({"a": 0, "b": slice(1, None)}, False),
}
CASES |= {
    f"isel-{name}": Case(grid, picked(*args), KEPT)
    for name, args in ISEL_INDEXERS.items()
}

CONST_REJECTED: dict[str, tuple[Any, str]] = {
    "nan": (OVER_A.where(OVER_A != 2.0), "NaN found"),
    "nan-scalar": (np.nan, "NaN found"),
    "partial": (OVER_A.sel(a=[0, 1]), "does not cover"),
    "partial-off-grid": (SHIFTED_A, "does not cover"),
}


@contextmanager
def no_densify() -> Iterator[None]:
    """Fail on any conversion notice, densify or sparsify, inside the block."""
    with linopy.options as opts, warnings.catch_warnings():
        warnings.simplefilter("error", linopy.PerformanceWarning)
        opts.set_value(warn_on_densify=True)
        yield


@contextmanager
def sparsified() -> Iterator[None]:
    """Expect exactly one conversion notice inside the block, the sparsify one."""
    with linopy.options as opts, warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        opts.set_value(warn_on_densify=True)
        yield
    notices = [str(w.message) for w in rec if w.category is linopy.PerformanceWarning]
    assert notices == [f"Dense backing {SPARSIFIED}."]


def assert_same(res: Any, want: Any) -> None:
    if isinstance(res, QuadraticExpression):
        pd.testing.assert_frame_equal(res.flat, want.flat)
    elif isinstance(res, LinearExpression):
        assert_equivalent(res, want)
    elif isinstance(res, Constraint):
        assert_equivalent(res.lhs, want.lhs)
        xr.testing.assert_equal(res.sign, want.sign)
        xr.testing.assert_allclose(res.rhs, want.rhs)
    elif isinstance(res, pd.DataFrame):
        pd.testing.assert_frame_equal(res, want)
    elif isinstance(res, bool | list):
        assert res == want
    else:
        xr.testing.assert_allclose(res, want)


@pytest.mark.parametrize("case", list(CASES))
def test_operation(backend: Model, case: str) -> None:
    build, op, expected = CASES[case]
    want = op(build(Model(sparse=False)))
    expr = build(backend)
    assert expr.is_sparse == backend.sparse
    if not backend.sparse or expected in (KEPT, CONVERTED):
        with no_densify():
            res = op(expr)
    else:
        with pytest.warns(linopy.PerformanceWarning, match=re.escape(expected)) as rec:
            res = op(expr)
        notices = [w for w in rec if issubclass(w.category, linopy.PerformanceWarning)]
        assert len(notices) == 1
    assert_same(res, want)
    if backend.sparse and expected not in (ASSIGNMENT, ASSIGN_COEFFS):
        assert expr.is_sparse
    if expected == CONVERTED:
        assert isinstance(res, QuadraticExpression)
    if backend.sparse and expected in (KEPT, SPARSIFIED):
        if isinstance(res, LinearExpression):
            assert res.is_sparse
        elif isinstance(res, Constraint):
            assert res.lhs.is_sparse


def masked_constraint(m: Model) -> Constraint:
    return m.add_constraints(grid(m) >= OVER_A, name="c", mask=COND)


CONSTRAINT_OPS: dict[str, Callable[[Constraint], Constraint]] = {
    "sel": lambda c: c.sel(a=[0, 2]),
    "sel-scalar": lambda c: c.sel(a=1),
    "sel-full-indexer": lambda c: c.sel(a=[0, 1, 2], b=["q"]),
    "isel": lambda c: c.isel(a=slice(0, 2)),
    "isel-drop": lambda c: c.isel(b=0, drop=True),
    "getitem-dict": lambda c: c[{"a": [0, 1]}],
    "getitem-list": lambda c: c[[0, 2]],
    "loc": lambda c: c.loc[[0, 2], "q"],
    "shift": lambda c: c.shift(a=1),
    "roll": lambda c: c.roll(a=1),
    "reindex": lambda c: c.reindex(a=[0, 1, 5]),
    "rename": lambda c: c.rename(a="z"),
    "assign-coords": lambda c: c.assign_coords(a=[7, 8, 9]),
    "assign-aux-coord": lambda c: c.assign_coords(g=("a", [0, 1, 0])),
}


@pytest.mark.parametrize("op", list(CONSTRAINT_OPS))
def test_constraint_operation_keeps_sparse(op: str) -> None:
    want = CONSTRAINT_OPS[op](masked_constraint(Model(sparse=False)))
    con = masked_constraint(Model(sparse=True))
    with no_densify():
        res = CONSTRAINT_OPS[op](con)
    assert res.lhs.is_sparse
    assert_conequal(res, want)
    assert res.data.dtypes == want.data.dtypes


CONST_ASSIGNERS: dict[str, Callable[[LinearExpression, Any], Any]] = {
    "setter": lambda e, c: setattr(e, "const", c),
    "assign": lambda e, c: e.assign(const=c),
}


@pytest.mark.parametrize("assigner", list(CONST_ASSIGNERS))
@pytest.mark.parametrize("value", list(CONST_REJECTED))
def test_const_assign_rejects(backend: Model, value: str, assigner: str) -> None:
    const, match = CONST_REJECTED[value]
    expr = grid(backend)
    with no_densify(), pytest.raises(ValueError, match=match):
        CONST_ASSIGNERS[assigner](expr, const)
    assert expr.is_sparse == backend.sparse


@pytest.mark.parametrize("assigner", list(CONST_ASSIGNERS))
def test_const_assign_keeps_absent_cells_absent(backend: Model, assigner: str) -> None:
    expr = grid(backend).where(OVER_A != 2.0)
    want = grid(Model(sparse=False)).where(OVER_A != 2.0)
    res = CONST_ASSIGNERS[assigner](expr, 3 * expr.const) or expr
    want.const = 3 * want.const
    assert_equivalent(res, want)


IS_CONSTANT: dict[str, tuple[Callable[[Model], LinearExpression], bool]] = {
    "from_constant": (lambda m: LinearExpression.from_constant(m, OVER_A), True),
    "scalar_constant": (lambda m: LinearExpression.from_constant(m, 0), True),
    "terms_reduced_away": (lambda m: (single(m) * 0) @ OVER_A, True),
    "variable": (single, False),
    "variable_plus_constant": (lambda m: single(m) + 1, False),
    "zero_cells": (zero_size, False),
}


@pytest.mark.parametrize("case", list(IS_CONSTANT))
def test_is_constant(backend: Model, case: str) -> None:
    build, want = IS_CONSTANT[case]
    assert build(backend).is_constant is want


def test_nan_constant_operand_rejects(backend: Model) -> None:
    expr = grid(backend)
    with no_densify(), pytest.raises(ValueError, match="NaN found"):
        expr + CONST_REJECTED["nan"][0]
    assert expr.is_sparse == backend.sparse


NONFINITE_OPS: dict[str, Callable[[LinearExpression], LinearExpression]] = {
    "mul-inf": lambda e: e * OVER_A.where(OVER_A != 2.0, np.inf),
    "div-zero": lambda e: e / OVER_A.where(OVER_A != 2.0, 0.0),
    "add-inf-then-sub-inf": lambda e: (e + np.inf) - np.inf,
    "mul-inf-zero-coeff": lambda e: (0 * e + 1) * np.inf,
    "mul-array-inf-zero-coeff": lambda e: (
        (0 * e + 1) * OVER_A.where(OVER_A != 2.0, np.inf)
    ),
}


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("op", list(NONFINITE_OPS))
def test_nonfinite_constant_op_raises(backend: Model, op: str) -> None:
    expr = grid(backend)
    with no_densify(), pytest.raises(ValueError, match="produced NaN"):
        NONFINITE_OPS[op](expr)
    assert expr.is_sparse == backend.sparse


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_nonfinite_constant_op_keeps_absent_cell(backend: Model) -> None:
    expr = (grid(backend) + 1).where(COND)
    with no_densify():
        res = expr * np.inf
    assert res.is_sparse == backend.sparse
    absent = ~COND.broadcast_like(res.const)
    np.testing.assert_array_equal(res.const.isnull(), absent)
    np.testing.assert_array_equal(res.has_terms, ~absent)


REASON_SOURCES = [linopy.expressions, linopy.store, linopy.csr, linopy.constraints]
REASON = re.compile(
    r"""(?<!\w)f?(["'])((?:[a-z_.]+|\{[^{}]+\})\((?:[^"'{}\n]|\{[^{}]+\}|(?!\1)["'])+\))\1"""
)


def as_pattern(reason: str) -> re.Pattern[str]:
    return re.compile(".+".join(map(re.escape, re.split(r"\{[^{}]+\}", reason))))


def test_every_fallback_case_is_listed() -> None:
    sources = [inspect.getsource(module) for module in REASON_SOURCES]
    reasons = {m[2] for source in sources for m in REASON.finditer(source)}
    expected = {c.expected for c in CASES.values()}
    missing = [
        r for r in reasons if not any(as_pattern(r).fullmatch(e) for e in expected)
    ]
    assert len(reasons) > 30
    assert missing == []


@pytest.mark.parametrize("dim", ["zzz", ["a", "zzz"]])
def test_sum_over_missing_dim_raises_without_densifying(
    backend: Model, dim: str | list[str]
) -> None:
    expr = grid(backend)
    with no_densify(), pytest.raises(KeyError, match="zzz"):
        expr.sum(dim)
    assert expr.is_sparse == backend.sparse


def _squared(sparse: bool) -> LinearExpression | QuadraticExpression:
    x = Model(sparse=sparse).add_variables(coords=[A], name="x")
    return x * x


def test_quadratic_groupby_sum_is_dense_without_a_notice() -> None:
    group = pd.Series(SERIES)
    with no_densify():
        dense = _squared(False).groupby(group).sum()
        sparse = _squared(True).groupby(group).sum()

    assert isinstance(dense, QuadraticExpression)
    assert isinstance(sparse, QuadraticExpression)
    assert not sparse.is_sparse
    assert_quadequal(sparse, dense)

    labels = dense.data.vars.sel(_factor=0).values
    assert set(labels[0][labels[0] >= 0].tolist()) == {0, 2}
    assert set(labels[1][labels[1] >= 0].tolist()) == {1}


def constrained(e: LinearExpression) -> Model:
    e.model.add_constraints(e <= 1, name="c")
    return e.model


def with_objective(e: LinearExpression) -> Model:
    e.model.add_objective(e.sum())
    return e.model


def objective_variable_removed(e: LinearExpression) -> None:
    with_objective(e).remove_variables("y")


def indicator_added(e: LinearExpression) -> None:
    b = e.model.add_variables(coords=[A], binary=True, name="b")
    e.model.add_indicator_constraints(b, 1, e, "<=", 5, name="ind")


def piecewise_added(e: LinearExpression) -> None:
    z = e.model.add_variables(coords=[A], name="z")
    e.model.add_piecewise_formulation((1 * var(e, "y"), [0, 1, 2]), (1 * z, [0, 3, 4]))


QUIET_HELPERS: dict[str, Callable[[LinearExpression], Any]] = {
    "data-read": lambda e: e.data,
    "assert-linequal": lambda e: assert_linequal(e, e),
    "assert-model-equal": lambda e: assert_model_equal(
        with_objective(e), e.model.copy()
    ),
    "format-labels": lambda e: constrained(e).constraints.format_labels([0, 1]),
    "coefficientrange": lambda e: constrained(e).coefficientrange,
    "remove-variables": objective_variable_removed,
    "indicator-constraints": indicator_added,
    "piecewise": piecewise_added,
}


@pytest.mark.parametrize("helper", list(QUIET_HELPERS))
def test_helper_reads_sparse_model_without_a_notice(helper: str) -> None:
    expr = grid(Model(sparse=True))
    assert expr.is_sparse
    with no_densify():
        QUIET_HELPERS[helper](expr)


def test_indicator_lp_export_reads_sparse_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(sparse: bool) -> str:
        m = Model(sparse=sparse)
        x = m.add_variables(coords=[A, B], name="x")
        b = m.add_variables(coords=[A], binary=True, name="b")
        m.add_indicator_constraints(
            b, 1, (OVER_AB * x).sum("b"), "<=", OVER_A, name="ind"
        )
        m.add_objective(x.sum())
        fn = tmp_path / f"sparse-{sparse}.lp"
        m.to_file(fn)
        return fn.read_text()

    dense = write(sparse=False)
    monkeypatch.setattr(CSRStore, "to_dense", None)
    assert write(sparse=True) == dense


def rule_named_data(e: LinearExpression) -> LinearExpression:
    def data(m: Model, a: int) -> Any:
        e.vars
        return 1 * var(e, "y").at[a]

    return LinearExpression.from_rule(e.model, data, [A])


QUIET_OPS: dict[str, Callable[[LinearExpression], Any]] = {
    **QUIET_HELPERS,
    "fillna-expression": lambda e: e.fillna(2 * e),
    "rule-named-data": rule_named_data,
}

QUIET_SITES: dict[str, set[str]] = {
    "data-read": {"outside linopy"},
    "assert-linequal": {"linopy.testing._sort_by_vars_along_term"},
    "assert-model-equal": {"linopy.testing._sort_by_vars_along_term"},
    "format-labels": {"linopy.common.format_single_constraint"},
    "coefficientrange": {"linopy.constraints.Constraints.coefficientrange"},
    "remove-variables": {
        "linopy.model.Model.remove_variables",
        "linopy.objective.objwrap.<locals>._objwrap",
    },
    "indicator-constraints": set(),
    "piecewise": {"linopy.piecewise._build_links"},
    "fillna-expression": {"linopy.expressions.LinearExpression.fillna"},
    "rule-named-data": {"outside linopy"},
}


@pytest.mark.parametrize("op", list(QUIET_OPS))
def test_quiet_densify_notice_names_the_site(op: str) -> None:
    expr = grid(Model(sparse=True))
    with linopy.options as opts, warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        opts.set_value(warn_on_quiet_densify=True)
        QUIET_OPS[op](expr)
    prefix = "Sparse (CSR) backing densified quietly: "
    sites = {
        str(w.message).removeprefix(prefix).removesuffix(".")
        for w in record
        if str(w.message).startswith(prefix)
    }
    assert sites == QUIET_SITES[op]


def test_dense_linear_groupby_without_a_sparse_path_names_it() -> None:
    m = Model(sparse=True)
    x = m.add_variables(coords=[A, B], name="x")
    group = xr.DataArray([[0, 1], [1, 0], [0, 0]], coords=[A, B], name="g")
    with pytest.warns(
        linopy.PerformanceWarning,
        match=re.escape("groupby.sum(grouper without a sparse path)"),
    ):
        res = dense_linexpr(x).groupby(group).sum(use_fallback=True)
    assert not res.is_sparse


DIFFERENCES: dict[str, Callable[[LinearExpression], LinearExpression]] = {
    "coeffs": lambda e: e * 2,
    "const": lambda e: e + 1,
    "null-mask": lambda e: e.where(COND),
    "aux-coord": lambda e: e.drop_vars("tag"),
}


@pytest.mark.parametrize("diff", list(DIFFERENCES))
def test_assert_equivalent_detects_difference(backend: Model, diff: str) -> None:
    expr = grid(backend)
    with no_densify():
        other = DIFFERENCES[diff](expr)
        assert expr.is_sparse == other.is_sparse == backend.sparse
        with pytest.raises(AssertionError):
            assert_equivalent(expr, other)


def assign_coeffs(e: LinearExpression) -> None:
    e.coeffs = 2 * e.coeffs


def assign_vars(e: LinearExpression) -> None:
    e.vars = e.vars


def assign_const_off_grid(e: LinearExpression) -> None:
    e.const = OVER_C


@pytest.mark.parametrize("assign", [assign_coeffs, assign_vars, assign_const_off_grid])
def test_named_expression_keeps_name_through_assignment(
    backend: Model, assign: Callable[[LinearExpression], None]
) -> None:
    named = backend.add_expressions(grid(backend), name="named")
    assert isinstance(named, LinearExpression)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", linopy.PerformanceWarning)
        assert named.data.attrs["name"] == "named"
        assign(named)
    assert named.name == backend.expressions["named"].name == "named"


def positional_model() -> tuple[Model, LinearExpression]:
    m = Model(sparse=False)
    x = m.add_variables(coords=[A], name="x")
    y = m.add_variables(coords=[A], name="y")
    return m, 2 * dense_linexpr(x) + dense_linexpr(y) - dense_linexpr(x)


ROWS = {"all": [True, True, True], "masked": [True, False, True]}


@pytest.mark.parametrize("rows", list(ROWS))
def test_positional_csr_agrees(rows: str) -> None:
    m, expr = positional_model()
    active = np.array(ROWS[rows])
    label_index = m.variables.label_index
    dense = expr._store.positional_csr(label_index, active, "c")
    sparse_store = expr._store.to_sparse()
    assert isinstance(sparse_store, CSRStore)
    canonical = sparse_store.canonical()
    sparse = canonical.positional_csr(label_index, active, "c")
    assert dense.shape == sparse.shape == (active.sum(), 6)
    assert (dense != sparse).nnz == 0
    assert expr._store.nnz(active) == 3 * active.sum()
    assert canonical.nnz(active) >= sparse.nnz


@pytest.mark.parametrize("rows", list(ROWS))
def test_sparse_positional_csr_cached_while_held(rows: str) -> None:
    m, expr = positional_model()
    sparse_store = expr._store.to_sparse()
    assert isinstance(sparse_store, CSRStore)
    store = sparse_store.canonical()
    active = np.array(ROWS[rows])
    first = store.positional_csr(m.variables.label_index, active, "c")
    again = store.positional_csr(m.variables.label_index, active, "c")
    assert all(
        a is b
        for a, b in zip(
            (first.data, first.indices, first.indptr),
            (again.data, again.indices, again.indptr),
        )
    )
    other_rows = store.positional_csr(m.variables.label_index, ~active, "c")
    assert other_rows.indices is not first.indices
    m.add_variables(name="z")
    rebuilt = store.positional_csr(m.variables.label_index, active, "c")
    assert rebuilt.indices is not first.indices
    np.testing.assert_array_equal(rebuilt.indices, first.indices)


@pytest.mark.parametrize(
    "labels",
    [
        pd.Index(["x", "y"], name="a"),
        pd.date_range("2020-01-01", periods=2, tz="Europe/Berlin", name="a"),
        PAIRS,
    ],
    ids=["str", "tz-aware", "tuple"],
)
def test_isel_scalar_label_matches_dense(labels: pd.Index) -> None:
    picked = [
        (1 * Model(sparse=sparse).add_variables(coords=[labels], name="x"))
        .isel(a=1)
        .coords["a"]
        for sparse in (False, True)
    ]
    assert picked[0].dtype == picked[1].dtype
    assert picked[0].item() == picked[1].item()


VARIABLE_OPS: dict[str, Callable[[Variable], LinearExpression]] = {
    "mul-int": lambda x: 2 * x,
    "neg": lambda x: -x,
    "mul-array": lambda x: x * OVER_AB,
    "mul-array-subset": lambda x: x * OVER_B,
    "mul-array-new-dim": lambda x: x * OVER_C,
    "mul-bool": lambda x: x * COND,
    "sum-leading": lambda x: (x * OVER_C).sum("a"),
    "sum-middle": lambda x: (x * OVER_C).sum("b"),
    "sum-ragged": lambda x: (x * OVER_C).where(COND).sum(["c", "a"]),
    "rolling": lambda x: x.rolling(a=2).sum(),
    "cumsum": lambda x: x.cumsum("a"),
}


@pytest.mark.parametrize("masked", [False, True], ids=["full", "masked"])
@pytest.mark.parametrize("op", list(VARIABLE_OPS))
def test_variable_op_matches_dense(op: str, masked: bool) -> None:
    def build(sparse: bool) -> LinearExpression:
        mask = COND if masked else None
        x = Model(sparse=sparse).add_variables(coords=[A, B], name="x", mask=mask)
        return VARIABLE_OPS[op](x)

    with no_densify():
        res = build(sparse=True)
    assert res.is_sparse
    assert_equivalent(res, build(sparse=False))
