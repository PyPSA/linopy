from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from linopy import Model, options
from linopy.constraints import Constraint
from linopy.expressions import LinearExpression
from linopy.variables import Variable

m = Model()

lower = pd.Series(0, range(10))
upper = pd.DataFrame(np.arange(10, 110).reshape(10, 10), range(10), range(10))
types = pd.Index(list("abcdefgh"), name="types")

u = m.add_variables(0, upper, name="u")
v = m.add_variables(lower, upper, name="v")
x = m.add_variables(lower, 10, coords=[lower.index], name="x")
y = m.add_variables(0, 10, name="y")
z = m.add_variables(name="z", binary=True)
a = m.add_variables(coords=[lower.index], name="a", binary=True)
b = m.add_variables(coords=[lower.index], name="b", integer=True)
c_mask = xr.DataArray(False, coords=upper.axes)
c_mask[:, 5:] = True
c = m.add_variables(lower, upper, name="c", mask=c_mask)
d = m.add_variables(0, 10, coords=[types], name="d")

# new behavior in v0.2, variable with dimension name and other
# coordinates are added without a warning
e = m.add_variables(0, upper[5:], name="e")

f_mask = np.full_like(upper[:5], True, dtype=bool)
f_mask[:3] = False
f = m.add_variables(0, upper[5:], name="f", mask=f_mask)


levels = pd.MultiIndex.from_product([list("asdfhjkg"), list("asdfghj")])
g = m.add_variables(coords=[pd.RangeIndex(len(levels), name="multi")], name="g")
g = g.assign_coords(
    level_0=("multi", levels.get_level_values(0)),
    level_1=("multi", levels.get_level_values(1)),
)

# create linear expression for each variable
lu = 1 * u
lv = 1 * v
lx = 1 * x
ly = 1 * y
lz = 1 * z
la = 1 * a
lb = 1 * b
lc = 1 * c
ld = 1 * d
lav = 1 * a + 1 * v
luc = 1 * v + 10
lq = x * x
lq2 = x * x + 1 * x
lq3 = x * x + 1 * x + 1 + 1 * y + 1 * z
lg = 1 * g

# create anonymous constraint for linear expression
cu_ = lu >= 0
cv_ = lv >= 0
cx_ = lx >= 0
cy_ = ly >= 0
cz_ = lz >= 0
ca_ = la >= 0
cb_ = lb >= 0
cc_ = lc >= 0
cd_ = ld >= 0
cav_ = lav >= 0
cuc_ = luc >= 0
cg_ = lg >= 0

# add constraint for each variable
cu = m.add_constraints(cu_, name="cu")
cv = m.add_constraints(cv_, name="cv")
cx = m.add_constraints(cx_, name="cx")
cy = m.add_constraints(cy_, name="cy")
cz = m.add_constraints(cz_, name="cz")
ca = m.add_constraints(ca_, name="ca")
cb = m.add_constraints(cb_, name="cb")
cc = m.add_constraints(cc_, name="cc")
cd = m.add_constraints(cd_, name="cd")
cav = m.add_constraints(cav_, name="cav")
cuc = m.add_constraints(cuc_, name="cuc")
cu_masked = m.add_constraints(cu_, name="cu_masked", mask=xr.full_like(u.labels, False))
cg = m.add_constraints(cg_, name="cg")

variables = [u, v, x, y, z, a, b, c, d, e, f, g]
expressions = [lu, lv, lx, ly, lz, la, lb, lc, ld, lav, luc, lq, lq2, lq3, lg]
anonymous_constraints = [cu_, cv_, cx_, cy_, cz_, ca_, cb_, cc_, cd_, cav_, cuc_, cg_]
constraints = [cu, cv, cx, cy, cz, ca, cb, cc, cd, cav, cuc, cu_masked, cg]


@pytest.mark.parametrize("var", variables)
def test_variable_repr(var: Variable) -> None:
    repr(var)


@pytest.mark.parametrize("var", variables)
def test_scalar_variable_repr(var: Variable) -> None:
    coord = tuple(var.indexes[c][0] for c in var.dims)
    repr(var.at[coord])


@pytest.mark.parametrize("var", variables)
def test_single_variable_repr(var: Variable) -> None:
    coord = tuple(var.indexes[c][0] for c in var.dims)
    repr(var.loc[coord])


@pytest.mark.parametrize("expr", expressions)
def test_linear_expression_repr(expr: LinearExpression) -> None:
    repr(expr)


def test_linear_expression_long() -> None:
    repr(x.sum())


@pytest.mark.parametrize("var", variables)
def test_scalar_linear_expression_repr(var: Variable) -> None:
    coord = tuple(var.indexes[c][0] for c in var.dims)
    repr(1 * var.at[coord])


@pytest.mark.parametrize("var", variables)
def test_single_linear_repr(var: Variable) -> None:
    coord = tuple(var.indexes[c][0] for c in var.dims)
    repr(1 * var.loc[coord])


@pytest.mark.parametrize("var", variables)
def test_single_array_linear_repr(var: Variable) -> None:
    coord = {c: [var.indexes[c][0]] for c in var.dims}
    repr(1 * var.sel(coord))


@pytest.mark.parametrize("con", anonymous_constraints)
def test_anonymous_constraint_repr(con: Constraint) -> None:
    repr(con)


def test_scalar_constraint_repr() -> None:
    repr(u.at[0, 0] >= 0)


@pytest.mark.parametrize("var", variables)
def test_single_constraint_repr(var: Variable) -> None:
    coord = tuple(var.indexes[c][0] for c in var.dims)
    repr(var.loc[coord] == 0)
    repr(1 * var.loc[coord] - var.loc[coord] == 0)


@pytest.mark.parametrize("var", variables)
def test_single_array_constraint_repr(var: Variable) -> None:
    coord = {c: [var.indexes[c][0]] for c in var.dims}
    repr(var.sel(coord) == 0)
    repr(1 * var.sel(coord) - var.sel(coord) == 0)


@pytest.mark.parametrize("con", constraints)
def test_constraint_repr(con: Constraint) -> None:
    repr(con)


def test_empty_repr() -> None:
    repr(u.loc[[]])
    repr(lu.sel(dim_0=[]))
    repr(lu.sel(dim_0=[]) >= 0)


@pytest.mark.parametrize("obj", [v, lv, cv_, cv])
def test_print_options(obj: Variable | LinearExpression | Constraint) -> None:
    default_repr = repr(obj)
    with options as opts:
        opts.set_value(display_max_rows=20)
        longer_repr = repr(obj)
    assert len(default_repr) < len(longer_repr)

    obj.print(display_max_rows=20)


def test_truncated_expression_repr_prints_constant_once() -> None:
    expr = (np.arange(1, 11) * x).sum() + 5
    assert repr(expr).splitlines()[-1] == (
        "+1 x[0] + 2 x[1] + 3 x[2] ... +8 x[7] + 9 x[8] + 10 x[9] + 5"
    )


def test_truncated_quadratic_expression_repr_shows_last_terms() -> None:
    expr = (np.arange(1, 11) * x * a).sum()
    assert repr(expr).splitlines()[-1] == (
        "+1 x[0] a[0] + 2 x[1] a[1] + 3 x[2] a[2] ... "
        "+8 x[7] a[7] + 9 x[8] a[8] + 10 x[9] a[9]"
    )


def test_format_labels() -> None:
    assert m.variables.format_labels([1, 2, 3])
    assert m.constraints.format_labels([1, 2, 3])
    assert m.constraints.format_labels([1, 2, 3], display_max_terms=10)


def test_label_position_too_high() -> None:
    with pytest.raises(ValueError):
        m.variables.format_labels([1000])


def test_model_repr_empty() -> None:
    repr(Model())


def test_repr_with_transposed_dataset_dim_order() -> None:
    """
    The dataset dim order may deviate from the array layout, e.g. when the
    coordinate of a trailing dimension was inserted first.
    """
    dims = ("dim_1", "dim_0", "_term")
    labels = np.tile(x.labels.values, (2, 1))[..., None]
    ds = xr.Dataset(
        {
            "coeffs": (dims, np.ones(labels.shape, dtype=int)),
            "vars": (dims, labels),
            "const": (dims[:2], np.zeros(labels.shape[:2])),
        },
        coords={"dim_0": lower.index, "dim_1": pd.Index([10, 20], name="dim_1")},
    )
    expr = LinearExpression(ds, m)

    assert tuple(expr.data.sizes) != expr.vars.dims
    assert expr.coord_sizes == {"dim_1": 2, "dim_0": 10}
    assert repr(expr).startswith("LinearExpression [dim_1: 2, dim_0: 10]:")
    repr(expr >= 0)


def test_repr_shows_annotating_aux_coord_next_to_index() -> None:
    # vectorised selection leaves a non-unique ``week`` aux coord along ``day``
    m = Model()
    x = m.add_variables(name="x", coords={"day": range(14)})
    peak = m.add_variables(name="peak", coords={"week": ["week1", "week2"]})
    day_to_week = xr.DataArray(
        ["week1" if i <= 6 else "week2" for i in range(14)],
        coords={"day": range(14)},
    )
    peak_of_day = peak.sel(week=day_to_week, drop=True)
    assert "week" in peak_of_day.coords

    con = m.add_constraints(x <= peak_of_day, name="c")
    for obj in (peak_of_day, x - peak_of_day, con):
        lines = repr(obj).splitlines()
        assert "day (aux: week): 14" in lines[0]
        assert lines[2].startswith("[0 (week1)]:")
        assert lines[-1].startswith("[13 (week2)]:")
    assert "x[13]" in repr(con).splitlines()[-1]
    assert "peak[week2]" in repr(con).splitlines()[-1]


def test_repr_shows_annotating_aux_coord_beside_other_dims() -> None:
    m = Model()
    x = m.add_variables(
        name="x", coords={"day": range(2), "node": ["n1", "n2"]}
    ).assign_coords(week=("day", ["w1", "w1"]))
    lines = repr(x).splitlines()
    assert lines[0] == "Variable (day (aux: week): 2, node: 2)"
    assert lines[2].startswith("[0 (w1), n1]: x[0, n1]")


def test_repr_term_labels_ignore_non_unique_aux_coord() -> None:
    m = Model()
    x = m.add_variables(name="x", coords={"day": range(4)})
    x.data.coords["week"] = ("day", ["w1", "w1", "w2", "w2"])
    con = m.add_constraints(x.sum() >= 0, name="c")
    assert "x[3]" in repr(con)
    assert "x[w2]" not in repr(con)
