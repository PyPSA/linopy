"""Expression arithmetic benchmark: stress-tests +, *, sum, broadcasting."""

from __future__ import annotations

import numpy as np
import xarray as xr

import linopy
from benchmarks.registry import BenchSpec, new_model, register

SIZES = (10, 250)


def build_expression_arithmetic(n: int) -> linopy.Model:
    """Build a model that exercises expression arithmetic heavily."""
    m = new_model()

    # Variables on different dimensions to trigger broadcasting
    x = m.add_variables(coords=[range(n), range(n)], dims=["i", "j"], name="x")
    y = m.add_variables(coords=[range(n)], dims=["i"], name="y")
    z = m.add_variables(coords=[range(n)], dims=["j"], name="z")

    # Expression arithmetic: broadcasting y (dim i) and z (dim j) against x (dim i,j)
    coeffs = xr.DataArray(
        np.linspace(-1, 1, n * n).reshape(n, n),
        dims=["i", "j"],
        coords={"i": range(n), "j": range(n)},
    )
    expr1 = x * coeffs + y - z
    expr2 = 2 * x - 3 * y + z
    combined = expr1 + expr2

    m.add_constraints(combined <= 100, name="combined")
    m.add_constraints(expr1.sum("j") >= -10, name="row_sum")
    m.add_objective(combined.sum())
    return m


SPEC = register(
    BenchSpec(
        name="expression_arithmetic",
        build=build_expression_arithmetic,
        sweep=SIZES,
    )
)
