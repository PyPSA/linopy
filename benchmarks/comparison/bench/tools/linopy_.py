from typing import Any

import pandas as pd
import xarray as xr

import linopy

OPTIONS: dict[str, Any] = {"model": {"sparse": True}, "io_api": "direct"}


def _model() -> linopy.Model:
    return linopy.Model(**OPTIONS["model"])


def _index(n: int, name: str) -> pd.RangeIndex:
    return pd.RangeIndex(n, name=name)


def build_basic(d: dict) -> linopy.Model:
    m = _model()
    i, j = _index(d["n"], "i"), _index(d["n"], "j")
    x = m.add_variables(coords=[i, j], name="x")
    y = m.add_variables(coords=[i, j], name="y")
    m.add_constraints(x - y >= xr.DataArray(d["rhs"], coords=[i]), name="c1")
    m.add_constraints(x + y >= 0, name="c2")
    m.add_objective(2 * x.sum() + y.sum())
    return m


def build_knapsack(d: dict) -> linopy.Model:
    m = _model()
    i = _index(d["n"], "i")
    x = m.add_variables(lower=0, upper=1, coords=[i], name="x")
    weight = xr.DataArray(d["weight"], coords=[i])
    value = xr.DataArray(d["value"], coords=[i])
    m.add_constraints((weight * x).sum() <= d["capacity"], name="capacity")
    m.add_objective((value * x).sum(), sense="max")
    return m


def build_dispatch(d: dict) -> linopy.Model:
    m = _model()
    snapshot = _index(d["T"], "snapshot")
    gen, line = _index(d["G"], "gen"), _index(d["L"], "line")
    storage, bus = _index(d["S"], "storage"), _index(d["B"], "bus")

    pmax = xr.DataArray(d["pmax"], coords=[gen, snapshot])
    p = m.add_variables(lower=0, upper=pmax, name="p")
    f = m.add_variables(lower=-20, upper=20, coords=[line, snapshot], name="f")
    c = m.add_variables(lower=0, upper=10, coords=[storage, snapshot], name="charge")
    dis = m.add_variables(
        lower=0, upper=10, coords=[storage, snapshot], name="discharge"
    )
    e = m.add_variables(lower=0, upper=60, coords=[storage, snapshot], name="soc")

    gen_bus = xr.DataArray(d["gen_bus"], coords=[gen], name="bus")
    line_to = xr.DataArray(d["line_to"], coords=[line], name="bus")
    line_from = xr.DataArray(d["line_from"], coords=[line], name="bus")
    storage_bus = xr.DataArray(d["storage_bus"], coords=[storage], name="bus")

    balance = (
        p.groupby(gen_bus).sum()
        + f.groupby(line_to).sum()
        - f.groupby(line_from).sum()
        + (dis - c).groupby(storage_bus).sum()
    )
    m.add_constraints(
        balance == xr.DataArray(d["load"], coords=[bus, snapshot]), name="balance"
    )
    m.add_constraints(e - e.roll(snapshot=1) - 0.9 * c + dis / 0.9 == 0, name="soc")
    m.add_objective((xr.DataArray(d["cost"], coords=[gen]) * p).sum())
    return m


def build_hub(d: dict) -> linopy.Model:
    m = _model()
    snapshot, gen = _index(d["T"], "snapshot"), _index(d["G"], "gen")
    p = m.add_variables(lower=0, upper=10, coords=[gen, snapshot], name="p")
    gen_bus = xr.DataArray(d["gen_bus"], coords=[gen], name="bus")
    m.add_constraints(p.groupby(gen_bus).sum() == d["load"], name="balance")
    m.add_objective((xr.DataArray(d["cost"], coords=[gen]) * p).sum())
    return m


def solve(m: linopy.Model, log_file: str) -> float:
    m.solve("highs", io_api=OPTIONS["io_api"], log_fn=log_file, log_to_console=False)
    return float(m.objective.value)
