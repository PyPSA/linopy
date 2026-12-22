import numpy as np
import polars as pl
import pyoframe as pf


def _set(name: str, n: int) -> pl.DataFrame:
    return pl.DataFrame({name: range(n)})


def build_basic(d: dict) -> tuple:
    m = pf.Model("highs")
    n = d["n"]
    m.x = pf.Variable(_set("i", n), _set("j", n))
    m.y = pf.Variable(_set("i", n), _set("j", n))
    rhs = pf.Param(pl.DataFrame({"i": range(n), "rhs": d["rhs"]}))
    m.c1 = m.x - m.y >= rhs.over("j")
    m.c2 = m.x + m.y >= 0
    m.minimize = 2 * m.x.sum() + m.y.sum()
    return m, [m.x, m.y]


def build_knapsack(d: dict) -> tuple:
    m = pf.Model("highs")
    n = d["n"]
    m.x = pf.Variable(_set("i", n), lb=0, ub=1)
    weight = pf.Param(pl.DataFrame({"i": range(n), "weight": d["weight"]}))
    value = pf.Param(pl.DataFrame({"i": range(n), "value": d["value"]}))
    m.capacity = (weight * m.x).sum() <= d["capacity"]
    m.maximize = (value * m.x).sum()
    return m, [m.x]


def _grid(name: str, values: np.ndarray) -> pl.DataFrame:
    rows, cols = values.shape
    return pl.DataFrame(
        {
            name: np.repeat(np.arange(rows), cols),
            "snapshot": np.tile(np.arange(cols), rows),
            "value": values.ravel(),
        }
    )


def build_dispatch(d: dict) -> tuple:
    m = pf.Model("highs")
    T = d["T"]
    snapshot = _set("snapshot", T)
    pmax = pf.Param(_grid("gen", d["pmax"]))
    m.p = pf.Variable(_set("gen", d["G"]), snapshot, lb=0, ub=pmax)
    m.f = pf.Variable(_set("line", d["L"]), snapshot, lb=-20, ub=20)
    m.c = pf.Variable(_set("storage", d["S"]), snapshot, lb=0, ub=10)
    m.dis = pf.Variable(_set("storage", d["S"]), snapshot, lb=0, ub=10)
    m.e = pf.Variable(_set("storage", d["S"]), snapshot, lb=0, ub=60)

    gen_bus = pl.DataFrame({"gen": range(d["G"]), "bus": d["gen_bus"]})
    line_to = pl.DataFrame({"line": range(d["L"]), "bus": d["line_to"]})
    line_from = pl.DataFrame({"line": range(d["L"]), "bus": d["line_from"]})
    storage_bus = pl.DataFrame({"storage": range(d["S"]), "bus": d["storage_bus"]})
    load = pf.Param(_grid("bus", d["load"]))

    m.balance = (
        m.p.map(gen_bus)
        + m.f.map(line_to)
        - m.f.map(line_from)
        + (m.dis - m.c).map(storage_bus)
        == load
    )
    m.soc = (
        m.e.next("snapshot", wrap_around=True)
        == m.e
        + 0.9 * m.c.next("snapshot", wrap_around=True)
        - m.dis.next("snapshot", wrap_around=True) / 0.9
    )
    cost = pf.Param(pl.DataFrame({"gen": range(d["G"]), "cost": d["cost"]}))
    m.minimize = (cost * m.p).sum()
    return m, [m.p, m.f, m.c, m.dis, m.e]


def solve(handle: tuple, log_file: str) -> float:
    m, variables = handle
    m.params.log_to_console = False
    m.params.log_file = log_file
    m.optimize()
    for v in variables:
        v.solution
    return m.objective.value
