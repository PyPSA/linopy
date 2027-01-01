import pyomo.environ as pyo
from pyomo.contrib.appsi.solvers import Highs


def build_basic(d: dict) -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()
    n, rhs = d["n"], d["rhs"].tolist()
    m.i = pyo.RangeSet(0, n - 1)
    m.j = pyo.RangeSet(0, n - 1)
    m.x = pyo.Var(m.i, m.j)
    m.y = pyo.Var(m.i, m.j)
    m.c1 = pyo.Constraint(
        m.i, m.j, rule=lambda m, i, j: m.x[i, j] - m.y[i, j] >= rhs[i]
    )
    m.c2 = pyo.Constraint(m.i, m.j, rule=lambda m, i, j: m.x[i, j] + m.y[i, j] >= 0)
    m.obj = pyo.Objective(expr=sum(2 * m.x[i, j] + m.y[i, j] for i in m.i for j in m.j))
    return m


def build_knapsack(d: dict) -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()
    weight, value = d["weight"].tolist(), d["value"].tolist()
    m.i = pyo.RangeSet(0, d["n"] - 1)
    m.x = pyo.Var(m.i, bounds=(0, 1))
    m.capacity = pyo.Constraint(
        expr=sum(weight[i] * m.x[i] for i in m.i) <= d["capacity"]
    )
    m.obj = pyo.Objective(expr=sum(value[i] * m.x[i] for i in m.i), sense=pyo.maximize)
    return m


def build_dispatch(d: dict) -> pyo.ConcreteModel:
    m = pyo.ConcreteModel()
    T = d["T"]
    pmax, cost, load = d["pmax"].tolist(), d["cost"].tolist(), d["load"].tolist()
    gens_at = {b: [] for b in range(d["B"])}
    for g, b in enumerate(d["gen_bus"].tolist()):
        gens_at[b].append(g)
    lines_to = {b: [] for b in range(d["B"])}
    lines_from = {b: [] for b in range(d["B"])}
    for l, (fr, to) in enumerate(zip(d["line_from"].tolist(), d["line_to"].tolist())):
        lines_from[fr].append(l)
        lines_to[to].append(l)
    storage_at = {b: [] for b in range(d["B"])}
    for s, b in enumerate(d["storage_bus"].tolist()):
        storage_at[b].append(s)

    m.t = pyo.RangeSet(0, T - 1)
    m.gen = pyo.RangeSet(0, d["G"] - 1)
    m.line = pyo.RangeSet(0, d["L"] - 1)
    m.storage = pyo.RangeSet(0, d["S"] - 1)
    m.bus = pyo.RangeSet(0, d["B"] - 1)

    m.p = pyo.Var(m.gen, m.t, bounds=lambda m, g, t: (0, pmax[g][t]))
    m.f = pyo.Var(m.line, m.t, bounds=(-20, 20))
    m.c = pyo.Var(m.storage, m.t, bounds=(0, 10))
    m.dis = pyo.Var(m.storage, m.t, bounds=(0, 10))
    m.e = pyo.Var(m.storage, m.t, bounds=(0, 60))

    def balance(m, b, t):
        return (
            sum(m.p[g, t] for g in gens_at[b])
            + sum(m.f[l, t] for l in lines_to[b])
            - sum(m.f[l, t] for l in lines_from[b])
            + sum(m.dis[s, t] - m.c[s, t] for s in storage_at[b])
            == load[b][t]
        )

    def soc(m, s, t):
        return (
            m.e[s, t] - m.e[s, (t - 1) % T] - 0.9 * m.c[s, t] + m.dis[s, t] / 0.9 == 0
        )

    m.balance = pyo.Constraint(m.bus, m.t, rule=balance)
    m.soc = pyo.Constraint(m.storage, m.t, rule=soc)
    m.obj = pyo.Objective(expr=sum(cost[g] * m.p[g, t] for g in m.gen for t in m.t))
    return m


def solve(m: pyo.ConcreteModel, log_file: str) -> float:
    opt = Highs()
    opt.highs_options = {"log_to_console": False, "log_file": log_file}
    opt.solve(m)
    for v in m.component_data_objects(pyo.Var):
        v.value
    return pyo.value(m.obj)
