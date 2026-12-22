import pyoptinterface as poi
from pyoptinterface import highs

highs.autoload_library()

INF = float("inf")


def build_basic(d: dict) -> tuple:
    m = highs.Model()
    n, rhs = d["n"], d["rhs"].tolist()
    x = m.add_variables(range(n), range(n), lb=-INF, ub=INF)
    y = m.add_variables(range(n), range(n), lb=-INF, ub=INF)
    for i in range(n):
        for j in range(n):
            m.add_linear_constraint(x[i, j] - y[i, j], poi.Geq, rhs[i])
            m.add_linear_constraint(x[i, j] + y[i, j], poi.Geq, 0.0)
    m.set_objective(
        2 * poi.quicksum(x.values()) + poi.quicksum(y.values()),
        poi.ObjectiveSense.Minimize,
    )
    return m, [x, y]


def build_knapsack(d: dict) -> tuple:
    m = highs.Model()
    n = d["n"]
    weight, value = d["weight"].tolist(), d["value"].tolist()
    x = m.add_variables(range(n), lb=0, ub=1)
    m.add_linear_constraint(
        poi.quicksum(weight[i] * x[i] for i in range(n)), poi.Leq, d["capacity"]
    )
    m.set_objective(
        poi.quicksum(value[i] * x[i] for i in range(n)), poi.ObjectiveSense.Maximize
    )
    return m, [x]


def build_dispatch(d: dict) -> tuple:
    m = highs.Model()
    T, B, G, L, S = d["T"], d["B"], d["G"], d["L"], d["S"]
    pmax, cost, load = d["pmax"].tolist(), d["cost"].tolist(), d["load"].tolist()
    gen_bus, storage_bus = d["gen_bus"].tolist(), d["storage_bus"].tolist()
    line_from, line_to = d["line_from"].tolist(), d["line_to"].tolist()

    p = poi.make_tupledict(
        range(G), range(T), rule=lambda g, t: m.add_variable(lb=0, ub=pmax[g][t])
    )
    f = m.add_variables(range(L), range(T), lb=-20, ub=20)
    c = m.add_variables(range(S), range(T), lb=0, ub=10)
    dis = m.add_variables(range(S), range(T), lb=0, ub=10)
    e = m.add_variables(range(S), range(T), lb=0, ub=60)

    for t in range(T):
        balance = [poi.ExprBuilder() for _ in range(B)]
        for g in range(G):
            balance[gen_bus[g]] += p[g, t]
        for l in range(L):
            balance[line_to[l]] += f[l, t]
            balance[line_from[l]] -= f[l, t]
        for s in range(S):
            balance[storage_bus[s]] += dis[s, t] - c[s, t]
        for b in range(B):
            m.add_linear_constraint(balance[b], poi.Eq, load[b][t])
        for s in range(S):
            m.add_linear_constraint(
                e[s, t] - e[s, (t - 1) % T] - 0.9 * c[s, t] + dis[s, t] / 0.9,
                poi.Eq,
                0.0,
            )
    m.set_objective(
        poi.quicksum(cost[g] * p[g, t] for g in range(G) for t in range(T)),
        poi.ObjectiveSense.Minimize,
    )
    return m, [p, f, c, dis, e]


def solve(handle: tuple, log_file: str) -> float:
    m, variables = handle
    m.set_raw_parameter("log_to_console", False)
    m.set_raw_parameter("log_file", log_file)
    m.optimize()
    for v in variables:
        [m.get_value(x) for x in v.values()]
    return m.get_model_attribute(poi.ModelAttribute.ObjectiveValue)
