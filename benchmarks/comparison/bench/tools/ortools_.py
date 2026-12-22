from ortools.math_opt.python import mathopt

SOLVER_TIME: list[float] = []


def build_basic(d: dict) -> tuple:
    m = mathopt.Model()
    n, rhs = d["n"], d["rhs"].tolist()
    x = [[m.add_variable() for _ in range(n)] for _ in range(n)]
    y = [[m.add_variable() for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            m.add_linear_constraint(x[i][j] - y[i][j] >= rhs[i])
            m.add_linear_constraint(x[i][j] + y[i][j] >= 0)
    m.minimize(
        2 * mathopt.fast_sum(v for row in x for v in row)
        + mathopt.fast_sum(v for row in y for v in row)
    )
    return m


def build_knapsack(d: dict) -> tuple:
    m = mathopt.Model()
    n = d["n"]
    weight, value = d["weight"].tolist(), d["value"].tolist()
    x = [m.add_variable(lb=0, ub=1) for _ in range(n)]
    m.add_linear_constraint(
        mathopt.fast_sum(weight[i] * x[i] for i in range(n)) <= d["capacity"]
    )
    m.maximize(mathopt.fast_sum(value[i] * x[i] for i in range(n)))
    return m


def build_dispatch(d: dict) -> tuple:
    m = mathopt.Model()
    T, B, G, L, S = d["T"], d["B"], d["G"], d["L"], d["S"]
    pmax, cost, load = d["pmax"].tolist(), d["cost"].tolist(), d["load"].tolist()
    gen_bus, storage_bus = d["gen_bus"].tolist(), d["storage_bus"].tolist()
    line_from, line_to = d["line_from"].tolist(), d["line_to"].tolist()

    p = [[m.add_variable(lb=0, ub=pmax[g][t]) for t in range(T)] for g in range(G)]
    f = [[m.add_variable(lb=-20, ub=20) for _ in range(T)] for _ in range(L)]
    c = [[m.add_variable(lb=0, ub=10) for _ in range(T)] for _ in range(S)]
    dis = [[m.add_variable(lb=0, ub=10) for _ in range(T)] for _ in range(S)]
    e = [[m.add_variable(lb=0, ub=60) for _ in range(T)] for _ in range(S)]

    for t in range(T):
        balance = [[] for _ in range(B)]
        for g in range(G):
            balance[gen_bus[g]].append(p[g][t])
        for l in range(L):
            balance[line_to[l]].append(f[l][t])
            balance[line_from[l]].append(-f[l][t])
        for s in range(S):
            balance[storage_bus[s]].append(dis[s][t] - c[s][t])
        for b in range(B):
            m.add_linear_constraint(mathopt.fast_sum(balance[b]) == load[b][t])
        for s in range(S):
            m.add_linear_constraint(
                e[s][t] - e[s][(t - 1) % T] - 0.9 * c[s][t] + dis[s][t] / 0.9 == 0
            )
    m.minimize(mathopt.fast_sum(cost[g] * p[g][t] for g in range(G) for t in range(T)))
    return m


def solve(m: mathopt.Model, log_file: str) -> float:
    params = mathopt.SolveParameters(enable_output=True)
    params.highs.string_options["log_file"] = log_file
    params.highs.bool_options["log_to_console"] = False
    result = mathopt.solve(m, mathopt.SolverType.HIGHS, params=params)
    SOLVER_TIME.append(result.solve_stats.solve_time.total_seconds())
    result.variable_values()
    return result.objective_value()
