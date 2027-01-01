import pulp


def build_basic(d: dict) -> pulp.LpProblem:
    prob = pulp.LpProblem("basic", pulp.LpMinimize)
    n, rhs = d["n"], d["rhs"].tolist()
    x = prob.add_variable_dicts("x", (range(n), range(n)))
    y = prob.add_variable_dicts("y", (range(n), range(n)))
    prob += pulp.lpSum(2 * x[i][j] + y[i][j] for i in range(n) for j in range(n))
    for i in range(n):
        for j in range(n):
            prob += x[i][j] - y[i][j] >= rhs[i]
            prob += x[i][j] + y[i][j] >= 0
    return prob


def build_knapsack(d: dict) -> pulp.LpProblem:
    prob = pulp.LpProblem("knapsack", pulp.LpMaximize)
    n = d["n"]
    weight, value = d["weight"].tolist(), d["value"].tolist()
    x = prob.add_variable_dicts("x", range(n), 0, 1)
    prob += pulp.lpSum(value[i] * x[i] for i in range(n))
    prob += pulp.lpSum(weight[i] * x[i] for i in range(n)) <= d["capacity"]
    return prob


def build_dispatch(d: dict) -> pulp.LpProblem:
    prob = pulp.LpProblem("dispatch", pulp.LpMinimize)
    T, B, G, L, S = d["T"], d["B"], d["G"], d["L"], d["S"]
    pmax, cost, load = d["pmax"].tolist(), d["cost"].tolist(), d["load"].tolist()
    gen_bus, storage_bus = d["gen_bus"].tolist(), d["storage_bus"].tolist()
    line_from, line_to = d["line_from"].tolist(), d["line_to"].tolist()

    p = {
        (g, t): prob.add_variable(f"p_{g}_{t}", 0, pmax[g][t])
        for g in range(G)
        for t in range(T)
    }
    f = prob.add_variable_dicts("f", (range(L), range(T)), -20, 20)
    c = prob.add_variable_dicts("c", (range(S), range(T)), 0, 10)
    dis = prob.add_variable_dicts("dis", (range(S), range(T)), 0, 10)
    e = prob.add_variable_dicts("e", (range(S), range(T)), 0, 60)

    prob += pulp.lpSum(cost[g] * p[g, t] for g in range(G) for t in range(T))
    for t in range(T):
        balance = [[] for _ in range(B)]
        for g in range(G):
            balance[gen_bus[g]].append(p[g, t])
        for l in range(L):
            balance[line_to[l]].append(f[l][t])
            balance[line_from[l]].append(-f[l][t])
        for s in range(S):
            balance[storage_bus[s]].append(dis[s][t] - c[s][t])
        for b in range(B):
            prob += pulp.lpSum(balance[b]) == load[b][t]
        for s in range(S):
            prob += e[s][t] - e[s][(t - 1) % T] - 0.9 * c[s][t] + dis[s][t] / 0.9 == 0
    return prob


def solve(prob: pulp.LpProblem, log_file: str) -> float:
    prob.solve(pulp.HiGHS(msg=True, logPath=log_file, log_to_console=False))
    for v in prob.variables():
        v.varValue
    return pulp.value(prob.objective)
