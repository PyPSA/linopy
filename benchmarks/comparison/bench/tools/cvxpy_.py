import cvxpy as cp
import numpy as np
import scipy.sparse as sp


def build_basic(d: dict) -> cp.Problem:
    n = d["n"]
    x, y = cp.Variable((n, n)), cp.Variable((n, n))
    constraints = [x - y >= np.repeat(d["rhs"][:, None], n, axis=1), x + y >= 0]
    return cp.Problem(cp.Minimize(2 * cp.sum(x) + cp.sum(y)), constraints)


def build_knapsack(d: dict) -> cp.Problem:
    x = cp.Variable(d["n"], bounds=[0, 1])
    return cp.Problem(cp.Maximize(d["value"] @ x), [d["weight"] @ x <= d["capacity"]])


def _incidence(rows, n_rows: int, values) -> sp.csr_matrix:
    cols = np.arange(len(rows))
    return sp.csr_matrix((values, (rows, cols)), shape=(n_rows, len(rows)))


def build_dispatch(d: dict) -> cp.Problem:
    T, B, G, L, S = d["T"], d["B"], d["G"], d["L"], d["S"]
    p = cp.Variable((G, T), bounds=[np.zeros((G, T)), d["pmax"]])
    f = cp.Variable((L, T), bounds=[-20, 20])
    c = cp.Variable((S, T), bounds=[0, 10])
    dis = cp.Variable((S, T), bounds=[0, 10])
    e = cp.Variable((S, T), bounds=[0, 60])

    gen_bus = _incidence(d["gen_bus"], B, np.ones(G))
    line = _incidence(d["line_to"], B, np.ones(L)) - _incidence(
        d["line_from"], B, np.ones(L)
    )
    storage_bus = _incidence(d["storage_bus"], B, np.ones(S))
    t = np.arange(T)
    previous = sp.csr_matrix((np.ones(T), ((t - 1) % T, t)), shape=(T, T))

    constraints = [
        gen_bus @ p + line @ f + storage_bus @ (dis - c) == d["load"],
        e - e @ previous - 0.9 * c + dis / 0.9 == 0,
    ]
    objective = cp.Minimize(cp.sum(d["cost"] @ p))
    return cp.Problem(objective, constraints)


def solve(problem: cp.Problem, log_file: str) -> float:
    problem.solve(solver=cp.HIGHS, log_to_console=False, log_file=log_file)
    for v in problem.variables():
        v.value
    return float(problem.value)
