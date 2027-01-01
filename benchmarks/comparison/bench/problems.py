"""
Problem data shared by every Python API.

All data is deterministic (modular arithmetic and sines) so that the Julia
implementation in ``tools/jump.jl`` rebuilds exactly the same instances.
"""

from typing import Any

import numpy as np

BUSES = 50
KINDS = 4
STORAGE_POWER = 10.0
STORAGE_ENERGY = 60.0
EFFICIENCY = 0.9
LINE_CAPACITY = 20.0
KNAPSACK_CAPACITY = 200
HUB_BUSES = 500
HUB_SNAPSHOTS = 24
HUB_OTHER_GENERATORS = 20_000

SIZES: dict[str, list[int]] = {
    "basic": [100, 200, 400, 700, 1000, 1400],
    "knapsack": [10_000, 100_000, 300_000, 1_000_000, 3_000_000],
    "dispatch": [24, 168, 720, 2190, 4380, 8760],
    "hub": [40, 400, 2000, 8000],
}

WARMUP: dict[str, int] = {"basic": 5, "knapsack": 10, "dispatch": 4, "hub": 10}


def basic(n: int) -> dict[str, Any]:
    return {"n": n, "rhs": np.arange(n, dtype=float)}


def knapsack(n: int) -> dict[str, Any]:
    i = np.arange(n, dtype=np.int64)
    return {
        "n": n,
        "weight": (1 + (i * 7919) % 100).astype(float),
        "value": (1 + (i * 104729 + 13) % 100).astype(float),
        "capacity": float(KNAPSACK_CAPACITY),
    }


def dispatch(n_snapshots: int) -> dict[str, Any]:
    T, B = n_snapshots, BUSES
    G, L, S = KINDS * B, 2 * B, B
    t = np.arange(T)
    hour = t % 24
    buses = np.arange(B)

    solar = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    wind = 0.5 + 0.4 * np.sin(2 * np.pi * t[None, :] / 168 + buses[:, None])
    capacity_factor = np.ones((G, T))
    capacity_factor[:B] = solar
    capacity_factor[B : 2 * B] = wind

    line_from = np.arange(L) % B
    line_to = (line_from + np.where(np.arange(L) < B, 1, 8)) % B
    return {
        "T": T,
        "B": B,
        "G": G,
        "L": L,
        "S": S,
        "gen_bus": np.arange(G) % B,
        "pmax": 30.0 * capacity_factor,
        "cost": np.repeat([0.0, 0.0, 50.0, 30.0], B) + 0.01 * (np.arange(G) % B),
        "line_from": line_from,
        "line_to": line_to,
        "storage_bus": np.arange(S),
        "load": 30.0
        * (1 + 0.3 * np.sin(2 * np.pi * hour[None, :] / 24 + buses[:, None])),
    }


def hub(n_hub: int) -> dict[str, Any]:
    """Nodal balance in which one bus holds ``n_hub`` generators and the others about 40 each."""
    others = 1 + np.arange(HUB_OTHER_GENERATORS) % (HUB_BUSES - 1)
    gen_bus = np.concatenate([np.zeros(n_hub, dtype=np.int64), others])
    return {
        "T": HUB_SNAPSHOTS,
        "B": HUB_BUSES,
        "G": len(gen_bus),
        "gen_bus": gen_bus,
        "cost": 1.0 + np.arange(len(gen_bus)) % 7,
        "load": 100.0,
    }


DATA = {"basic": basic, "knapsack": knapsack, "dispatch": dispatch, "hub": hub}


def size_of(problem: str, n: int) -> tuple[int, int]:
    """Return (number of variables, number of constraints)."""
    if problem == "basic":
        return 2 * n * n, 2 * n * n
    if problem == "knapsack":
        return n, 1
    if problem == "hub":
        return (n + HUB_OTHER_GENERATORS) * HUB_SNAPSHOTS, HUB_BUSES * HUB_SNAPSHOTS
    per_snapshot_vars = KINDS * BUSES + 2 * BUSES + 3 * BUSES
    return per_snapshot_vars * n, 2 * BUSES * n
