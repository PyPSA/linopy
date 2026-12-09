"""
Mappings: a column of a dimension's table that gives each label a label of
another dimension. A plain dimension carries them beside its labels, a
dimension with members beside its tuples, and one table serves a model that
reads the dimension keyed and flat.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("mathspec")
pytest.importorskip("highspy")

from spec_helpers import mapped, solved  # noqa: E402

from linopy import Model  # noqa: E402
from linopy.spec import evaluate  # noqa: E402

TT = pd.Index([0, 1, 2, 3], name="t")
V = [1.0, 2.0, 4.0, 8.0]
S = {"dim": "s"}
ZONE = {"dim": "zone"}
ABSENT_S = {"dim": "s", "missing": "absent"}


def plain(mappings: dict[str, Any], by: str) -> dict[str, Any]:
    """A dimension ``t`` carrying *mappings*, and ``v`` summed through ``t[by]``."""
    return {
        "dimensions": {"t": {"dtype": "int"}, "s": {}, "zone": {}},
        "mappings": {"t": mappings},
        "parameters": {"v": {"dims": ["t"]}},
        "expressions": {
            "summed": {"dims": [by], "expression": f"sum(v, over=t, by=t[{by}])"}
        },
    }


@pytest.mark.parametrize(
    ("mappings", "columns", "by", "expected"),
    [
        pytest.param({"s": S}, {"s": list("aabb")}, "s", [3.0, 12.0], id="one-mapping"),
        pytest.param(
            {"s": S, "zone": ZONE},
            {"s": list("aabb"), "zone": list("nssn")},
            "s",
            [3.0, 12.0],
            id="two-mappings-read-the-first",
        ),
        pytest.param(
            {"s": S, "zone": ZONE},
            {"s": list("aabb"), "zone": list("nssn")},
            "zone",
            [9.0, 6.0],
            id="two-mappings-read-the-second",
        ),
        pytest.param(
            {"s": ABSENT_S, "zone": ZONE},
            {"s": ["a", "a", "b", None], "zone": list("nssn")},
            "s",
            [3.0, 4.0],
            id="an-absent-mapping-leaves-its-null-label-out",
        ),
        pytest.param(
            {"s": ABSENT_S, "zone": ZONE},
            {"s": ["a", "a", "b", None], "zone": list("nssn")},
            "zone",
            [9.0, 6.0],
            id="beside-an-absent-mapping-a-refused-one-reads-every-label",
        ),
    ],
)
def test_a_plain_dimension_sums_through_each_of_its_mappings(
    mappings: dict[str, Any], columns: dict[str, Any], by: str, expected: list[float]
) -> None:
    spec = plain(mappings, by)
    data = {
        "t": mapped(TT, **columns),
        "s": ["a", "b"],
        "zone": ["n", "s"],
        "v": pd.DataFrame({"t": TT, "v": V}),
    }
    m = Model.from_spec(spec, data, store=True)
    summed = evaluate(spec, m, "summed")["summed"]
    assert summed.values.tolist() == expected, "each group sums the v its labels map to"


BUS = pd.Index(["b1", "b2", "b3"], name="bus")
CARRIER = pd.Index(["gas", "wind"], name="carrier")
LINK = pd.DataFrame(
    {
        "bus": ["b1", "b2", "b2", "b3", "b3"],
        "carrier": ["gas", "gas", "wind", "gas", "wind"],
        "zone": ["n", "n", "s", "s", "s"],
    }
)
COST = xr.DataArray([[1.0, 9.0], [2.0, 3.0], [9.0, 4.0]], coords=[BUS, CARRIER])
TWINS: dict[str, Any] = {
    "dimensions": {
        "bus": {},
        "carrier": {},
        "zone": {},
        "link": {"over": ["bus", "carrier"]},
    },
    "mappings": {"link": {"zone": {"dim": "zone"}}},
    "parameters": {"cost": {"dims": ["bus", "carrier"]}, "demand": {"dims": ["zone"]}},
    "variables": {
        "flat": {"dims": ["bus", "carrier"], "where": "link", "bounds": {"lower": 0}},
        "keyed": {"dims": ["link"], "bounds": {"lower": 0}},
    },
    "constraints": {
        "flat_zone": {
            "dims": ["zone"],
            "expression": "sum(flat, over=[bus, carrier], by=link[zone]) >= demand",
        },
        "keyed_zone": {
            "dims": ["zone"],
            "expression": "sum(keyed, over=link, by=link[zone]) >= demand",
        },
        "flat_carrier": {
            "dims": ["carrier"],
            "expression": "sum(flat, over=bus) <= 2.5",
        },
        "keyed_carrier": {
            "dims": ["carrier"],
            "expression": "sum(at(keyed, by=link[bus, carrier]), over=bus) <= 2.5",
        },
    },
    "expressions": {
        "demand_at_link": {
            "dims": ["bus", "carrier"],
            "expression": "at(at(demand, by=link[zone]), by=link[bus, carrier])",
        }
    },
    "objective": {
        "sense": "minimize",
        "expression": "sum(cost * flat) + sum(at(cost, by=link[bus, carrier]) * keyed)",
    },
}
TWIN_DATA: dict[str, Any] = {
    "bus": BUS,
    "carrier": CARRIER,
    "zone": ["n", "s"],
    "link": LINK,
    "cost": COST,
    "demand": pd.DataFrame({"zone": ["n", "s"], "demand": [2.0, 3.0]}),
}


def test_a_dimension_with_members_read_flat_and_keyed_solves_alike() -> None:
    m = solved(TWINS, TWIN_DATA)
    at_links = {d: xr.DataArray(LINK[d], dims="link") for d in ("bus", "carrier")}
    flat = m.solution["flat"].sel(at_links).values
    keyed = m.solution["keyed"].values
    assert flat.tolist() == keyed.tolist() == [2.0, 0.0, 2.5, 0.5, 0.0]
    assert m.objective.value == pytest.approx(2 * (2.0 + 7.5 + 4.5))


def test_a_gather_then_a_spread_reads_each_listed_tuple_at_its_mapped_label() -> None:
    m = Model.from_spec(TWINS, TWIN_DATA, store=True)
    spread = evaluate(TWINS, m, "demand_at_link")["demand_at_link"]
    expected = [[2.0, np.nan], [2.0, 3.0], [3.0, 3.0]]
    np.testing.assert_array_equal(spread.transpose("bus", "carrier").values, expected)
