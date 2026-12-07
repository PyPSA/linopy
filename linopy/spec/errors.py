"""Errors raised while attaching data to a mathspec program, and how they spell what they name."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import xarray as xr
from mathspec.errors import did_you_mean

if TYPE_CHECKING:
    from linopy.spec.attach import Table

Tuples = Mapping[str, "Table"]


class SpecDataError(ValueError):
    """
    Data attached to a valid spec is missing, malformed or the wrong shape.

    Every refusal names the symbol, the dimension(s) and the offending labels,
    so the message points back at the ``sources`` entry to fix.
    """


def unknown(kind: str, name: str, known: Iterable[str]) -> KeyError:
    """The error for a *name* no *kind* of the spec carries, with the nearest declared one."""
    return KeyError(f"unknown {kind} '{name}'. " + did_you_mean(name, known))


def shown(labels: Sequence[Any], limit: int = 5) -> str:
    """The first *limit* labels, and how many more there are."""
    head = ", ".join(repr(x) for x in labels[:limit])
    return head + (f" (and {len(labels) - limit} more)" if len(labels) > limit else "")


def spelled(dim: str, label: Any, tuples: Tuples) -> Any:
    """*label* along *dim*, a position along a dimension with members as the tuple of member labels it stands for, read off the relation *tuples* holds for it."""
    return tuples[dim].tuple_at(label) if dim in tuples else label


def coordinate(dims: Sequence[str], key: Hashable, tuples: Tuples | None = None) -> str:
    """One coordinate as ``dim=label`` pairs, each label :func:`spelled`."""
    row = key if isinstance(key, tuple) and (len(dims) > 1 or len(key) == 1) else (key,)
    return ", ".join(f"{d}={spelled(d, v, tuples or {})!r}" for d, v in zip(dims, row))


def coordinates_shown(
    dims: Sequence[str], rows: Iterable[Hashable], tuples: Tuples | None = None
) -> str:
    """Several coordinates, one after another."""
    return "; ".join(coordinate(dims, row, tuples) for row in rows)


def first_coordinates(flags: xr.DataArray, n: int, tuples: Tuples | None = None) -> str:
    """The first *n* coordinates *flags* is true at, spelled the way every refusal spells them."""
    dims = tuple(str(d) for d in flags.dims)
    if not dims:
        return "the only row"
    stacked = flags.stack(_at=dims)
    at = stacked.indexes["_at"][stacked.to_numpy()][:n]
    return coordinates_shown(dims, at, tuples)
