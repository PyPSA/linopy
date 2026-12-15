"""A ``where:`` condition as a boolean array over the coordinates it masks."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator
from typing import assert_never, cast

import numpy as np
import xarray as xr
from mathspec import program as ms

from linopy.spec import operators
from linopy.spec.context import Array, Context, widened
from linopy.spec.errors import SpecDataError, spelled

_COMPARISONS: dict[str, Callable[..., xr.DataArray]] = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
}


def evaluate_where(mask: ms.Mask | None, ctx: Context) -> xr.DataArray:
    """The rows *mask* admits, as a boolean array; no mask is a 0-d ``True``."""
    if mask is None:
        return xr.DataArray(True)
    return _node(mask.root, ctx)


def admits_a_row(mask: ms.Mask | None, ctx: Context) -> bool:
    """
    Whether *mask* admits a row; no mask admits every row.

    The conditions ``AND`` joins are read left to right and the reading
    stops at the first that leaves no row, so a declaration a flag switches
    off costs that flag alone: one that holds nowhere decides before it is
    joined to the ones read so far.
    """
    if mask is None:
        return True
    kept: xr.DataArray | None = None
    for node in _conjuncts(mask.root):
        held = _node(node, ctx)
        if not held.values.any():
            return False
        kept = held if kept is None else _and(kept, held)
        if not kept.values.any():
            return False
    return True


def _conjuncts(node: ms.Condition) -> Iterator[ms.Condition]:
    """The conditions *node* joins by ``AND``, left to right, a named condition read as its body."""
    if isinstance(node, ms.ConditionReference):
        yield from _conjuncts(node.body)
    elif isinstance(node, ms.And):
        yield from _conjuncts(node.left)
        yield from _conjuncts(node.right)
    else:
        yield node


def admitted(name: str, ctx: Context) -> xr.DataArray:
    """Where parameter *name* has coordinates: where its ``where:`` holds, everywhere without one."""
    return evaluate_where(ctx.program.parameters[name].where, ctx)


def as_linopy_mask(mask: xr.DataArray) -> xr.DataArray | None:
    """*mask* as linopy's ``mask=`` takes it: ``None`` where nothing is masked."""
    if mask.ndim == 0 and bool(mask):
        return None
    return mask


def _node(node: ms.Condition, ctx: Context) -> xr.DataArray:
    """One condition node as a boolean array, each evaluated once per context."""
    return ctx.memo.kept(node, lambda: _condition(node, ctx))


def _condition(node: ms.Condition, ctx: Context) -> xr.DataArray:
    """
    One condition node as a boolean array.

    A masked-out variable coordinate and a comparison at a missing row both
    read as exclusion. A label a mapping does not give is excluded explicitly:
    numpy answers ``None != 'north'`` with True, so a ``!=`` would otherwise
    keep exactly the labels that map nowhere; a side of an expression comparison
    that is absent is excluded the same way. A count is one number per
    coordinate the counted condition keeps, a translated condition is false
    where the translation vacates, and a joined one where the table has
    no row.
    """
    if isinstance(node, ms.BooleanLiteral):
        return xr.DataArray(node.value)
    if isinstance(node, ms.ConditionReference):
        return _node(node.body, ctx)
    if isinstance(node, ms.ParameterDefined):
        return _defined(node.name, ctx)
    if isinstance(node, ms.VariableDefined):
        return ctx.model.variables[ctx.rename(node.name)].mask
    if isinstance(node, ms.ParameterComparison):
        values = ctx.parameter(node.name).values
        return _and(_compared(values, node.op, node.value), values.notnull())
    if isinstance(node, ms.ExpressionComparison):
        return _both(node.op, _side(node.left, ctx), _side(node.right, ctx))
    if isinstance(node, ms.CountComparison):
        count = _node(node.condition.root, widened(node, ctx)).sum(list(node.over))
        return _COMPARISONS[node.op](count, node.value)
    if isinstance(node, ms.TranslatedCondition):
        inner = widened(node, ctx)
        shifted = _node(node.operand.root, inner).shift({node.along: node.offset})
        return _bool(shifted)
    if isinstance(node, ms.JoinedCondition):
        inner = widened(node, ctx)
        pulled = looked_up(_node(node.operand.root, inner), node.columns, ctx)
        return _bool(cast(xr.DataArray, pulled))
    if isinstance(node, ms.DimensionComparison):
        labels = ctx.coords[node.name]
        arr = xr.DataArray(labels, coords={node.name: labels}, dims=[node.name])
        return _compared(arr, node.op, node.value)
    if isinstance(node, ms.DimensionPosition):
        return _position(node, ctx)
    if isinstance(node, ms.DimensionTableComparison):
        arr = ctx.tables[node.name].view(node.dims).column(node.column)
        return _and(_compared(arr, node.op, node.value), arr.notnull())
    if isinstance(node, ms.DimensionTablePairComparison):
        left = ctx.tables[node.name].view(node.dims).column(node.column)
        right = ctx.tables[node.other].view(node.dims).column(node.other_column)
        return _both(node.op, left, right)
    if isinstance(node, ms.DimensionTableDefined):
        table = ctx.tables[node.name].view(node.dims)
        return table.held(() if node.column is None else (node.column,)).defined
    if isinstance(node, ms.Not):
        return ~_node(node.operand, ctx)
    if isinstance(node, ms.And):
        return _and(_node(node.left, ctx), _node(node.right, ctx))
    if isinstance(node, ms.Or):
        return operators.binary(
            operator.or_, _node(node.left, ctx), _node(node.right, ctx)
        )
    assert_never(node)


def looked_up(arr: Array, columns: ms.JoinColumns, ctx: Context) -> Array:
    """
    *arr* read through the table *columns* names, one value per key tuple.

    *arr* is read along each dimension *columns* joins on: at the label a
    value column holds, and along a key column it carries at the key's own label.
    A call that spreads reads *arr* at the one row holding each combination
    of member labels, and is absent where no row holds it.
    """
    table = ctx.joined(columns)
    onto = columns.grouped_dims if columns.spreads else table.key_dims
    if not len(table):
        along = tuple(columns.dim(role) for role in columns.joined)
        return operators.nothing_read(arr, along, {d: ctx.coords[d] for d in onto})
    if columns.spreads:
        rows = table.rows(columns.grouped)
        read = xr.DataArray(np.maximum(rows.values, 0), dims=rows.dims)
        return operators.at(arr, {columns.joined_dims[0]: read}, rows >= 0)
    present = table.defined
    positions = {}
    for role in columns.joined:
        dim = columns.dim(role)
        labels = present[dim] if role in table.declared.key else table.column(role)
        positions[dim] = operators.positions_of(labels, arr.indexes[dim])
    return operators.at(arr, positions, present)


def groups_of(partition: ms.Partition, ctx: Context) -> xr.DataArray:
    """The group of each coordinate along the axis *partition* steps, named for the dimension the group column is over."""
    if partition.joined or len(partition.grouped) != 1:
        raise SpecDataError(
            f"within={partition.name}[...] partitions by {list(partition.grouped)} and joins "
            f"on the member(s) {list(partition.joined)}, and linopy partitions by one "
            f"mapping of the stepped dimension."
        )
    role = partition.grouped[0]
    table = ctx.tables[partition.name].view(partition.table.key)
    return table.column(role).rename(partition.dim(role))


def _defined(name: str, ctx: Context) -> xr.DataArray:
    """Where a parameter is defined: a bool reads its value, a float has a row and a finite value, any other a row."""
    filled, present = ctx.parameter(name)
    dtype = ctx.program.parameters[name].dtype
    if dtype == "bool":
        return _bool(filled)
    if dtype == "float":
        return _and(present, cast(xr.DataArray, np.isfinite(filled)))
    return present


def _bool(arr: xr.DataArray) -> xr.DataArray:
    """*arr* as a boolean mask, a hole reading as exclusion; a boolean array has no hole and is the mask."""
    if arr.dtype == bool:
        return arr
    return arr.fillna(False).astype(bool)


def _and(left: xr.DataArray, right: xr.DataArray) -> xr.DataArray:
    return operators.binary(operator.and_, left, right)


def _both(op: str, left: xr.DataArray, right: xr.DataArray) -> xr.DataArray:
    return _bool(_COMPARISONS[op](left, right) & left.notnull() & right.notnull())


def _side(node: ms.Expression, ctx: Context) -> xr.DataArray:
    """One side of an expression comparison as data, its missing rows kept so they read as exclusion."""
    from linopy.spec.evaluator import evaluate

    return xr.DataArray(evaluate(node, ctx))


def _compared(arr: xr.DataArray, op: str, value: object) -> xr.DataArray:
    """*arr* against a literal spelled the way its axis spells it."""
    return _bool(_COMPARISONS[op](arr, _as_the_axis_spells_it(arr, value)))


def _position(node: ms.DimensionPosition, ctx: Context) -> xr.DataArray:
    labels = ctx.coords[node.name]
    if node.partition is not None:
        arr = _group_offsets(node, node.partition, np.asarray(labels), ctx)
        return _bool(_COMPARISONS[node.op](arr, 0) & arr.notnull())
    at = node.position + len(labels) if node.position < 0 else node.position
    if not 0 <= at < len(labels):
        raise SpecDataError(
            f"where: position({node.name}) {node.op} {node.position} names position {at} of "
            f"'{node.name}', which has {len(labels)} coordinate(s). A boundary that names no "
            f"coordinate leaves the rows it was to seed unseeded."
        )
    arr = xr.DataArray(
        np.arange(len(labels)), coords={node.name: labels}, dims=[node.name]
    )
    return _COMPARISONS[node.op](arr, at)


def _group_offsets(
    node: ms.DimensionPosition, within: ms.Partition, labels: np.ndarray, ctx: Context
) -> xr.DataArray:
    """Each coordinate's distance from the boundary of its own group; NaN where it is in no group."""
    groups = groups_of(within, ctx)
    partition = operators.grouped(node.name, labels, groups)
    needed = node.position + 1 if node.position >= 0 else -node.position
    counted = zip(partition.names, partition.counts)
    short = sorted(
        str(spelled(str(groups.name), g, ctx.tuples)) for g, n in counted if n < needed
    )
    if short:
        raise SpecDataError(
            f"where: position({node.name}, within={within.name}) {node.op} {node.position} names position "
            f"{node.position} within each group, and {len(short)} of them are shorter than that: "
            f"{short[:5]}. A boundary that names no coordinate leaves the rows it was to seed unseeded."
        )
    target = node.position if node.position >= 0 else partition.size + node.position
    return partition.within.where(partition.grouped) - target


def _as_the_axis_spells_it(arr: xr.DataArray, value: object) -> object:
    """A ``where`` literal in the spelling of the axis it is compared against: a date on a datetime axis is a ``datetime64``."""
    if arr.dtype.kind == "M":
        return np.datetime64(str(value))
    return value
