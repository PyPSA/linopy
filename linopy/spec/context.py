"""
What evaluating a node reads beyond the node, and what it evaluates to.

A :class:`Context` holds the model, the program, the coordinates, the
tables and ``parameter``, which gives a parameter by name as an
:class:`~linopy.spec.attach.Parameter`: its values filled the way its
``missing:`` says beside where the data has a row. What a node evaluates
to is a :data:`Value`: a number, an array or a linopy term.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar, cast, overload

import pandas as pd
import xarray as xr
from mathspec import program as ms

from linopy.expressions import LinearExpression, QuadraticExpression
from linopy.model import Model
from linopy.spec.attach import DimensionTable, Parameter, member_tables
from linopy.variables import Variable

Term = Variable | LinearExpression | QuadraticExpression
Array = xr.DataArray | Term
Value = float | Array
Expression = xr.DataArray | LinearExpression | QuadraticExpression
_Kept = TypeVar("_Kept")


@overload
def as_expression(value: Term) -> LinearExpression | QuadraticExpression: ...
@overload
def as_expression(value: Array) -> Expression: ...
def as_expression(value: Array) -> Expression:
    """*value* with a bare variable as its linear expression."""
    return value.to_linexpr() if isinstance(value, Variable) else value


@dataclass
class Memo:
    """
    What a build or a fold has evaluated, by its node: a condition or an
    expression node. A reference and a named
    expression's body are kept for the build; another node is kept while
    ``uses`` counts a use of it ahead, and only when it is data: a term is
    made again where it is used, so none is held for a later declaration.

    ``masked`` counts the refusals a ``rows`` narrowing let pass: a value
    made under one is not kept, so a value read back is refused wherever it
    would be when evaluated afresh.
    """

    values: dict[Hashable, Any] = field(default_factory=dict)
    masked: int = 0
    uses: dict[ms.Expression, int] = field(default_factory=dict)
    inner: dict[ms.Expression, tuple[ms.Expression, ...]] = field(default_factory=dict)

    def kept(self, key: Hashable, make: Callable[[], _Kept]) -> _Kept:
        """The value kept at *key*, else made by *make* and kept unless a refusal was masked making it."""
        if key in self.values:
            return cast(_Kept, self.values[key])
        masked = self.masked
        value = make()
        if self.masked == masked:
            self.values[key] = value
        return value

    def evaluated(
        self,
        node: ms.Expression,
        make: Callable[[], _Kept],
        pinned: bool = False,
    ) -> _Kept:
        """The value of *node*, one use of it consumed: read back if kept, else made by *make* and kept for the build if *pinned*, else while a use is ahead and it is data."""
        key = node
        if key in self.values:
            value = cast(_Kept, self.values[key])
            if node not in self.inner:
                self.inner[node] = tuple(ms.walk(node))
            for inner in self.inner[node]:
                self.used(inner)
            return value
        masked = self.masked
        value = make()
        keep = pinned or (self.uses.get(node, 0) > 1 and not isinstance(value, Term))
        if keep and self.masked == masked:
            self.values[key] = value
        if pinned:
            self.uses.pop(node, None)
        else:
            self.used(node)
        return value

    def skipped(self, *roots: ms.Expression) -> None:
        """Consume the uses of every node under *roots*, a declaration left unbuilt."""
        for node in ms.walk(*roots):
            self.used(node)

    def used(self, node: ms.Expression) -> None:
        """Consume one use of *node*, its kept value dropped with the last."""
        left = self.uses.get(node)
        if left is None:
            return
        if left > 1:
            self.uses[node] = left - 1
            return
        del self.uses[node]
        self.values.pop(node, None)


def uses_of(program: ms.Program) -> dict[ms.Expression, int]:
    """How often each node stands in what a build evaluates: the bounds, the sides of the constraints, the objective and the named expressions."""
    bounds = (b for v in program.variables.values() for b in (v.lower, v.upper))
    sides = (s for c in program.constraints.values() for s in (c.lhs, c.rhs))
    bodies = (e.expression for e in program.expressions.values())
    objective = () if program.objective is None else (program.objective.expression,)
    roots = [*(b for b in bounds if b is not None), *sides, *bodies, *objective]
    return Counter(ms.walk(*roots))


@dataclass(frozen=True)
class Context:
    """
    Everything evaluating a node needs beyond the node.

    ``parameter`` reads a parameter by name, filled the way its
    ``missing:`` says, each resolved once and cached.
    ``solved`` is the fold's switch: a build leaves it false
    and a variable enters an expression as its linopy term; a fold sets it
    true and a variable enters as its solved values, so a named expression
    reads off the primal. A ``refused`` or ``absent`` missing row is a NaN
    hole, which a comparison reads as false. ``rows``
    narrows the finiteness check to the rows a constraint builds, and
    ``entry`` names what is being built in its refusals. ``memo`` is
    shared by every context replaced from one. ``rename`` gives the model
    name of a variable or constraint the program declares. ``dim_order``
    names the dims :meth:`frame` puts first.
    """

    model: Model
    program: ms.Program
    coords: Mapping[str, pd.Index]
    tables: Mapping[str, DimensionTable]
    parameter: Callable[[str], Parameter]
    solved: bool = False
    rows: xr.DataArray | None = None
    entry: str = "the spec"
    memo: Memo = field(default_factory=Memo, compare=False, repr=False)
    rename: Callable[[str], str] = field(default=str, compare=False, repr=False)
    dim_order: tuple[str, ...] = ()

    @property
    def tuples(self) -> dict[str, DimensionTable]:
        """The dimension table of each dimension with members, by its name."""
        return member_tables(self.program, self.tables)

    def joined(self, columns: ms.JoinColumns) -> DimensionTable:
        """The rows of the table *columns* names, in the view the call reads, that have a label in every column it reads."""
        table = self.tables[columns.name].view(columns.table.key)
        return table.held((*columns.joined, *columns.grouped))

    def frame(self, dims: tuple[str, ...]) -> tuple[str, ...]:
        """*dims* of an entry, those ``dim_order`` names first, in its order, the rest after in name order, as mathspec states them."""
        first = tuple(d for d in self.dim_order if d in dims)
        return (*first, *(d for d in dims if d not in first))


def is_empty(dims: Iterable[str], ctx: Context) -> bool:
    """Whether one of *dims* has no coordinate, so what is over them has no cell."""
    return any(not len(ctx.coords[d]) for d in dims)


def widened(node: ms.Expression | ms.Condition, ctx: Context) -> Context:
    """
    *ctx* for the operand of *node*: a sum, a window, a shift, a lookup and a
    count read their operand at other coordinates along the axes they move, so
    the rows *ctx* checks are widened along those axes to every row there. A
    join reads its operand off the dims it adds, so it widens along those too:
    a row of the operand is checked if any group it lands in is checked.
    """
    if ctx.rows is None:
        return ctx
    along = [d for d in _moved_dims(node) if d in ctx.rows.dims]
    return replace(ctx, rows=ctx.rows.any(along)) if along else ctx


def _moved_dims(node: ms.Expression | ms.Condition) -> tuple[str, ...]:
    """The dimensions along which *node* reads its operand at other coordinates than its own."""
    if isinstance(node, ms.Sum):
        return tuple(axis.dimension for axis in node.over)
    if isinstance(node, ms.CountComparison):
        return node.over
    if isinstance(node, ms.Translate | ms.WindowSum | ms.TranslatedCondition):
        return (node.along,)
    if isinstance(node, ms.Join | ms.JoinedCondition):
        return tuple(dict.fromkeys(node.columns.dropped_dims + node.columns.added_dims))
    return ()
