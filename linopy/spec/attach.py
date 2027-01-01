"""
Attach user data to a mathspec program.

The language fixes three attachment rules and this module enforces them: a
dimension's labels come only from the source keyed by the dimension's
name, their order is the source's order and is never sorted, and a
parameter source is read for values, never for labels. Parameters
are resolved from ``sources`` on demand and aligned onto the master
coordinates without copying an already aligned array. A coordinate a table
leaves out is a missing row, and the parameter's ``missing:`` says what it
means: refused, absent (NaN) or a value. A
parameter with a ``where:`` is absent outside it, whatever its ``missing:``.
A NaN in a grid (a DataArray or a Dataset variable) is a missing row too,
while a table says a row is missing by leaving it out. Either refuses inf and
-inf, as the language has no infinite value. Read leaves a missing row a
hole, and :func:`fill` applies ``missing:``.

Each kind of data takes one shape, and anything else is refused rather than
guessed at. A table is a pandas or polars DataFrame, or a table exporting the
Arrow stream interface read into polars once, carrying its labels in
columns named after the dimensions or members, never in its index,
and no column beyond those it is read for. A grid is a DataArray over the
declared dimensions. A dimension is a flat sequence of unique labels. A
dimension with members is a table of the tuples it lists, one column per
member, and its labels are the positions 0..n-1 of the tuples in the table's
order, each member's labels carried beside them as the auxiliary coordinate
:func:`aux_names` gives it; a table over it carries the member columns in its
place. A mapping is read like a parameter, from a table of its own keyed
``subject.mapping``, with the label each label of its subject maps to under
the mapping's name, and a label it maps to nothing a row left out. An alias
has the labels of its dimension and reads none. The source of a dimension is
its dimension table in :attr:`mathspec.program.Program.dimension_tables`, read in both of its
views.
"""

from __future__ import annotations

import difflib
import functools
import operator
import warnings
from collections.abc import (
    Callable,
    Hashable,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from typing import Any, NamedTuple, cast, get_args

import numpy as np
import pandas as pd
import polars as pl
import xarray as xr
from mathspec import program as ms
from pandas.api.extensions import ExtensionArray

from linopy.long import (
    Column,
    Frame,
    _alike,
    _as_frame,
    _distinct,
    _family,
    _grid,
    _is_arrow_table,
    _lookup,
    _ravel,
    _strays,
)
from linopy.spec.errors import (
    SpecDataError,
    Tuples,
    coordinate,
    coordinates_shown,
    first_coordinates,
    shown,
    unknown,
)

_ACCEPTED_KINDS: dict[str, frozenset[str]] = {
    "float": frozenset("fiu"),
    "int": frozenset("iu"),
    "bool": frozenset("b"),
    "str": frozenset("OUS"),
    "datetime": frozenset("M"),
}
_KIND_NAMES = {k: n for n, kinds in _ACCEPTED_KINDS.items() for k in kinds}
_EMPTY_DTYPES: dict[str, Any] = {
    "float": float,
    "int": int,
    "bool": bool,
    "str": object,
}
_SCALARS = (bool, int, float, str, np.number, np.bool_)
_INFINITE = (
    "{what} holds {n} infinite value(s), inf or -inf, at {at}. A spec and its data hold "
    "no infinite value: where a value would be infinite, such as a cap that does not "
    "apply, the data has no row. Leave those rows out, NaN in a grid, and declare "
    "missing: absent, which opens that side of a bound and drops a constraint row there."
)
_DIMENSION_SHAPES = (
    "a pandas Index, a list, a tuple, a 1-D numpy or pandas array, a pandas or polars "
    "Series, or a table with one column named for the dimension"
)
_UNIQUE_HINT = (
    "To take a dimension's labels from a table column, pass its unique values in order of "
    "first appearance: table['{dim}'].unique() for pandas, "
    "table['{dim}'].unique(maintain_order=True) for polars."
)


class Parameter(NamedTuple):
    """
    A parameter's values on the master coordinates beside where the data has a row.

    :meth:`Attached.read` leaves a missing row a NaN hole, an ``int`` or
    ``bool`` parameter with one then held as ``float``; :func:`fill` makes it
    read the way the declaration's ``missing:`` says. ``present`` keeps a
    missing row distinguishable from a supplied value equal to the fill.
    """

    values: xr.DataArray
    present: xr.DataArray


def attach(program: ms.Program, sources: Mapping[str, Any] | xr.Dataset) -> Attached:
    """
    Attach *sources* to *program*: master coordinates and tables now, parameters on demand.

    Parameters
    ----------
    program
        The lowered spec: ``mathspec.to_spec(spec).expand("piecewise").program``.
    sources
        Data keyed by declared name. Any mapping works: membership is
        read off ``keys()``, never by iterating, and values by key. An
        ``xr.Dataset`` is read the way ``store=True`` writes
        ``model.parameters``: its indexes and the coordinates along them are
        dimension sources, its data variables parameters.

    Raises
    ------
    SpecDataError
        A program reading what it does not build (``given:``), a reached
        dimension with no source, a duplicated label or tuple, or a mapping
        without a source or breaking the rules a mapping has.
    """
    if program.given:
        raise SpecDataError(
            "the spec reads names under given: that another model would provide, and "
            "linopy builds a spec on its own, with no host model to look them up in."
        )
    if isinstance(sources, xr.Dataset):
        sources = _from_dataset(program, sources)
    sources = _ArrowRead(sources)
    keys = frozenset(sources.keys())
    _warn_near_misses(keys, program)
    coords, placed = _master_coords(program, sources, keys)
    tables = _tables(program, sources, keys, coords, placed)
    return Attached(program, coords, tables, sources, keys)


class _ArrowRead(Mapping[str, Any]):
    """
    *sources* read by key, a table exporting the Arrow stream interface read
    into polars on its first lookup and kept, as a stream may be read once.
    Anything polars does not read as a table stays as it is, for its reader
    to refuse.
    """

    def __init__(self, sources: Mapping[str, Any]) -> None:
        self.sources = sources
        self.tables: dict[str, Frame] = {}

    def __getitem__(self, key: str) -> Any:
        if key in self.tables:
            return self.tables[key]
        obj = self.sources[key]
        if not _is_arrow_table(obj):
            return obj
        try:
            self.tables[key] = _as_frame(obj)
        except TypeError:
            return obj
        return self.tables[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.sources)

    def __len__(self) -> int:
        return len(self.sources)

    def keys(self) -> KeysView[str]:
        return self.sources.keys()


@dataclass(frozen=True, eq=False)
class Attached:
    """
    A program attached to its data.

    Attributes
    ----------
    program
        The lowered spec the data is attached to.
    coords
        Master coordinates by dimension, in source order, each index
        named after its dimension. A declared dimension nothing reaches
        and nothing supplies is absent.
    tables
        The dimension table of each dimension with an alias, members or
        mappings, by the dimension's name, keyed by it, its rows checked against the
        master coordinates.
    sources
        The caller's data, read by key on demand, one ``__getitem__`` per read,
        an Arrow table only on its first, into polars.
    keys
        The keys of ``sources``, read once at attach time.
    """

    program: ms.Program
    coords: Mapping[str, pd.Index]
    tables: Mapping[str, DimensionTable]
    sources: Mapping[str, Any]
    keys: frozenset[str]

    def read(self, name: str) -> Parameter:
        """
        The parameter *name* resolved from ``sources`` and aligned to ``coords``, unfilled.

        Resolved on every call and never cached. A missing row is a NaN hole
        in ``values``, which :func:`fill` makes read the way the parameter's
        ``missing:`` says. ``present`` is where the data has a row.

        Raises
        ------
        KeyError
            The program declares no parameter *name*.
        SpecDataError
            No data, a shape no reader accepts, a rank other
            than declared, a label its dimension lacks, two rows for one
            coordinate, a null value in a table row, values of another type
            than declared.
        """
        if name not in self.program.parameters:
            raise unknown("parameter", name, self.program.parameters)
        self.require([name])
        declared = self.program.parameters[name]
        source = self.sources[name]
        arr, present = _as_array(name, declared, source, self.coords, self.tuples)()
        if declared.dtype != "bool" or bool(present.all()):
            return Parameter(arr, present)
        return Parameter(arr.astype(float), present)

    @functools.cached_property
    def tuples(self) -> dict[str, DimensionTable]:
        """The dimension table of each dimension with members, by its name."""
        return member_tables(self.program, self.tables)

    def require(self, names: Iterable[str]) -> None:
        """
        Refuse the first of the parameters *names* that ``sources`` holds no data for, reading none.

        Raises
        ------
        SpecDataError
            A parameter without data.
        """
        for name in names:
            if name not in self.keys:
                raise SpecDataError(f"no data provided for parameter '{name}'")


# ---------------------------------------------------------------------------
# sources and keys
# ---------------------------------------------------------------------------


def _from_dataset(program: ms.Program, data: xr.Dataset) -> dict[str, Any]:
    """
    *data* keyed by name, read the way ``model.parameters`` stores a spec's data.

    Its indexes are dimension sources and its data variables parameters. The
    tuples of a dimension with members and the source of each mapping are
    read back off the auxiliary coordinates along the dimension, one per
    member and mapping, NaN where a mapping gives a label none, which leaves
    the row out. A mapping into a dimension with members holds positions
    along it, read back into its member columns.
    """
    stored = {
        d: c for d in program.dimension_tables if (c := _stored_columns(program, d))
    }
    mapped = {
        name for d in stored for name in aux_names(d, program.mappings_of(d)).values()
    }
    out: dict[str, Any] = {str(k): v for k, v in data.indexes.items()}
    out.update(
        {str(k): v.drop_vars(mapped & set(v.coords)) for k, v in data.data_vars.items()}
    )
    tables = {d: _stored_table(data, d, c) for d, c in stored.items() if d in out}
    over = members(program)
    tuples = {d: tables[d][list(over[d])] for d in over if d in tables}
    for dim, table in tables.items():
        keys = tuples[dim] if dim in over else table.index.to_frame(name=dim)
        if dim in over:
            out[dim] = keys.reset_index(drop=True)
        for role in program.mappings_of(dim):
            held = table[role].dropna()
            target = program.dimension_tables[dim].dim(role)
            rows = mapping_rows(keys.loc[held.index], role, target, held, tuples)
            out[mapping_key(dim, role)] = rows.reset_index(drop=True)
    return out


def _stored_columns(program: ms.Program, dim: str) -> tuple[str, ...]:
    """The members and mappings of *dim*, the columns of its dimension table ``model.parameters`` keeps as coordinates along it."""
    return (*program.dimensions[dim].over, *program.mappings_of(dim))


def _stored_table(data: xr.Dataset, dim: str, columns: Sequence[str]) -> pd.DataFrame:
    """The labels of each of *columns* at each label of *dim*, read off the auxiliary coordinates of *data* along it and indexed by the label."""
    named = aux_names(dim, columns)
    lacking = [n for n in named.values() if n not in data.coords]
    if lacking:
        raise SpecDataError(
            f"the Dataset holds the dimension '{dim}' without the coordinate(s) {lacking} "
            f"along it. They hold the members and mappings {list(columns)} of '{dim}', "
            f"the columns of its dimension table, which model.parameters keeps beside '{dim}'."
        )
    labels = {column: data.coords[n].values for column, n in named.items()}
    return pd.DataFrame(labels, index=data.indexes[dim].rename(None))


def stored_coords(
    program: ms.Program, tables: Mapping[str, DimensionTable]
) -> dict[str, tuple[str, np.ndarray]]:
    """The members and mappings of each dimension as the auxiliary coordinates along it that ``model.parameters`` keeps its dimension table in."""
    return {
        name: coord
        for dim, table in tables.items()
        for name, coord in table.aux_coords(_stored_columns(program, dim)).items()
    }


def member_columns(
    rows: pd.DataFrame, tables: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """*rows* with each column named after a dimension in *tables* as one column per member in its place, read off the row of its dimension table each label indexes."""
    for column in tables.keys() & set(rows.columns):
        at = rows[column].to_numpy()
        labels = tables[column].reindex(at).set_axis(rows.index)
        rows = rows.drop(columns=column).join(labels)
    return rows


def mapping_key(dim: str, role: str) -> str:
    """The key of the source of the mapping *role* of *dim*, its dimension and its name joined by a dot."""
    return f"{dim}.{role}"


def mapping_keys(program: ms.Program) -> dict[str, tuple[str, str]]:
    """The dimension and mapping each mapping source of *program* is keyed for, by its key."""
    return {
        mapping_key(dim, role): (dim, role)
        for dim in program.dimension_tables
        for role in program.mappings_of(dim)
    }


def mapping_columns(program: ms.Program, dim: str, role: str) -> list[str]:
    """
    The columns of the source of the mapping *role* of *dim*: the label
    column or the members of *dim*, then the mapping's own column, a mapping
    into a dimension with members as that dimension's members.

    Raises
    ------
    SpecDataError
        Two columns of one name.
    """
    target = program.dimension_tables[dim].dim(role)
    columns = [
        *(program.dimensions[dim].over or (dim,)),
        *(program.dimensions[target].over or (role,)),
    ]
    if len(set(columns)) != len(columns):
        raise SpecDataError(
            f"mapping '{mapping_key(dim, role)}' is read from the columns {columns}: the "
            f"labels of '{dim}', and the members of '{target}' in place of the mapping's "
            f"own column. Two of them share a name, which one table cannot carry."
        )
    return columns


def mapping_rows(
    keys: pd.DataFrame,
    role: str,
    target: str,
    values: Any,
    tuples: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """The source of the mapping *role* into *target*: *keys* beside *values*, a position along a dimension with members in *tuples* as its member columns."""
    named = target if target in tuples else role
    return member_columns(keys.assign(**{named: np.asarray(values)}), tuples)


def aux_names(dim: str, columns: Iterable[str]) -> dict[str, str]:
    """The name of the auxiliary coordinate carrying the labels of each member or mapping in *columns* along the dimension *dim*, by column."""
    return {column: f"{dim}.{column}" for column in columns}


def member_tables(
    program: ms.Program, tables: Mapping[str, DimensionTable]
) -> dict[str, DimensionTable]:
    """The dimension table of each dimension with members, by its name."""
    return {dim: tables[dim] for dim in members(program)}


def member_coords(
    tuples: Tuples, dims: Iterable[Hashable]
) -> dict[str, tuple[str, np.ndarray]]:
    """The member labels of each of *dims* that lists members, as auxiliary coordinates along it, read off its dimension table in *tuples*."""
    return {
        name: coord
        for dim in map(str, dims)
        if dim in tuples
        for name, coord in tuples[dim].member_coords.items()
    }


def refuse_taken_aux_names(program: ms.Program, named: Callable[[str], str]) -> None:
    """Refuse a rename that gives a variable or constraint the name of the auxiliary coordinate of a member; a declared name cannot take it, as it holds no dot."""
    built = set(map(named, [*program.variables, *program.constraints]))
    for dim, over in members(program).items():
        for member, name in aux_names(dim, over).items():
            if name in built:
                raise SpecDataError(
                    f"dimension '{dim}' lists the member '{member}', whose labels linopy "
                    f"carries along '{dim}' as the coordinate '{name}', and rename "
                    f"gives '{name}' to a variable or constraint as well. Rename it "
                    "otherwise."
                )


def _warn_near_misses(keys: frozenset[str], program: ms.Program) -> None:
    """Warn about a key naming nothing the spec declares and close to a name it does that has no key: a typo, which leaves that name without data."""
    declared = {*program.parameters, *program.dimensions, *mapping_keys(program)}
    unsupplied = sorted(declared.difference(keys))
    typos = {
        k: near[0]
        for k in sorted(keys.difference(declared))
        if (near := difflib.get_close_matches(k, unsupplied, n=1, cutoff=0.6))
    }
    if not typos:
        return
    warnings.warn(
        f"source key(s) {shown(sorted(typos))} name no parameter, dimension or mapping "
        f"this spec declares, and read like a typo: "
        f"{shown([f'{k} -> {near}' for k, near in sorted(typos.items())])}. "
        f"An unknown key is ignored, so a mistyped one leaves its declaration without data.",
        UserWarning,
        stacklevel=3,
    )


# ---------------------------------------------------------------------------
# dimensions
# ---------------------------------------------------------------------------


def members(program: ms.Program) -> dict[str, tuple[str, ...]]:
    """The members of each dimension of *program* that lists some, by its name."""
    return {d: dim.over for d, dim in program.dimensions.items() if dim.over}


def reached_dimensions(program: ms.Program) -> set[str]:
    p = program
    sections = (p.parameters, p.variables, p.constraints, p.dimension_tables)
    return {d for section in sections for decl in section.values() for d in decl.dims}


def _master_coords(
    program: ms.Program, sources: Mapping[str, Any], keys: frozenset[str]
) -> tuple[dict[str, pd.Index], dict[str, dict[str, pl.Series]]]:
    """
    The labels of each dimension the sources give or the spec reaches, and
    the position in each member of each tuple a dimension with members lists.

    A dimension is read before an alias of it, and both before a dimension
    that lists them as members. A dimension with an alias, members or
    mappings is reached by its dimension table.
    """
    reached = reached_dimensions(program)
    coords: dict[str, pd.Index] = {}
    placed: dict[str, dict[str, pl.Series]] = {}
    for dim, declared in sorted(
        program.dimensions.items(), key=lambda d: (bool(d[1].over), bool(d[1].alias))
    ):
        if declared.alias is not None:
            coords[dim] = _alias(dim, declared, sources, keys, coords)
        elif dim not in keys and dim in reached:
            raise SpecDataError(
                f"dimension '{dim}' has no index: pass its labels under key '{dim}' as "
                f"{_dimension_shapes(dim, declared)}. The index is what says which labels "
                f"exist, and without one a mistyped label is indistinguishable from a "
                f"new one. " + ("" if declared.over else _UNIQUE_HINT.format(dim=dim))
            )
        elif dim in keys:
            obj = sources[dim]
            _refuse_carried_mappings(program, dim, obj)
            if declared.over:
                coords[dim], placed[dim] = _tuples(dim, obj, declared, coords)
            else:
                coords[dim] = _index(dim, obj, declared)
    return coords, placed


def _refuse_carried_mappings(program: ms.Program, dim: str, obj: Any) -> None:
    """Refuse the source *obj* of *dim* where it carries a column of a mapping of *dim*, which is read from a source of its own."""
    if isinstance(obj, pd.MultiIndex):
        carried = set(obj.names)
    elif isinstance(obj, (pd.DataFrame, pl.DataFrame)):
        carried = set(obj.columns)
    else:
        return
    own = program.dimensions[dim].over or (dim,)
    carried -= set(own)
    beside = [
        role
        for role in program.mappings_of(dim)
        if carried & set(mapping_columns(program, dim, role)[len(own) :])
    ]
    if beside:
        keys = ", ".join(f"sources[{mapping_key(dim, r)!r}]" for r in beside)
        raise SpecDataError(
            f"dimension '{dim}' arrived as a table carrying the mapping(s) {beside} beside "
            f"its labels, and a mapping is read from a source of its own, as a parameter "
            f"is. Pass the labels of '{dim}' alone under '{dim}', and each mapping as "
            f"{keys}: a table with the columns {mapping_columns(program, dim, beside[0])}"
            f", one row per label it maps."
        )


def _dimension_shapes(dim: str, declared: ms.Dimension) -> str:
    """The shapes the source of *dim* takes."""
    return _tuple_shapes(declared.over) if declared.over else _DIMENSION_SHAPES


def _alias(
    dim: str,
    declared: ms.Dimension,
    sources: Mapping[str, Any],
    keys: frozenset[str],
    coords: Mapping[str, pd.Index],
) -> pd.Index:
    """The labels of the alias *dim*, those of the dimension it names; labels given under its own key have to be the same."""
    index = coords[cast(str, declared.alias)].rename(dim)
    if dim in keys and not _index(dim, sources[dim], declared).equals(index):
        raise SpecDataError(
            f"dimension '{dim}' is an alias of '{declared.alias}' and has its labels, and "
            f"sources['{dim}'] gives other labels. Drop the key '{dim}': an alias reads no "
            f"labels of its own."
        )
    return index


def _tuple_shapes(over: Sequence[str]) -> str:
    return (
        f"a pandas or polars DataFrame with exactly the columns {list(over)}, one row "
        f"per tuple, or a pandas MultiIndex with those level names"
    )


def _tuples(
    dim: str,
    obj: Any,
    declared: ms.Dimension,
    coords: Mapping[str, pd.Index],
) -> tuple[pd.RangeIndex, dict[str, pl.Series]]:
    """
    The tuples the table *obj* lists, as labels of the dimension *dim* with
    members, and the position of each tuple's label in each member.

    The labels are the positions 0..n-1 of the tuples in the table's order.
    """
    over = declared.over
    what = f"dimension '{dim}'"
    if isinstance(obj, pd.MultiIndex):
        obj = obj.to_frame(index=False)
    if not isinstance(obj, (pd.DataFrame, pl.DataFrame)):
        raise SpecDataError(
            f"{what} lists the members {list(over)}, so its labels are the tuples its dimension table "
            f"lists, and it arrived as {type(obj).__name__}. Pass "
            f"{_tuple_shapes(over)}."
        )
    _check_table(what, obj, over)
    for member in over:
        holes = _holes(obj[member])
        if holes.any():
            raise SpecDataError(
                f"{what} lists {int(holes.sum())} tuple(s) with no label, null or NaN, in "
                f"'{member}'. Each row names one label of each of {list(over)}."
            )
    positions = _member_positions(what, obj, over, coords)
    axes = [coords[m] for m in over]
    shape = [len(index) for index in axes]
    flat = _ravel(positions, shape)
    if flat.n_unique() != len(flat):
        twice = _coordinates_of(_repeated(flat), axes)
        raise SpecDataError(
            f"{what} lists {shown(twice)} more than once. A tuple is one label of "
            f"'{dim}', so each row of its dimension table appears once."
        )
    full = int(np.prod(shape))
    if declared.missing == "refused" and len(flat) < full:
        raise SpecDataError(
            f"{what} lists {len(flat)} of the {full} combinations of {list(over)}, and it "
            f"declares missing: refused. Every combination needs a row, or the dimension "
            f"declares missing: absent."
        )
    return pd.RangeIndex(len(flat), name=dim), dict(zip(over, positions))


def _index(dim: str, obj: Any, declared: ms.Dimension) -> pd.Index:
    """The labels of *dim* the source *obj* lists, read off the one column of a table."""
    if isinstance(obj, (pd.DataFrame, pl.DataFrame)):
        _check_table(f"dimension '{dim}'", obj, [dim])
        obj = obj[dim]
    obj = _pandas(obj)
    if isinstance(obj, (set, frozenset)):
        raise SpecDataError(
            f"index for dimension '{dim}' arrived as a {type(obj).__name__}, which has no "
            f"order, and a dimension's order is the source's. Pass an ordered sequence, "
            f"e.g. sorted(...)."
        )
    if isinstance(obj, (pd.Series, np.ndarray)):
        if obj.ndim != 1:
            raise SpecDataError(
                f"index for dimension '{dim}' is {obj.ndim}-dimensional; pass {_DIMENSION_SHAPES}."
            )
        values: Any = np.asarray(obj)
    elif isinstance(obj, (pd.Index, list, tuple, ExtensionArray)):
        values = obj
    else:
        raise SpecDataError(
            f"index for dimension '{dim}': cannot read labels out of {type(obj).__name__}; pass {_DIMENSION_SHAPES}."
        )
    flat = values if isinstance(values, pd.Index) else pd.Index(values)
    if isinstance(flat, pd.MultiIndex):
        raise SpecDataError(
            f"index for dimension '{dim}' is a MultiIndex; a spec dimension is one flat axis, "
            f"flatten or split it."
        )
    if not isinstance(flat.dtype, (np.dtype, pd.StringDtype)):
        flat = pd.Index(flat.to_numpy())
    index = flat.rename(dim)
    _check_value_dtype(dim, declared.dtype, index.dtype, what="dimension")
    if declared.one_of is not None and (
        strays := _outside(index, pd.Index(declared.one_of))
    ):
        raise SpecDataError(
            f"dimension '{dim}' has label(s) {shown(strays)} that its one_of does not "
            f"allow, which are {shown(list(declared.one_of))}. Fix the labels, or add them "
            f"to the one_of of '{dim}'."
        )
    if index.has_duplicates:
        twice = _twice(index)
        raise SpecDataError(
            f"dimension '{dim}' lists {shown(twice)} more than once. A dimension's labels are a set: "
            f"each label appears once, in the order the source gives it. "
            + _UNIQUE_HINT.format(dim=dim)
        )
    return index


def _member_positions(
    what: str, frame: Frame, over: Sequence[str], coords: Mapping[str, pd.Index]
) -> list[pl.Series]:
    """The position of each row of *frame* in each member of *over*, read off the column of its name; a label the member lacks is refused."""
    positions = []
    for member in over:
        pos, strays = _looked_up(what, member, frame[member], coords[member])
        if strays:
            raise SpecDataError(
                f"{what} has label(s) in member '{member}' that are not coordinates of it: "
                f"{shown(strays)}.\n  {member} has: {shown(coords[member].tolist(), 10)}\n"
                f"Fix the label, or add it to sources['{member}']."
            )
        positions.append(pos)
    return positions


def _pandas(obj: Any) -> Any:
    """*obj*, a polars Series, as a pandas one; anything else as it is."""
    if isinstance(obj, pl.Series):
        return obj.to_pandas()
    return obj


def _check_table(what: str, df: Frame, columns: Sequence[str]) -> None:
    """Refuse a table carrying labels in a named index, or whose columns are not exactly *columns*."""
    named = (
        [n for n in df.index.names if n is not None]
        if isinstance(df, pd.DataFrame)
        else []
    )
    if named:
        raise SpecDataError(
            f"{what} arrived as a DataFrame indexed by {named}, and a table carries its labels in "
            f"columns, never in its index. Move them into columns with reset_index(), so that the "
            f"table has the columns {list(columns)}."
        )
    if len(df.columns) != len(columns) or set(df.columns) != set(columns):
        raise SpecDataError(
            f"{what} arrived as a DataFrame with the columns {list(df.columns)}, and it is read "
            f"from exactly the columns {list(columns)}. Select them, e.g. table[{list(columns)}]."
        )


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DimensionTable:
    """
    The rows of one view of a dimension table in the order the data gives
    them: per column of the view, the position of each row's label in the
    column's dimension, one row per key tuple.

    The view keyed by the dimension has one row per label of it. The
    :attr:`flat` view of a dimension with members has the same rows keyed by
    the members, and is never laid out as a grid over them, which for two
    members over one dimension is that dimension squared. A column's labels
    are its dimension's, taken at the positions through :meth:`labels`, and
    a column reads over the key's dimensions through :meth:`column`. A
    mapping under ``missing: absent`` holds a null position where it gives a
    row no label, and :meth:`held` leaves such rows out of a read of it.
    """

    declared: ms.DimensionTable
    positions: Mapping[str, pl.Series] = field(compare=False, repr=False)
    coords: Mapping[str, pd.Index]
    at: pl.Series = field(compare=False, repr=False)
    _columns: dict[str, xr.DataArray] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    _held: dict[frozenset[str], DimensionTable] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    def __len__(self) -> int:
        return len(self.at)

    @property
    def key_dims(self) -> list[str]:
        return [self.declared.dim(role) for role in self.declared.key]

    @property
    def members(self) -> tuple[str, ...]:
        """The members of the dimension this view is keyed by, none for a dimension without members or a flat view."""
        flat = self.declared.flat
        return () if flat is None else flat.key

    @functools.cached_property
    def flat(self) -> DimensionTable | None:
        """The same rows keyed by the members of the dimension, as :attr:`mathspec.program.DimensionTable.flat` declares them, ``None`` without members."""
        view = self.declared.flat
        if view is None:
            return None
        shape = [len(self.coords[view.dim(m)]) for m in view.key]
        at = _ravel([self.positions[m] for m in view.key], shape)
        return DimensionTable(view, self.positions, self.coords, at)

    def view(self, dims: Iterable[str]) -> DimensionTable:
        """The view a read at *dims* uses, as :meth:`mathspec.program.DimensionTable.view` picks it: this one where *dims* has its key, the flat one otherwise."""
        if self.flat is None or set(self.declared.key) <= set(dims):
            return self
        return self.flat

    def held(self, roles: Iterable[str]) -> DimensionTable:
        """This view without the rows that a mapping among *roles* gives no label: the rows a read of *roles* finds."""
        partial = frozenset(roles) & set(self.declared.partial)
        if not partial:
            return self
        if partial not in self._held:
            kept = functools.reduce(
                operator.and_, (self.positions[r].is_not_null() for r in partial)
            )
            self._held[partial] = (
                self
                if bool(kept.all())
                else DimensionTable(
                    self.declared,
                    {r: p.filter(kept) for r, p in self.positions.items()},
                    self.coords,
                    self.at.filter(kept),
                )
            )
        return self._held[partial]

    def labels(self, role: str) -> pd.Index:
        """The label of each row in *role*, from the coordinates of its dimension."""
        index = self.coords[self.declared.dim(role)]
        return index.take(self.positions[role].to_numpy())

    def column(self, role: str) -> xr.DataArray:
        """The column *role* over the key's dimensions, NaN where the key has no row or the mapping no label."""
        if role not in self._columns:
            held = self.held([role])
            values = held.labels(role).to_numpy()
            self._columns[role] = _scattered(held.at, values, self._on_key)
        return self._columns[role]

    def tuple_at(self, row: int) -> tuple[Any, ...]:
        """The member labels of the tuple the label *row* of a dimension with members stands for."""
        index = [self.coords[self.declared.dim(m)] for m in self.members]
        at = [self.positions[m][int(row)] for m in self.members]
        return tuple(i.take([p]).tolist()[0] for i, p in zip(index, at))

    def aux_coords(self, roles: Iterable[str]) -> dict[str, tuple[str, np.ndarray]]:
        """The labels of each column of *roles* as an auxiliary coordinate along the key, named by :func:`aux_names`."""
        (dim,) = self.key_dims
        named = aux_names(dim, roles)
        return {name: (dim, self.column(role).values) for role, name in named.items()}

    @functools.cached_property
    def member_coords(self) -> dict[str, tuple[str, np.ndarray]]:
        """The labels of each member of a dimension with members as an auxiliary coordinate along it."""
        return self.aux_coords(self.members)

    @functools.cached_property
    def defined(self) -> xr.DataArray:
        """Where the view has a row, over the key's dimensions."""
        return _present(self.at, self._on_key)

    def rows(self, roles: Sequence[str]) -> xr.DataArray:
        """The row holding each combination of labels of *roles*, which no two rows share, over their dimensions: -1 where none does."""
        onto = {d: self.coords[d] for d in map(self.declared.dim, roles)}
        shape = [len(index) for index in onto.values()]
        at = _ravel([self.positions[role] for role in roles], shape)
        return _scattered(at, np.arange(len(self)), onto, (-1, np.int64))

    @property
    def _on_key(self) -> dict[str, pd.Index]:
        return {d: self.coords[d] for d in self.key_dims}


def _tables(
    program: ms.Program,
    sources: Mapping[str, Any],
    keys: frozenset[str],
    coords: Mapping[str, pd.Index],
    placed: Mapping[str, Mapping[str, pl.Series]],
) -> dict[str, DimensionTable]:
    """The dimension table of each dimension with an alias, members or mappings, read off its labels and, for each mapping, off the mapping's source; an alias reads those of its dimension."""
    out = {
        name: _implied(program, name, declared, coords, placed)
        for name, declared in program.dimension_tables.items()
    }
    tuples = member_tables(program, out)
    mapped = {
        name: {
            role: _mapping(program, name, role, sources, keys, coords, tuples)
            for role in program.mappings_of(name)
        }
        for name in out
    }
    for name, table in out.items():
        alias = program.dimensions[name].alias
        positions = (
            mapped[name]
            if alias is None
            else {r: p.gather(table.positions[alias]) for r, p in mapped[alias].items()}
        )
        if positions:
            out[name] = DimensionTable(
                table.declared, {**table.positions, **positions}, coords, table.at
            )
    return out


def _implied(
    program: ms.Program,
    name: str,
    declared: ms.DimensionTable,
    coords: Mapping[str, pd.Index],
    placed: Mapping[str, Mapping[str, pl.Series]],
) -> DimensionTable:
    """
    The dimension table of *name* without its mappings: a row for each of
    its labels, in their order, which sends a label to the same label of its
    aliased dimension and of each of its aliases, and a tuple to each of its
    member labels, at the positions *placed* holds.
    """
    labels = coords[name]
    at = pl.Series(np.arange(len(labels)))
    positions = {name: at}
    related = [a for a, d in program.dimensions.items() if d.alias == name]
    if (alias := program.dimensions[name].alias) is not None:
        related.append(alias)
    for other in related:
        positions[other] = pl.Series(coords[other].get_indexer(labels))
    for member, pos in placed.get(name, {}).items():
        positions[member] = pos.cast(pl.Int64)
    return DimensionTable(declared, positions, coords, at)


def _mapping(
    program: ms.Program,
    dim: str,
    role: str,
    sources: Mapping[str, Any],
    keys: frozenset[str],
    coords: Mapping[str, pd.Index],
    tuples: Tuples,
) -> pl.Series:
    """
    The position of the label the mapping *role* gives each label of *dim*,
    read off its source as a parameter table is, null where the source has
    no row for the label.

    Raises
    ------
    SpecDataError
        No source, a source that is no table, a row a parameter table
        refuses, a label the mapping's dimension lacks, or a label of *dim*
        without a row under ``missing: refused``.
    """
    key = mapping_key(dim, role)
    declared = program.dimension_tables[dim]
    target = declared.dim(role)
    columns = mapping_columns(program, dim, role)
    shape = f"a pandas or polars DataFrame with exactly the columns {columns}"
    if key not in keys:
        raise SpecDataError(
            f"no data provided for mapping '{key}': pass it under key '{key}' as "
            f"{shape}, one row per label of '{dim}' it maps."
        )
    frame = sources[key]
    what = f"mapping '{key}'"
    if not isinstance(frame, (pd.DataFrame, pl.DataFrame)):
        raise SpecDataError(
            f"{what}: cannot read {type(frame).__name__} as the label each label of "
            f"'{dim}' maps to; pass {shape}."
        )
    width = len(program.dimensions[dim].over or (dim,))
    at = _keyed(what, (dim,), frame, columns[width:], coords, tuples)
    if target in tuples:
        pos = _tuple_positions(what, target, frame, tuples[target])
    else:
        pos, strays = _looked_up(what, target, frame[role], coords[target])
        if strays:
            raise SpecDataError(
                f"{what} maps labels to value(s) in '{role}' that are not '{target}' "
                f"labels: {shown(strays)}. Every value must be a label of '{target}', "
                f"otherwise a sum through {key} drops those terms in the join "
                f"that places them, and the model builds and solves without them."
            )
    empty = pl.Series(values=[None] * len(coords[dim]), dtype=pl.Int64)
    out = empty.scatter(at, pos.cast(pl.Int64))
    unmapped = out.is_null()
    if unmapped.any() and role not in declared.partial:
        labels = coords[dim][unmapped.to_numpy()]
        raise SpecDataError(
            f"{what} gives no label to {len(labels)} label(s) of '{dim}': "
            f"{coordinates_shown((dim,), labels[:5].tolist(), tuples)}. The mapping "
            f"declares missing: refused, so each label of '{dim}' maps to one label "
            f"of '{target}'. Add the rows, or declare missing: absent on the mapping: "
            f"mappings: {{{dim}: {{{role}: {{dim: {target}, missing: absent}}}}}}."
        )
    return out


def _numpy(arr: xr.DataArray) -> xr.DataArray:
    """
    *arr* backed by a numpy array.

    xarray keeps a pandas extension array as it arrives, and pandas 3 hands
    strings over as one. Its ``dtype`` is no ``np.dtype``, so nothing
    downstream that records or restores a dtype can name it, and xarray's
    positional indexing refuses the Arrow-backed variant.
    """
    if isinstance(arr.dtype, np.dtype):
        return arr
    return arr.copy(data=arr.to_numpy())


def _twice(index: pd.Index) -> list[Any]:
    return index[index.duplicated()].unique().tolist()


def _repeated(flat: pl.Series) -> np.ndarray:
    """The values *flat* holds more than once, each once, in order of first repetition."""
    return flat.filter(~flat.is_first_distinct()).unique(maintain_order=True).to_numpy()


def _holes(column: Column) -> np.ndarray:
    """Where *column* holds no value: null, NaN or NaT."""
    if isinstance(column, pd.Series):
        return column.isna().to_numpy()
    if column.dtype.is_float():
        column = column.fill_nan(None)
    return column.is_null().to_numpy()


def _infinite(column: Column) -> np.ndarray:
    """Where *column* holds inf or -inf."""
    if isinstance(column, pd.Series):
        if column.dtype.kind != "f":
            return np.zeros(len(column), dtype=bool)
        return np.isinf(column.to_numpy(dtype=float, na_value=np.nan))
    if not column.dtype.is_float():
        return np.zeros(len(column), dtype=bool)
    return column.is_infinite().fill_null(False).to_numpy()


def _rows_at(frame: Frame, columns: Sequence[str], mask: np.ndarray) -> list[tuple]:
    """The rows of *columns* of *frame* where *mask* holds, as tuples of labels."""
    if isinstance(frame, pl.DataFrame):
        return frame.select(columns).filter(pl.Series(mask)).rows()
    return list(frame.loc[mask, list(columns)].itertuples(index=False, name=None))


def _coordinates_of(flat: np.ndarray, axes: Sequence[pd.Index]) -> list[tuple]:
    """The coordinates of the flat positions *flat* in the grid over *axes*."""
    at = np.unravel_index(flat, tuple(len(i) for i in axes))
    return list(zip(*(index.take(i).tolist() for index, i in zip(axes, at))))


def _looked_up(
    what: str, dim: str, column: Column, known: pd.Index
) -> tuple[pl.Series, list[Any]]:
    """The positions of *column* in *known*, null for a label it lacks, and those labels; a label of another type is refused."""
    _refuse_label_type(what, dim, column, known)
    pos = _lookup(known, column)
    return pos, _strays(column, pos)


def _outside(labels: pd.Index, known: pd.Index) -> list[Any]:
    """
    The distinct *labels* that are not in *known*.

    When the labels are of the same kind as *known* and *known* holds no
    label twice, the index of *known* looks them all up at once. Only when
    that finds a label missing are the missing labels collected.
    """
    alike = _kind_name(labels.dtype) == _kind_name(known.dtype)
    if alike and known.is_unique and (known.get_indexer(labels) >= 0).all():
        return []
    return labels[~labels.isin(known)].unique().tolist()


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------


def _as_array(
    name: str,
    declared: ms.Parameter,
    obj: Any,
    coords: Mapping[str, pd.Index],
    tuples: Tuples,
) -> Callable[[], Parameter]:
    """*obj* checked as the data of parameter *name*, and the call laying it out on *coords*; *tuples* holds the dimension table of each of its dimensions with members."""
    obj = _pandas(obj)
    dims = declared.dims
    if isinstance(obj, xr.DataArray):
        positioned = _positioned(name, obj, tuples)
        return _from_dense(name, declared, positioned, coords, tuples)
    if dims and isinstance(obj, (pd.DataFrame, pl.DataFrame)):
        return _from_table(name, declared, obj, coords, tuples)
    if not dims and isinstance(obj, _SCALARS):
        return _from_scalar(name, declared, obj)
    if not dims:
        raise SpecDataError(
            f"parameter '{name}' is declared with no dims, which means one value, and it "
            f"arrived as {type(obj).__name__}. Pass one number, or declare the dims it is "
            f"indexed by."
        )
    raise SpecDataError(
        f"parameter '{name}': cannot read {type(obj).__name__} as values over {list(dims)}; "
        f"pass a pandas or polars DataFrame with exactly the columns "
        f"{[*_label_columns(dims, tuples), name]}, or a DataArray over {list(dims)}."
    )


def _from_scalar(
    name: str, declared: ms.Parameter, obj: Any
) -> Callable[[], Parameter]:
    if pd.isna(obj):
        raise SpecDataError(
            f"parameter '{name}' is one value and that value is a hole (null or NaN). "
            f"A number was meant, or the parameter has no data and should not be passed."
        )
    value = np.asarray(obj)
    _check_value_dtype(name, declared.dtype, value.dtype)
    if value.dtype.kind == "f" and np.isinf(value):
        raise SpecDataError(
            _INFINITE.format(what=f"parameter '{name}'", n=1, at="the only row")
        )
    if declared.dtype == "float":
        value = value.astype(float)
    arr = xr.DataArray(value, name=name)
    parameter = Parameter(arr, xr.ones_like(arr, dtype=bool))
    return lambda: parameter


def _from_dense(
    name: str,
    declared: ms.Parameter,
    arr: xr.DataArray,
    coords: Mapping[str, pd.Index],
    tuples: Tuples,
) -> Callable[[], Parameter]:
    dims = declared.dims
    _check_dense_dtype(name, declared.dtype, arr)
    if arr.dtype.kind == "f" and bool(np.isinf(arr.values).any()):
        infinite = arr.copy(data=np.isinf(arr.values))
        shown_at = first_coordinates(infinite, 3, tuples)
        n = int(infinite.sum())
        what = f"parameter '{name}'"
        raise SpecDataError(_INFINITE.format(what=what, n=n, at=shown_at))
    if set(arr.dims) != set(dims):
        raise SpecDataError(
            f"parameter '{name}' arrived as a DataArray over {list(arr.dims)}, and '{name}' is over "
            f"{list(dims)}. The dims must be the declared ones, in any order."
        )
    for d in dims:
        if d not in arr.indexes:
            raise SpecDataError(
                f"parameter '{name}' has no coordinate labels along '{d}'. A parameter is read for "
                f"values against its labels, so every dimension needs an index coordinate."
            )
        _refuse_duplicate_coordinates(name, (d,), arr.indexes[d], tuples)
        if not arr.indexes[d].equals(coords[d]):
            strangers = _outside(arr.indexes[d], coords[d])
            if strangers:
                _refuse_label_type(f"parameter '{name}'", d, arr.indexes[d], coords[d])
            _refuse_strangers(f"parameter '{name}'", d, strangers, coords[d])
    onto = {d: coords[d] for d in dims}
    return functools.partial(_aligned, arr.transpose(*dims), onto)


def _positioned(name: str, arr: xr.DataArray, tuples: Tuples) -> xr.DataArray:
    """
    *arr* with each dimension with members it lies on labelled by the
    positions of its tuples, read off the member labels it carries.

    It carries them as a MultiIndex stacked over the members, or as the
    auxiliary coordinates :func:`aux_names` names, as a built model does. The
    member labels decide, and the labels *arr* gives the dimension are not
    read: a position stands for a tuple only in the table it was taken
    from. A tuple the dimension does not list is refused, and so is an
    array without the member labels.
    """
    for dim in tuples.keys() & set(arr.dims):
        over = list(tuples[dim].members)
        named = list(aux_names(dim, over).values())
        index = arr.indexes.get(dim)
        if isinstance(index, pd.MultiIndex) and set(index.names) == set(over):
            frame, stale = index.to_frame(index=False), [dim, *over]
        elif all(n in arr.coords and arr.coords[n].dims == (dim,) for n in named):
            frame = pd.DataFrame({m: arr.coords[n].values for m, n in zip(over, named)})
            stale = [n for n in (dim, *named) if n in arr.coords]
        else:
            raise SpecDataError(
                f"parameter '{name}' arrived as a DataArray over '{dim}' without the labels "
                f"of its members {over}. '{dim}' is labelled by the position of each tuple "
                f"in its dimension table, and a position alone may stand for another tuple. Carry "
                f"the member labels as the coordinates {named} along '{dim}', as a built "
                f"model does, stack the array over {over}, or pass a table."
            )
        at = _tuple_positions(f"parameter '{name}'", dim, frame, tuples[dim])
        arr = arr.drop_vars(stale).assign_coords({dim: at.to_numpy()})
    return arr


def _label_columns(dims: Sequence[str], tuples: Tuples) -> list[str]:
    """The label columns a table over *dims* carries: the members of a dimension with members in its place."""
    return [c for d in dims for c in (tuples[d].members if d in tuples else (d,))]


def _check_dense_dtype(name: str, declared: str, arr: xr.DataArray) -> None:
    """Refuse values of another type than declared, accepting floats with a hole for an ``int`` or ``bool`` grid."""
    held = {"int": "whole numbers", "bool": "0 or 1"}
    if declared not in held or arr.dtype.kind != "f" or not bool(arr.isnull().any()):
        _check_value_dtype(name, declared, arr.dtype)
        return
    present = arr.values[~np.isnan(arr.values)]
    fits = np.isin(present, (0.0, 1.0)) if declared == "bool" else present % 1 == 0
    if fits.all():
        return
    raise SpecDataError(
        f"parameter '{name}' is declared '{declared}' and arrived as floats with a hole, which is "
        f"how a grid holds an '{declared}' with missing rows, but {shown(present[~fits].tolist())} "
        f"are not {held[declared]}. Fix the values, or declare what the data has: {{dtype: float}}"
    )


def _from_table(
    name: str,
    declared: ms.Parameter,
    df: Frame,
    coords: Mapping[str, pd.Index],
    tuples: Tuples,
) -> Callable[[], Parameter]:
    """A table of rows, one column per dim and the values under the parameter's name, read by :func:`_keyed`."""
    dims = declared.dims
    at = _keyed(f"parameter '{name}'", dims, df, [name], coords, tuples)
    column = df[name]
    if isinstance(column.dtype, pl.Decimal):
        column = column.cast(pl.Float64)
    values = column.to_numpy()
    if not len(values):
        values = values.astype(_EMPTY_DTYPES[declared.dtype])
    _check_value_dtype(name, declared.dtype, values.dtype)
    onto = {d: coords[d] for d in dims}
    return functools.partial(_on_grid, at, values, onto)


def _keyed(
    what: str,
    dims: Sequence[str],
    df: Frame,
    values: Sequence[str],
    coords: Mapping[str, pd.Index],
    tuples: Tuples,
) -> pl.Series:
    """
    The flat position on the grid over *dims* of each row of the table *df*,
    one label column per dim and the values in *values*.

    A coordinate the table leaves out is a missing row; a row holding no value
    is refused, since it says the coordinate exists and denies it at once. A
    dimension with members is read off its member columns, and a row at a
    tuple it does not list is refused, as are a label its dimension lacks
    and two rows at one coordinate.
    """
    labelled = _label_columns(dims, tuples)
    _check_table(what, df, [*labelled, *values])
    for d in labelled:
        unlabelled = _holes(df[d])
        if unlabelled.any():
            raise SpecDataError(
                f"{what} carries {int(unlabelled.sum())} row(s) with a null label "
                f"in '{d}': {coordinates_shown(labelled, _rows_at(df, labelled, unlabelled)[:3], tuples)}. A row "
                f"without a label belongs to no coordinate: drop it, or supply the label."
            )
    holes = functools.reduce(operator.or_, (_holes(df[v]) for v in values))
    if holes.any():
        raise SpecDataError(
            f"{what} carries {int(holes.sum())} row(s) with no value, null or NaN: "
            f"{coordinates_shown(labelled, _rows_at(df, labelled, holes)[:3], tuples)}. In a table the absence "
            f"of a value is the absence of the row, and such a row says the coordinate exists and "
            f"denies it in the same breath. Drop those rows, or supply the values."
        )
    infinite = functools.reduce(operator.or_, (_infinite(df[v]) for v in values))
    if infinite.any():
        rows = _rows_at(df, labelled, infinite)[:3]
        shown_at = coordinates_shown(labelled, rows, tuples)
        n = int(infinite.sum())
        raise SpecDataError(_INFINITE.format(what=what, n=n, at=shown_at))
    onto = {d: coords[d] for d in dims}
    positions = []
    for d in dims:
        if d in tuples:
            positions.append(_tuple_positions(what, d, df, tuples[d]))
            continue
        pos, strays = _looked_up(what, d, df[d], onto[d])
        _refuse_strangers(what, d, strays, onto[d])
        positions.append(pos)
    at = _ravel(positions, [len(i) for i in onto.values()])
    if at.n_unique() != len(at):
        _refuse_duplicate_rows(what, at, onto, tuples)
    return at


def _tuple_positions(
    what: str, dim: str, df: Frame, table: DimensionTable
) -> pl.Series:
    """The position in *dim* of the tuple each row of *df* names in its member columns, refusing one *dim* does not list."""
    over = table.members
    axes = [table.coords[m] for m in over]
    shape = [len(index) for index in axes]
    listed = _ravel([table.positions[m] for m in over], shape)
    named = _ravel(_member_positions(what, df, over, table.coords), shape)
    at = named.replace_strict(listed, table.at, default=None, return_dtype=pl.Int64)
    if at.null_count():
        unlisted = named.filter(at.is_null()).unique(maintain_order=True).head(3)
        raise SpecDataError(
            f"{what} has row(s) at tuples of {list(over)} that '{dim}' does not "
            f"list: {coordinates_shown(over, _coordinates_of(unlisted.to_numpy(), axes), {})}. An "
            f"entry over '{dim}' has a row only at a tuple its dimension table lists. Drop the rows, or "
            f"add the tuples to sources['{dim}']."
        )
    return at


def _on_grid(
    at: pl.Series, values: np.ndarray, onto: Mapping[str, pd.Index]
) -> Parameter:
    """
    The *values* placed at the flat positions *at* of the grid *onto*, beside where a row is.

    One array the size of the grid is allocated, beside the mask of where a
    row is: the grid of a table is its dims' full product, whatever few rows
    it holds.
    """
    return Parameter(_scattered(at, values, onto), _present(at, onto))


def _scattered(
    at: pl.Series,
    values: np.ndarray,
    onto: Mapping[str, pd.Index],
    hole: tuple[Any, Any] | None = None,
) -> xr.DataArray:
    """The *values* placed at the flat positions *at* of the grid *onto*, a cell no value reaches a *hole*, by default :func:`_hole`."""
    shape = tuple(len(index) for index in onto.values())
    fill, dtype = _hole(values.dtype) if hole is None else hole
    grid = _grid(at, values, int(np.prod(shape)), fill, dtype)
    return xr.DataArray(grid.reshape(shape), coords=onto, dims=list(onto))


def _present(at: pl.Series, onto: Mapping[str, pd.Index]) -> xr.DataArray:
    """Where the flat positions *at* of the grid *onto* have a row."""
    return _scattered(at, np.ones(len(at), dtype=bool), onto, (False, bool))


def _hole(dtype: np.dtype) -> tuple[Any, Any]:
    """A hole and the dtype of an array holding *dtype*'s values beside one: NaN as float for a number, NaT for a time, NaN as object for anything else."""
    if dtype.kind == "f":
        return np.nan, dtype
    if dtype.kind in "iub":
        return np.nan, np.float64
    if dtype.kind in "mM":
        return dtype.type("NaT", np.datetime_data(dtype)[0]), dtype
    return np.nan, object


def _refuse_duplicate_rows(
    what: str, at: pl.Series, onto: Mapping[str, pd.Index], tuples: Tuples
) -> None:
    counts = (
        at.to_frame("at")
        .group_by("at", maintain_order=True)
        .len()
        .filter(pl.col("len") > 1)
        .sort("len", descending=True, maintain_order=True)
        .head(3)
    )
    keys = _coordinates_of(counts["at"].to_numpy(), list(onto.values()))
    shown = "; ".join(
        f"{coordinate(tuple(onto), key, tuples)} ({n} rows)"
        for key, n in zip(keys, counts["len"].to_list())
    )
    raise SpecDataError(
        f"{what} has more than one row for a coordinate: {shown}. It is a function of "
        f"its key, so which value applies is undefined; aggregate the source to one row "
        f"per {list(onto)} before attaching it."
    )


def _refuse_duplicate_coordinates(
    name: str, dims: tuple[str, ...], index: pd.Index, tuples: Tuples
) -> None:
    duplicated = index.duplicated()
    if not duplicated.any():
        return
    counts = index[duplicated].value_counts()
    shown = "; ".join(
        f"{coordinate(dims, key, tuples)} ({n + 1} rows)"
        for key, n in counts.iloc[:3].items()
    )
    raise SpecDataError(
        f"parameter '{name}' has more than one row for a coordinate: {shown}. A parameter is a "
        f"function of its dims, so which value applies is undefined; aggregate the source to one "
        f"row per {list(dims)} before attaching it."
    )


def _refuse_strangers(
    what: str, dim: str, strangers: list[Any], known: pd.Index
) -> None:
    if not strangers:
        return
    raise SpecDataError(
        f"{what} has label(s) in dimension '{dim}' that are not coordinates of it: "
        f"{shown(strangers)}.\n  {dim} has: {shown(known.tolist(), 10)}\n"
        f"A label that is not a coordinate is a typo: its row joins nothing, so the coordinate it "
        f"was meant for is left uncovered. Fix the label, or add it to sources['{dim}']."
    )


def _refuse_label_type(
    what: str, dim: str, labels: Column | pd.Index, known: pd.Index
) -> None:
    """
    Refuse *labels* of another dtype family than *known*: numeric, datetime,
    tz-aware datetime, date, duration, string or boolean.

    Polars dates are read as datetimes the way a dimension of them is, at
    midnight.
    """
    if not len(labels):
        return
    try:
        arrived, expected = _family(labels), _family(known)
    except TypeError:
        raise SpecDataError(
            f"{what} has label(s) of dtype {labels.dtype} in dimension '{dim}', a dtype no "
            f"label has: they match none of {shown(known.tolist())}. Cast them to the "
            f"dimension's type."
        ) from None
    dates = isinstance(labels, pl.Series) and labels.dtype == pl.Date
    if _alike(arrived, expected) or (dates and expected == "datetime"):
        return
    hint = (
        " Parse them with pd.to_datetime, or with parse_dates= when reading the table."
        if "datetime" in expected
        else ""
    )
    raise SpecDataError(
        f"{what} has '{arrived}' label(s) of dtype {labels.dtype} in dimension '{dim}', and "
        f"'{dim}' holds '{expected}' labels: {shown(_distinct(labels))} differ in type from "
        f"{shown(known.tolist())}, and a label of another type matches no coordinate, even one "
        f"equal in value. Cast them to the dimension's type.{hint}"
    )


def _aligned(arr: xr.DataArray, onto: Mapping[str, pd.Index]) -> Parameter:
    """The grid *arr* on the master coordinates *onto*, without copying one already on them."""
    arr = _numpy(arr)
    present = arr.notnull()
    if all(arr.indexes[d].equals(index) for d, index in onto.items()):
        stale = {d: i for d, i in onto.items() if arr.indexes[d].dtype != i.dtype}
        if stale:
            return Parameter(arr.assign_coords(stale), present.assign_coords(stale))
        return Parameter(arr, present)
    return Parameter(
        arr.reindex(onto, fill_value=np.nan), present.reindex(onto, fill_value=False)
    )


class Reading(NamedTuple):
    """
    What a missing row of a parameter reads as, by coordinate.

    ``value`` is the value the row takes, NaN where it takes none;
    ``refused`` and ``absent`` say where it reads so. Each is a scalar under
    one reading for every row, and over the key of the view of the ``by:``
    table the parameter reads under a reading per label, so each broadcasts
    against the parameter.
    """

    value: xr.DataArray
    refused: xr.DataArray
    absent: xr.DataArray


def reading(declared: ms.Parameter, tables: Mapping[str, DimensionTable]) -> Reading:
    """What a missing row of *declared* reads as, the label a mapping of its ``by:`` table gives choosing the reading where its ``missing:`` reads by label."""
    missing = declared.missing
    if isinstance(missing, ms.MissingBy):
        labels = tables[missing.by].view(declared.dims).column(missing.column)
        per = np.full(labels.shape, missing.otherwise, dtype=object)
        for label, read in missing.fill.items():
            per[labels.values == label] = read
        readings = labels.copy(data=per)
    else:
        readings = xr.DataArray(np.array(missing, dtype=object))
    refused = readings == "refused"
    absent = readings == "absent"
    return Reading(readings.where(~(refused | absent)).astype(float), refused, absent)


def fill(
    program: ms.Program,
    name: str,
    parameter: Parameter,
    tables: Mapping[str, DimensionTable],
    admitted: xr.DataArray | None = None,
) -> xr.DataArray:
    """
    The values of *parameter* with its missing rows reading the way *program* declares *name* ``missing:``.

    *parameter* is what :meth:`Attached.read` returns, so
    ``fill(attached.program, name, attached.read(name), attached.tables)``
    reads a parameter filled. *tables* give the label a reading per label
    reads by. An ``absent`` row is NaN and a value row that value; an ``int``
    or ``bool`` parameter is back at its declared dtype unless a row stays
    NaN. A ``refused`` row stays NaN too: whether a declaration reads it is
    for :func:`linopy.spec.evaluator.refuse_holes` to decide. *admitted* is
    where the parameter's ``where:`` holds: outside it, the parameter is
    absent and its rows of data are dropped.
    """
    arr, present = parameter
    declared = program.parameters[name]
    valued = not all(isinstance(r, str) for r in declared.readings)
    if valued and not bool(present.all()):
        value = reading(declared, tables).value
        arr = _with_fill(arr.where(present, value), declared.dtype)
    if admitted is None:
        return arr
    return arr.where(admitted).transpose(*arr.dims)


def _with_fill(filled: xr.DataArray, dtype: str) -> xr.DataArray:
    """*filled* at its declared *dtype* where no row stays NaN."""
    if dtype in ("int", "bool") and not bool(filled.isnull().any()):
        return filled.astype(_EMPTY_DTYPES[dtype])
    return filled


def _check_value_dtype(
    name: str, declared: str, dtype: Any, what: str = "parameter"
) -> None:
    if str(dtype.kind) in _ACCEPTED_KINDS[declared]:
        return
    arrived = _kind_name(dtype)
    declarable = get_args(
        ms.DimensionDtype if what == "dimension" else ms.ParameterDtype
    )
    instead = (
        f"  Or declare what the data has: {{dtype: {arrived}}}"
        if arrived in declarable
        else f"  A {what} cannot declare '{arrived}': its dtype is one of {shown(declarable)}"
    )
    raise SpecDataError(
        f"{what} '{name}' is declared '{declared}' and its values arrived as '{arrived}'. "
        f"A declared dtype is a claim about the values, and it is checked here: the file says what "
        f"the values are, or the values are not attached.\n"
        f"  Cast the values to {declared}, if the declaration is what you meant\n"
        f"{instead}"
    )


def _kind_name(dtype: Any) -> str:
    """The declared-dtype name of *dtype*'s kind, or the dtype spelled out when no declaration has it."""
    return _KIND_NAMES.get(str(dtype.kind), str(dtype))
