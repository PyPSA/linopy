"""
Attach user data to a mathspec program.

The language fixes three attachment rules and this module enforces them: a
dimension's members come only from the source keyed by the dimension's
name, their order is the source's order and is never sorted, and a
parameter or relation source is read for values, never for labels. Parameters
are resolved from ``sources`` on demand and aligned onto the master
coordinates without copying an already aligned array. A coordinate a table
leaves out is a missing row, and the parameter's ``missing:`` says what it
means: refused, absent (NaN) or a value. A
parameter with a ``where:`` is absent outside it, whatever its ``missing:``.
A NaN in a grid (a DataArray or a Dataset variable) is a missing row too,
while a table says a row is missing by leaving it out. Read leaves a missing
row a hole, and :func:`fill` applies ``missing:``.

Each kind of data takes one shape, and anything else is refused rather than
guessed at. A table is a pandas or polars DataFrame, or a table exporting the
Arrow stream interface read into polars once, carrying its labels in
columns named after the dimensions or roles, never in its index, and no
column beyond those it is read for. A grid is a DataArray over the declared
dimensions. A dimension is a flat sequence of unique labels. A dimension with
members is a table of the tuples it lists, one column per member, and its
labels are the positions 0..n-1 of the tuples in the table's order, each
member's labels carried beside them as the auxiliary coordinate
:func:`aux_names` gives it; a table over it carries the member columns in its
place. An alias has the labels of its dimension and reads none. Each of the
two implies a relation of its name, whose rows are its labels.
"""

from __future__ import annotations

import difflib
import functools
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
from typing import Any, NamedTuple, cast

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
    spelled,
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
    Attach *sources* to *program*: master coordinates and relations now, parameters on demand.

    Parameters
    ----------
    program
        The lowered spec: ``mathspec.to_spec(spec).expand("piecewise").program``.
    sources
        Data keyed by declared name. Any mapping works: membership is
        read off ``keys()``, never by iterating, and values by key. An
        ``xr.Dataset`` is read the way ``store=True`` writes
        ``model.parameters``: its indexes are dimension sources, its data
        variables parameters and relations.

    Raises
    ------
    SpecDataError
        A program reading what it does not build (``given:``), a reached
        dimension or a relation with no source, a duplicated dimension
        member, or a relation breaking the rules a map has.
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
    relations = _relations(program, sources, keys, coords, placed)
    return Attached(program, coords, relations, sources, keys)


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
    relations
        By relation name, its rows checked against the master coordinates.
    sources
        The caller's data, read by key on demand, one ``__getitem__`` per read,
        an Arrow table only on its first, into polars.
    keys
        The keys of ``sources``, read once at attach time.
    """

    program: ms.Program
    coords: Mapping[str, pd.Index]
    relations: Mapping[str, Table]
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
    def tuples(self) -> dict[str, Table]:
        """The relation each dimension with members implies, by its name."""
        return member_tables(self.program, self.relations)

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

    Its indexes are dimension sources and its data variables parameters. A
    relation of one key and one value column is stored as its value column
    over the key's dimension, NaN where a label is unmapped, and is read back
    into its rows, its values at the dtype of the dimension they label, which
    the NaN of an unmapped label turns to float. Any other relation variable
    stays as it is and is refused. A dimension with members is read back
    into its member columns off the auxiliary coordinates beside it, and so
    is a relation column over it.
    """
    out: dict[str, Any] = {str(k): v for k, v in data.indexes.items()}
    out.update({str(k): v for k, v in data.data_vars.items()})
    over = members(program)
    tables = {dim: _member_table(data, dim, over[dim]) for dim in over if dim in out}
    for name, rel in program.relations.items():
        if name not in out or name in program.dimensions:
            continue
        if len(rel.key) != 1 or len(rel.values) != 1:
            continue
        (key,), (value,) = rel.key, rel.values
        if out[name].dims == (rel.dim(key),):
            rows = out[name].to_series().dropna().rename(value)
            if (into := out.get(rel.dim(value))) is not None:
                rows = rows.astype(into.dtype)
            out[name] = member_columns(rows.rename_axis(key).reset_index(), tables)
    return out | tables


def _member_table(data: xr.Dataset, dim: str, over: Sequence[str]) -> pd.DataFrame:
    """The member labels of each label of *dim*, one column per member, read off the auxiliary coordinates of *data* along it and indexed by the label."""
    named = aux_names(dim, over)
    lacking = [n for n in named.values() if n not in data.coords]
    if lacking:
        raise SpecDataError(
            f"the Dataset holds the dimension '{dim}' without the coordinate(s) {lacking} "
            f"along it. '{dim}' lists the members {list(over)} and is labelled by the "
            f"position of each tuple, so only those coordinates say which tuple a label "
            f"stands for; model.parameters keeps them beside '{dim}'."
        )
    labels = {member: data.coords[n].values for member, n in named.items()}
    return pd.DataFrame(labels, index=data.indexes[dim].rename(None))


def member_columns(
    rows: pd.DataFrame, tables: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """*rows* with each column named after a dimension in *tables* as one column per member in its place, read off the row of its table each label indexes."""
    for column in tables.keys() & set(rows.columns):
        at = rows[column].to_numpy()
        labels = tables[column].reindex(at).set_axis(rows.index)
        rows = rows.drop(columns=column).join(labels)
    return rows


def aux_names(dim: str, over: Iterable[str]) -> dict[str, str]:
    """The name of the auxiliary coordinate carrying the labels of each member in *over* along the dimension *dim* that lists them, by member."""
    return {member: f"{dim}.{member}" for member in over}


def member_tables(
    program: ms.Program, relations: Mapping[str, Table]
) -> dict[str, Table]:
    """The relation each dimension with members implies, by its name."""
    return {dim: relations[dim] for dim in members(program)}


def member_coords(
    tuples: Tuples, dims: Iterable[Hashable]
) -> dict[str, tuple[str, np.ndarray]]:
    """The member labels of each of *dims* that lists members, as auxiliary coordinates along it, read off its relation in *tuples*."""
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
    declared = {*program.parameters, *program.dimensions, *program.relations}
    unsupplied = sorted(declared.difference(keys))
    typos = {
        k: near[0]
        for k in sorted(keys.difference(declared))
        if (near := difflib.get_close_matches(k, unsupplied, n=1, cutoff=0.6))
    }
    if not typos:
        return
    warnings.warn(
        f"source key(s) {shown(sorted(typos))} name neither a parameter, a dimension nor "
        f"a relation this spec declares, and read like a typo: "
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
    sections = (p.parameters, p.variables, p.constraints, p.relations)
    return {d for section in sections for decl in section.values() for d in decl.dims}


def _master_coords(
    program: ms.Program, sources: Mapping[str, Any], keys: frozenset[str]
) -> tuple[dict[str, pd.Index], dict[str, dict[str, pl.Series]]]:
    """
    The labels of each dimension the sources give or the spec reaches, and
    the position in each member of each tuple a dimension with members lists.

    A dimension is read before an alias of it, and both before a dimension
    that lists them as members. An alias and a dimension with members are
    reached by the relation each implies.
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
                f"{_tuple_shapes(declared.over) if declared.over else _DIMENSION_SHAPES}. "
                f"The index is what says which labels exist, and without "
                f"one a mistyped label is indistinguishable from a new one. "
                + ("" if declared.over else _UNIQUE_HINT.format(dim=dim))
            )
        elif declared.over:
            coords[dim], placed[dim] = _tuples(dim, sources[dim], declared, coords)
        elif dim in keys:
            coords[dim] = _index(dim, sources[dim], declared)
    return coords, placed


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
        f"a pandas or polars DataFrame with exactly the columns {list(over)}, one row per "
        f"tuple, or a pandas MultiIndex with those level names"
    )


def _tuples(
    dim: str, obj: Any, declared: ms.Dimension, coords: Mapping[str, pd.Index]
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
            f"{what} lists the members {list(over)}, so its labels are the tuples its table "
            f"lists, and it arrived as {type(obj).__name__}. Pass {_tuple_shapes(over)}."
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
            f"'{dim}', so each row of its table appears once."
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
            f"dimension '{dim}' lists {shown(twice)} more than once. A dimension's members are a set: "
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
# relations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    """
    A relation's rows in the order the data gives them: per role of the
    declaration, the position of each row's label in the role's dimension,
    one row per key tuple.

    The rows are the relation: a bare relation is never laid out as a grid
    over its key, which for two columns over one dimension is that dimension
    squared. A role's labels are its dimension's, taken at the positions
    through :meth:`labels`, and a value column reads over the key's
    dimensions through :meth:`column`.
    """

    declared: ms.Relation
    positions: Mapping[str, pl.Series] = field(compare=False, repr=False)
    coords: Mapping[str, pd.Index]
    at: pl.Series = field(compare=False, repr=False)
    _columns: dict[str, xr.DataArray] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

    def __len__(self) -> int:
        return len(self.at)

    @property
    def key_dims(self) -> list[str]:
        return [self.declared.dim(role) for role in self.declared.key]

    def labels(self, role: str) -> pd.Index:
        """The label of each row in *role*, from the coordinates of its dimension."""
        index = self.coords[self.declared.dim(role)]
        return index.take(self.positions[role].to_numpy())

    def column(self, role: str) -> xr.DataArray:
        """The value column *role* over the key's dimensions, NaN where the key has no row."""
        if role not in self._columns:
            values = self.labels(role).to_numpy()
            self._columns[role] = _scattered(self.at, values, self._on_key)
        return self._columns[role]

    def tuple_at(self, row: int) -> tuple[Any, ...]:
        """The labels of the value columns at *row*: for the relation a dimension with members implies, the tuple its label *row* stands for."""
        roles = self.declared.values
        index = [self.coords[self.declared.dim(role)] for role in roles]
        at = [self.positions[role][int(row)] for role in roles]
        return tuple(i.take([p]).tolist()[0] for i, p in zip(index, at))

    @functools.cached_property
    def member_coords(self) -> dict[str, tuple[str, np.ndarray]]:
        """The labels of each value column as an auxiliary coordinate along the key, named by :func:`aux_names`: for the relation a dimension with members implies, its member coordinates."""
        (dim,) = self.key_dims
        named = aux_names(dim, self.declared.values)
        return {
            name: (dim, self.labels(role).to_numpy()) for role, name in named.items()
        }

    @functools.cached_property
    def defined(self) -> xr.DataArray:
        """Where the relation has a row, over the key's dimensions."""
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


def _relations(
    program: ms.Program,
    sources: Mapping[str, Any],
    keys: frozenset[str],
    coords: Mapping[str, pd.Index],
    placed: Mapping[str, Mapping[str, pl.Series]],
) -> dict[str, Table]:
    declared = program.dimensions
    out: dict[str, Table] = {
        name: _implied(rel, coords, placed.get(name))
        for name, rel in program.relations.items()
        if name in declared
    }
    tuples = member_tables(program, out)
    for name, rel in program.relations.items():
        if name in declared:
            continue
        columns = _role_columns(name, rel, tuples)
        if name not in keys:
            raise SpecDataError(
                f"no data provided for relation '{name}'. Pass it under key '{name}' as "
                f"{_relation_shapes(columns)}, with a row for each key tuple it holds and "
                f"none for one it does not."
            )
        rows = _relation_rows(name, columns, sources[name])
        positions, at = _check_relation(rows, name, rel, coords, tuples)
        out[name] = Table(rel, positions, coords, at)
        _refuse_unmapped(name, out[name], tuples)
    return out


def _implied(
    rel: ms.Relation,
    coords: Mapping[str, pd.Index],
    placed: Mapping[str, pl.Series] | None,
) -> Table:
    """
    The relation an alias or a dimension with members implies: a row for each
    of its labels, in their order, which sends an alias label to itself and a
    tuple to each of its member labels, at the positions *placed* holds.
    """
    (dim,) = rel.key
    labels = coords[dim]
    at = pl.Series(np.arange(len(labels)))
    positions = {dim: at}
    for role in rel.values:
        known = coords[rel.dim(role)]
        own = pl.Series(known.get_indexer(labels)) if placed is None else placed[role]
        positions[role] = own.cast(pl.Int64)
    return Table(rel, positions, coords, at)


def _role_columns(name: str, rel: ms.Relation, tuples: Tuples) -> list[str]:
    """The columns the table of relation *name* carries, role by role: the members of a dimension with members in its place."""
    flat: list[str] = []
    for role in rel.roles:
        dim = rel.dim(role)
        flat += tuples[dim].declared.values if dim in tuples else (role,)
    renamed = [r for r in rel.roles if rel.dim(r) in tuples and r != rel.dim(r)]
    if renamed or len(set(flat)) != len(flat):
        raise SpecDataError(
            f"relation '{name}' has the columns {list(rel.roles)}, and linopy reads a column "
            f"over a dimension with members from the member columns in its place, which "
            f"gives the columns {flat}. A column so read has the name of its dimension, and "
            f"no other column has the name of a member."
        )
    return flat


def _relation_shapes(columns: Sequence[str]) -> str:
    return f"a pandas or polars DataFrame with exactly the columns {list(columns)}"


def _named(roles: Sequence[Any]) -> str:
    return repr(roles[0]) if len(roles) == 1 else repr(tuple(roles))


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


def _relation_rows(name: str, columns: list[str], obj: Any) -> Frame:
    """*obj* as the relation's rows, with exactly its *columns*."""
    if isinstance(obj, pl.DataFrame):
        _check_table(f"relation '{name}'", obj, columns)
        return obj.select(columns)
    if not isinstance(obj, pd.DataFrame):
        raise SpecDataError(
            f"relation '{name}': cannot read rows out of {type(obj).__name__}; pass "
            f"{_relation_shapes(columns)}, one row per key tuple."
        )
    _check_table(f"relation '{name}'", obj, columns)
    return obj[columns].reset_index(drop=True)


def _check_relation(
    rows: Frame,
    name: str,
    rel: ms.Relation,
    coords: Mapping[str, pd.Index],
    tuples: Tuples,
) -> tuple[dict[str, pl.Series], pl.Series]:
    """Refuse a null, a label its dimension lacks or a key tuple taking two rows; the position of each row's label per role and the flat position of its key tuple."""
    key = list(rel.key)
    keyed = _label_columns(key, tuples)
    for column in rows.columns:
        holes = _holes(rows[column])
        if holes.any():
            nulls = _rows_at(rows, keyed, holes)[:5]
            raise SpecDataError(
                f"relation '{name}' carries {int(holes.sum())} row(s) with a null in "
                f"'{column}': {coordinates_shown(keyed, nulls, tuples)}. A relation is partial by "
                f"leaving a row out, not by a null in it: drop the row and the key is "
                f"unmapped, which is what every operator reading the relation already "
                f"means by it."
            )
    positions = {}
    what = f"relation '{name}'"
    for role in rel.roles:
        dim = rel.dim(role)
        if dim in tuples:
            positions[role] = _tuple_positions(what, dim, rows, tuples[dim])
            continue
        pos, strays = _looked_up(what, dim, rows[role], coords[dim])
        _refuse_stray_labels(strays, name, rel, role, coords)
        positions[role] = pos
    axes = [coords[rel.dim(role)] for role in key]
    at = _ravel([positions[role] for role in key], [len(i) for i in axes])
    if at.n_unique() != len(at):
        dims = [rel.dim(role) for role in key]
        twice = [
            tuple(spelled(d, v, tuples) for d, v in zip(dims, row))
            for row in _coordinates_of(_repeated(at), axes)
        ]
        labels = twice if len(key) > 1 else [k for (k,) in twice]
        raise SpecDataError(
            f"relation '{name}' maps {len(labels)} {_named(key)} label(s) more than once: "
            f"{shown(labels)}. A relation has one row per key tuple, so each label it maps "
            f"takes exactly one row."
        )
    return positions, at


def _refuse_stray_labels(
    strays: list[Any],
    name: str,
    rel: ms.Relation,
    role: str,
    coords: Mapping[str, pd.Index],
) -> None:
    if not strays:
        return
    dim = rel.dim(role)
    known = coords[dim]
    if role in rel.key:
        raise SpecDataError(
            f"relation '{name}' maps {shown(strays)}, which are not labels of '{dim}'. "
            f"'{dim}' takes its labels from sources['{dim}'], and they are "
            f"{shown(known.tolist(), 8)}. A map maps the labels that exist: a key matching "
            f"none of them would place its terms nowhere, so it is a typo on one side or a label "
            f"missing from the other."
        )
    raise SpecDataError(
        f"relation '{name}' has value(s) that are not '{dim}' labels: "
        f"{shown(strays)}. Every value must be a declared '{dim}' label, otherwise "
        f"a sum through {name} drops those terms in the join that places them, and the "
        f"model builds and solves without them."
    )


def _refuse_unmapped(name: str, table: Table, tuples: Tuples) -> None:
    """Refuse a ``missing: refused`` relation lacking a key tuple, a keyed one naming the first few."""
    rel = table.declared
    grid = int(np.prod([len(table.coords[d]) for d in table.key_dims]))
    lacking = grid - len(table)
    if rel.missing != "refused" or not lacking:
        return
    first = (
        f", the first at {first_coordinates(~table.defined, 3, tuples)}"
        if rel.values
        else ""
    )
    raise SpecDataError(
        f"relation '{name}' has no row for {lacking} {_named(rel.key)} label(s){first}. "
        f"Every key tuple needs a row, or the relation declares missing: absent."
    )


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
    """*obj* checked as the data of parameter *name*, and the call laying it out on *coords*; *tuples* holds the relation of each of its dimensions with members."""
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
            _refuse_strangers(name, d, strangers, coords[d])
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
        over = list(tuples[dim].declared.values)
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
                f"in its table, and a position alone may stand for another tuple. Carry "
                f"the member labels as the coordinates {named} along '{dim}', as a built "
                f"model does, stack the array over {over}, or pass a table."
            )
        at = _tuple_positions(f"parameter '{name}'", dim, frame, tuples[dim])
        arr = arr.drop_vars(stale).assign_coords({dim: at.to_numpy()})
    return arr


def _label_columns(dims: Sequence[str], tuples: Tuples) -> list[str]:
    """The label columns a table over *dims* carries: the members of a dimension with members in its place."""
    return [
        c for d in dims for c in (tuples[d].declared.values if d in tuples else (d,))
    ]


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
    """
    A table of rows, one column per dim and the values under the parameter's name.

    A coordinate the table leaves out is a missing row; a row holding no value
    is refused, since it says the coordinate exists and denies it at once. A
    dimension with members is read off its member columns, and a row at a
    tuple it does not list is refused.
    """
    dims = declared.dims
    labelled = _label_columns(dims, tuples)
    _check_table(f"parameter '{name}'", df, [*labelled, name])
    for d in labelled:
        unlabelled = _holes(df[d])
        if unlabelled.any():
            raise SpecDataError(
                f"parameter '{name}' carries {int(unlabelled.sum())} row(s) with a null label "
                f"in '{d}': {coordinates_shown(labelled, _rows_at(df, labelled, unlabelled)[:3], tuples)}. A row "
                f"without a label belongs to no coordinate: drop it, or supply the label."
            )
    holes = _holes(df[name])
    if holes.any():
        raise SpecDataError(
            f"parameter '{name}' carries {int(holes.sum())} row(s) with no value, null or NaN: "
            f"{coordinates_shown(labelled, _rows_at(df, labelled, holes)[:3], tuples)}. In a table the absence "
            f"of a value is the absence of the row, and such a row says the coordinate exists and "
            f"denies it in the same breath. Drop those rows, or supply the values."
        )
    column = df[name]
    if isinstance(column.dtype, pl.Decimal):
        column = column.cast(pl.Float64)
    values = column.to_numpy()
    if not len(values):
        values = values.astype(_EMPTY_DTYPES[declared.dtype])
    _check_value_dtype(name, declared.dtype, values.dtype)
    onto = {d: coords[d] for d in dims}
    positions = []
    what = f"parameter '{name}'"
    for d in dims:
        if d in tuples:
            positions.append(_tuple_positions(what, d, df, tuples[d]))
            continue
        pos, strays = _looked_up(what, d, df[d], onto[d])
        _refuse_strangers(name, d, strays, onto[d])
        positions.append(pos)
    at = _ravel(positions, [len(i) for i in onto.values()])
    if at.n_unique() != len(at):
        _refuse_duplicate_rows(name, at, onto, tuples)
    return functools.partial(_on_grid, at, values, onto)


def _tuple_positions(what: str, dim: str, df: Frame, table: Table) -> pl.Series:
    """The position in *dim* of the tuple each row of *df* names in its member columns, refusing one *dim* does not list."""
    over = table.declared.values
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
            f"entry over '{dim}' has a row only at a tuple its table lists. Drop the rows, or "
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
    name: str, at: pl.Series, onto: Mapping[str, pd.Index], tuples: Tuples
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
        f"parameter '{name}' has more than one row for a coordinate: {shown}. A parameter is a "
        f"function of its dims, so which value applies is undefined; aggregate the source to one "
        f"row per {list(onto)} before attaching it."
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
    name: str, dim: str, strangers: list[Any], known: pd.Index
) -> None:
    if not strangers:
        return
    raise SpecDataError(
        f"parameter '{name}' has label(s) in dimension '{dim}' that are not coordinates of it: "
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
    one reading for every row, and over the key of the ``by:`` relation under
    a reading per label, so each broadcasts against the parameter.
    """

    value: xr.DataArray
    refused: xr.DataArray
    absent: xr.DataArray


def reading(declared: ms.Parameter, relations: Mapping[str, Table]) -> Reading:
    """What a missing row of *declared* reads as, a label of its ``by:`` relation choosing the reading where its ``missing:`` reads by label."""
    missing = declared.missing
    if isinstance(missing, ms.MissingBy):
        labels = relations[missing.by].column(missing.column)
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
    relations: Mapping[str, Table],
    admitted: xr.DataArray | None = None,
) -> xr.DataArray:
    """
    The values of *parameter* with its missing rows reading the way *program* declares *name* ``missing:``.

    *parameter* is what :meth:`Attached.read` returns, so
    ``fill(attached.program, name, attached.read(name), attached.relations)``
    reads a parameter filled. *relations* give the label a reading per label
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
        value = reading(declared, relations).value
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
    raise SpecDataError(
        f"{what} '{name}' is declared '{declared}' and its values arrived as '{arrived}'. "
        f"A declared dtype is a claim about the values, and it is checked here: the file says what "
        f"the values are, or the values are not attached.\n"
        f"  Cast the values to {declared}, if the declaration is what you meant\n"
        f"  Or declare what the data has: {{dtype: {arrived}}}"
    )


def _kind_name(dtype: Any) -> str:
    """The declared-dtype name of *dtype*'s kind, or the dtype spelled out when no declaration has it."""
    return _KIND_NAMES.get(str(dtype.kind), str(dtype))
