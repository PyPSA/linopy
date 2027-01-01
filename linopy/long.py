"""
Long-form inputs.

:func:`from_long` pivots a long-form frame of key columns plus one value
column into a DataArray, :class:`Mapping` gives every label of a dimension
one label of another for :meth:`~linopy.expressions.LinearExpressionGroupby.sum`.
"""

from __future__ import annotations

import numbers
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl
from xarray import DataArray

from linopy.alignment import _as_index, _coords_to_dict
from linopy.constants import _warn_evolving_api
from linopy.types import CoordsLike


class ArrowStream(Protocol):
    """A table exporting the Arrow PyCapsule stream interface, e.g. a pyarrow Table or a DuckDB relation."""

    def __arrow_c_stream__(self, requested_schema: Any = None, /) -> Any: ...


Frame: TypeAlias = pl.DataFrame | pd.DataFrame
FrameLike: TypeAlias = Frame | ArrowStream
Column: TypeAlias = pl.Series | pd.Series
Missing: TypeAlias = Literal["refused", "absent"] | float

ZONED = "tz-aware datetime"
KIND_FAMILIES = {
    "b": "boolean",
    "i": "numeric",
    "u": "numeric",
    "f": "numeric",
    "M": "datetime",
    "m": "duration",
    "U": "string",
    "S": "string",
}
INFERRED_FAMILIES = {
    "empty": "string",
    "integer": "numeric",
    "floating": "numeric",
    "mixed-integer-float": "numeric",
    "decimal": "numeric",
    "timedelta": "duration",
    "datetime64": "datetime",
    "bytes": "string",
}
FAMILIES = frozenset({*KIND_FAMILIES.values(), "date", ZONED})


def _family(column: Column | pd.Index) -> str:
    """
    The dtype family of ``column``: numeric, datetime, tz-aware datetime,
    date, duration, string or boolean, a pandas categorical classified by
    its categories and an object column by its values.
    """
    dtype = column.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return _family(dtype.categories.rename(column.name))
    if isinstance(dtype, pd.DatetimeTZDtype):
        return ZONED
    if not isinstance(column, pl.Series) and column.dtype.kind == "O":
        typed = column.infer_objects()
        if typed.dtype.kind != "O":
            return _family(typed)
        inferred = pd.api.types.infer_dtype(column)
        return INFERRED_FAMILIES.get(inferred, inferred)
    if not isinstance(dtype, pl.DataType) and dtype.kind in KIND_FAMILIES:
        return KIND_FAMILIES[dtype.kind]
    if not isinstance(dtype, pl.DataType):
        raise TypeError(f"Column {column.name!r} has unsupported dtype {dtype}.")
    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return ZONED
    if isinstance(dtype, pl.Datetime):
        return "datetime"
    if isinstance(dtype, pl.Date):
        return "date"
    if isinstance(dtype, pl.Duration):
        return "duration"
    if dtype.is_numeric():
        return "numeric"
    if dtype == pl.Boolean:
        return "boolean"
    if dtype == pl.String or isinstance(dtype, pl.Categorical | pl.Enum):
        return "string"
    raise TypeError(f"Column {column.name!r} has unsupported dtype {dtype}.")


def _as_polars(index: pd.Index) -> pl.Series:
    if index.dtype == object:
        index = index.infer_objects()
    if isinstance(index, pd.DatetimeIndex) and index.tz is not None:
        return pl.Series(index.asi8).cast(pl.Datetime(index.unit, "UTC"))
    if _family(index) == "date":
        return pl.Series(index.to_numpy(dtype="datetime64[D]")).cast(pl.Date)
    return pl.Series(index.to_numpy())


def _to_numpy(column: Column) -> np.ndarray:
    """The values of ``column`` in numpy, tz-aware datetimes as timestamps of their zone."""
    if isinstance(column, pl.Series) and _family(column) == ZONED:
        return column.to_pandas().to_numpy()
    return column.to_numpy()


def _has_nulls(column: Column) -> bool:
    if isinstance(column, pl.Series):
        return column.null_count() > 0
    return bool(column.isna().any())


def _is_float_numpy(column: Column) -> bool:
    return isinstance(column.dtype, np.dtype) and column.dtype.kind == "f"


def _is_missing(value: Any) -> bool:
    """Whether ``value`` is a ``missing`` policy: "refused", "absent" or a number."""
    if isinstance(value, str):
        return value in ("refused", "absent")
    return isinstance(value, numbers.Real) and not isinstance(value, bool | np.bool_)


def _is_arrow_table(obj: Any) -> bool:
    """Whether ``obj`` exports the Arrow stream interface and is no frame, series or DataArray."""
    return not isinstance(obj, Frame | Column | DataArray) and hasattr(
        obj, "__arrow_c_stream__"
    )


def _as_frame(frame: FrameLike) -> Frame:
    """
    ``frame`` as a polars or pandas DataFrame, an Arrow stream read into
    polars. Raises for anything else, a series and a pandas frame with index
    levels or column levels.
    """
    if isinstance(frame, pd.DataFrame) and (
        frame.columns.nlevels > 1 or frame.index.names != [None]
    ):
        raise TypeError(
            "Expected flat columns and an unnamed index, call `reset_index()` "
            "to turn index levels into key columns."
        )
    if isinstance(frame, Frame):
        return frame
    expected = (
        "Expected a polars or pandas DataFrame or a table exporting the Arrow "
        f"stream interface, got {type(frame).__name__}."
    )
    if not _is_arrow_table(frame):
        raise TypeError(expected)
    try:
        return pl.DataFrame(frame)
    except pl.exceptions.PolarsError as err:
        raise TypeError(expected) from err


def _lookup(index: pd.Index, column: Column) -> pl.Series:
    """
    The positions of the values of ``column`` in the unique ``index``, null
    where a value is not in ``index``. ``column`` has no null values and the
    dtype family of ``index``; tz-aware datetimes match by instant, values
    of a mixed-type ``index`` by value.
    """
    if index.empty:
        return pl.Series(values=[None] * len(column), dtype=pl.Int64)
    if isinstance(column, pl.Series) and _family(index) not in FAMILIES:
        column = column.to_pandas()
    if isinstance(column, pd.Series):
        pos = pl.Series(index.get_indexer(column))
        return pos.set(pos == -1, None)
    if (
        isinstance(index, pd.RangeIndex)
        and index.step == 1
        and column.dtype.is_integer()
    ):
        pos = column.cast(pl.Int64, strict=False) - index.start
        return pos.set((pos < 0) | (pos >= len(index)), None)
    if _family(column) == ZONED:
        column = column.dt.convert_time_zone("UTC")
    lookup = _as_polars(index)
    key = column.cast(lookup.dtype, strict=False)
    if lookup.dtype != column.dtype:
        key = key.set(key.cast(column.dtype, strict=False).ne_missing(column), None)
    table = pl.DataFrame({"key": lookup, "pos": np.arange(len(index))})
    joined = key.to_frame("key").join(
        table, on="key", how="left", maintain_order="left"
    )
    return joined["pos"]


def _same_family(index: pd.Index, column: Column) -> bool:
    """
    Whether ``column`` has the dtype family of ``index``. An empty column
    has any, and a mixed-type one, or one on a mixed-type ``index``, is
    looked up by value.
    """
    return not len(column) or _alike(_family(column), _family(index))


def _alike(have: str, want: str) -> bool:
    """Whether dtype family ``have`` matches ``want``, any does a mixed or unknown one."""
    return have == want or not {have, want} <= FAMILIES


def _distinct(column: Column | pd.Index) -> list[Any]:
    """The distinct values of ``column`` in order of appearance, of its own type."""
    if isinstance(column, pl.Series):
        return column.unique(maintain_order=True).to_list()
    return column.unique().tolist()


def _strays(column: Column, pos: pl.Series) -> list[Any]:
    """The distinct values of ``column`` without a position, in order of appearance."""
    if not pos.null_count():
        return []
    missing = pos.is_null()
    if isinstance(column, pl.Series):
        return _distinct(column.filter(missing))
    return _distinct(column[missing.to_numpy()])


def _duplicated(frame: Frame, columns: Sequence[str]) -> list[Any]:
    """The distinct cells over ``columns`` that ``frame`` lists more than once, a cell over one column as its label."""
    if isinstance(frame, pl.DataFrame):
        twice = frame.select(columns).filter(pl.struct(columns).is_duplicated())
        cells = twice.unique(maintain_order=True).rows()
    else:
        twice = frame.loc[frame.duplicated(list(columns), keep=False), list(columns)]
        cells = list(twice.drop_duplicates().itertuples(index=False, name=None))
    return [c[0] for c in cells] if len(columns) == 1 else cells


def _ravel(positions: Sequence[pl.Series], shape: Sequence[int]) -> pl.Series:
    """The flat positions in a C-ordered array of ``shape`` of the per-axis ``positions``."""
    flat = pl.Series(np.zeros(len(positions[0]), dtype=np.int64))
    for pos, n in zip(positions, shape):
        flat = flat * n + pos.cast(pl.Int64)
    return flat


def _grid(
    flat: pl.Series, values: np.ndarray, size: int, fill: Any, dtype: npt.DTypeLike
) -> np.ndarray:
    """
    A new flat array of ``size`` holding ``values`` at the unique positions
    ``flat`` and ``fill`` elsewhere, of ``dtype`` if ``flat`` leaves a cell to
    fill and of the dtype of ``values`` otherwise.
    """
    if len(flat) < size:
        out = np.full(size, fill, dtype)
    elif flat.is_sorted():
        return values.copy()
    else:
        out = np.empty(size, values.dtype)
    out[flat.to_numpy()] = values
    return out


def _positions(index: pd.Index, column: Column) -> pl.Series:
    """
    The positions of the values of ``column`` in ``index``. Raises for null
    values, a dtype family other than the one of ``index``, values not in
    ``index`` and duplicate labels of ``index``.
    """
    if not index.is_unique:
        raise ValueError(
            f"Coordinates of dimension {index.name!r} have duplicate labels."
        )
    if _has_nulls(column):
        raise ValueError(f"Column {column.name!r} has null values.")
    if not _same_family(index, column):
        raise TypeError(
            f"Column {column.name!r} of dtype {column.dtype} does not match "
            f"the coordinates of dimension {index.name!r} of dtype {index.dtype}."
        )
    pos = _lookup(index, column)
    outside = _strays(column, pos)
    if outside:
        raise ValueError(
            f"Values {outside[:5]} of column {column.name!r} are "
            f"not in the coordinates of dimension {index.name!r}."
        )
    return pos.cast(pl.Int64)


def _flat(
    frame: Frame,
    keys: Sequence[str],
    coords: CoordsLike,
    strict: bool,
    hint: str = "",
    duplicate_hint: str = "",
) -> tuple[dict[Hashable, pd.Index], pl.Series, list[int], int]:
    """
    The flat positions of the key combinations of ``frame`` in the cube of
    ``coords`` over ``keys``, with the target indexes, the cube shape and size.
    Raises for duplicate key combinations and, if ``strict``, for key
    combinations of the cube missing from ``frame``.
    """
    target = {d: _as_index(v).rename(d) for d, v in _coords_to_dict(coords).items()}
    absent = [k for k in keys if k not in target]
    if absent:
        raise ValueError(
            f"Coords lack the dimensions {absent} of columns {list(keys)}."
        )
    shape = [len(target[k]) for k in keys]
    flat = _ravel([_positions(target[k], frame[k]) for k in keys], shape)
    if flat.n_unique() != len(flat):
        raise ValueError(f"Frame has duplicate keys over {list(keys)}{duplicate_hint}.")
    size = int(np.prod(shape))
    if strict and len(flat) < size:
        missing = np.ones(size, dtype=bool)
        missing[flat.to_numpy()] = False
        at = np.unravel_index(int(missing.argmax()), shape)
        first = [target[k][[i]].item() for k, i in zip(keys, at)]
        raise ValueError(
            f"Frame misses {int(missing.sum())} of {size} key combinations over "
            f"{list(keys)}, first {first}{hint}."
        )
    return target, flat, shape, size


def from_long(
    frame: FrameLike, coords: CoordsLike, missing: Missing = "refused"
) -> DataArray:
    """
    Pivot a long-form frame onto ``coords``.

    The columns of ``frame`` named after a dimension of ``coords`` are the key
    columns, exactly one other column is the value column. The result is
    named after the value column and spans the key dimensions only, in column
    order, with the full coordinates of ``coords``: ``missing`` says what a
    key combination not listed means. Dimensions of ``coords``
    without a key column are not part of the result, linopy broadcasts it over
    them where it is used.
    The result is the full cube over the key dimensions, a sparsely filled
    frame costs the memory of its cube.

    Parameters
    ----------
    frame : polars.DataFrame, pandas.DataFrame or Arrow table
        The long-form data, one row per key combination: key columns plus one
        value column, numeric without null values; NaN values are kept. A
        pandas frame needs an unnamed index, its keys are columns. Any other
        table exporting the Arrow stream interface, e.g. a pyarrow Table or a
        DuckDB relation, is read into polars.
    coords : list/dict/xarray.Coordinates
        The coordinates the keys are positioned in, e.g. ``var.coords`` of
        the variable the result is used with.
    missing : "refused", "absent" or float, default "refused"
        What a key combination missing from ``frame`` means, as a mathspec
        parameter's ``missing:`` says it: ``"refused"`` raises, ``"absent"``
        leaves the cell absent (NaN), a number is the value of the cell.

    Returns
    -------
    xarray.DataArray
        Float values over the key dimensions, named after the value column.

    Raises
    ------
    ValueError
        For no key column, not exactly one column besides the key columns (a
        misspelled key column counts as a second value column), null keys or
        values, duplicate keys, key combinations missing from ``frame``
        with ``missing="refused"``, keys outside ``coords``, key coordinates
        with duplicate labels and a ``missing`` other than ``"refused"``,
        ``"absent"`` or a number.
    TypeError
        For a frame other than a polars or pandas DataFrame or an Arrow table, a non-numeric
        value column and key dtype families (numeric, datetime, tz-aware
        datetime, date, duration, string, boolean) differing from the ones of
        ``coords``. Tz-aware keys match tz-aware coordinates by instant,
        whatever their time zone.

    Warns
    -----
    EvolvingAPIWarning
        :func:`from_long` is part of the newly-added long-form API; its signature and
        input format may change in minor releases. Silence with
        ``warnings.filterwarnings("ignore", message=r"^long-form:",
        category=linopy.EvolvingAPIWarning)``.

    Examples
    --------
    >>> import pandas as pd
    >>> import linopy
    >>> m = linopy.Model()
    >>> i = pd.RangeIndex(3, name="i")
    >>> ub = linopy.from_long(
    ...     pd.DataFrame({"i": [0, 2], "ub": [5.0, 7.0]}), coords=[i], missing=0
    ... )
    >>> ub.name
    'ub'
    >>> m.add_variables(upper=ub, coords=[i], name="x").upper.values
    array([5., 0., 7.])
    """
    _warn_evolving_api(
        "from_long",
        "long-form: from_long is a new API; its signature and input format may "
        "change in minor releases. Please share your use cases at "
        "https://github.com/PyPSA/linopy/issues. This warning fires once per "
        "session.",
    )
    frame = _as_frame(frame)
    if not _is_missing(missing):
        raise ValueError(
            f"`missing` is 'refused', 'absent' or a number, got {missing!r}."
        )
    dims = list(_coords_to_dict(coords))
    keys = [k for k in frame.columns if k in dims]
    if not keys:
        raise ValueError(f"Frame has no key column naming a dimension of {dims}.")
    values = [c for c in frame.columns if c not in dims]
    if len(values) != 1:
        raise ValueError(
            f"Frame needs exactly one value column besides the key columns "
            f"{keys} naming dimensions of {dims}, got {values}."
        )
    (value,) = values
    if _family(frame[value]) != "numeric":
        raise TypeError(
            f"Value column {value!r} has non-numeric dtype {frame[value].dtype}."
        )
    if _has_nulls(frame[value]) and not _is_float_numpy(frame[value]):
        raise ValueError(f"Value column {value!r} has null values.")
    target, flat, shape, size = _flat(
        frame,
        keys,
        coords,
        strict=missing == "refused",
        hint="; pass `missing=` to fill them",
    )
    fill = np.nan if missing == "absent" else missing
    data = frame[value].to_numpy().astype(float, copy=False)
    out = _grid(flat, data, size, fill, float)
    return DataArray(
        out.reshape(shape), coords=[target[k] for k in keys], dims=keys, name=value
    )


@dataclass(frozen=True, eq=False, init=False)
class Mapping:
    """
    A mapping gives every label of its subject one label of the dimension
    ``dim``, such as the bus of each generator, as a mathspec mapping does.

    Each row of ``frame`` gives the subject cell in the ``subject`` columns,
    each a coordinate of the dimension of the same name, its label in column
    ``dim``. A subject of several columns maps cells over several
    dimensions, such as the bus of each port of a link.
    ``expr.groupby(mapping).sum()`` adds each subject cell to its label, and
    :meth:`read` returns the label of each subject cell.

    Parameters
    ----------
    frame : polars.DataFrame, pandas.DataFrame or Arrow table
        One row per subject cell, exactly the ``subject`` columns and ``dim``.
        Any other table exporting the Arrow stream interface, e.g. a pyarrow
        Table or a DuckDB relation, is read into polars.
    subject : str or sequence of str
        Name of the subject column or columns, each a dimension of the
        expression the mapping is read on.
    dim : str
        Name of the column of labels, the dimension of the result.
    labels : pandas.Index, optional
        The labels of ``dim`` a sum spans, a label without a subject cell is
        zero. Without it, a sum spans the labels listed in ``frame``.
    missing : "refused" or "absent", default "refused"
        What a subject cell without a row means, as a mathspec mapping's
        ``missing:`` says it: ``"refused"`` raises where the mapping is read,
        ``"absent"`` leaves the cell out of a sum and absent in :meth:`read`.

    Raises
    ------
    ValueError
        For columns other than ``subject`` and ``dim``, a ``dim`` that is a
        subject column, null labels, labels outside ``labels``, a subject
        cell listed twice and a ``missing`` other than ``"refused"`` or
        ``"absent"``.

    Warns
    -----
    EvolvingAPIWarning
        :class:`Mapping` is part of the newly-added long-form API; its signature and
        input format may change in minor releases. Silence with
        ``warnings.filterwarnings("ignore", message=r"^long-form:",
        category=linopy.EvolvingAPIWarning)``.

    Examples
    --------
    >>> import pandas as pd
    >>> import linopy
    >>> m = linopy.Model()
    >>> link = pd.Index(["l0", "l1"], name="link")
    >>> port = pd.Index([0, 1], name="port")
    >>> p = m.add_variables(coords=[link, port], name="p")
    >>> ports = pd.DataFrame(
    ...     {
    ...         "link": ["l0", "l0", "l1", "l1"],
    ...         "port": [0, 1, 0, 1],
    ...         "bus": ["b0", "b1", "b1", "b0"],
    ...     }
    ... )
    >>> p.groupby(linopy.Mapping(ports, ["link", "port"], "bus")).sum().nterm
    2
    """

    frame: Frame
    subject: tuple[str, ...]
    dim: str
    labels: pd.Index | None = None
    missing: Literal["refused", "absent"] = "refused"

    def __init__(
        self,
        frame: FrameLike,
        subject: str | Sequence[str],
        dim: str,
        labels: pd.Index | None = None,
        missing: Literal["refused", "absent"] = "refused",
    ) -> None:
        _warn_evolving_api(
            "Mapping",
            "long-form: Mapping is a new API; its signature and input format may "
            "change in minor releases. Please share your use cases at "
            "https://github.com/PyPSA/linopy/issues. This warning fires once per "
            "session.",
        )
        subject = (subject,) if isinstance(subject, str) else tuple(subject)
        frame = _as_frame(frame)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "subject", subject)
        object.__setattr__(self, "dim", dim)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "missing", missing)
        if missing not in ("refused", "absent"):
            raise ValueError(f"`missing` is 'refused' or 'absent', got {missing!r}.")
        columns = list(frame.columns)
        if dim in subject:
            raise ValueError(
                f"Mapping subject and dim columns must differ, both are {dim!r}."
            )
        absent = [c for c in (*subject, dim) if c not in columns]
        if absent:
            raise ValueError(f"Mapping frame has no columns {absent}.")
        if len(columns) != len(subject) + 1:
            raise ValueError(
                f"Mapping frame must have exactly the columns {[*subject, dim]}, "
                f"got {columns}."
            )
        if _has_nulls(frame[dim]):
            raise ValueError(f"Mapping dim column {dim!r} has null values.")
        twice = _duplicated(frame, subject)
        if twice:
            raise ValueError(
                f"Mapping lists the subject cells {twice[:5]} over {list(subject)} "
                f"more than once; a mapping gives each subject cell one label "
                f"of {dim!r}. Use an incidence matrix with `@` to add a cell to "
                "several labels."
            )
        if labels is not None:
            _positions(labels.rename(dim), frame[dim])

    def _flat(
        self, coords: CoordsLike
    ) -> tuple[dict[Hashable, pd.Index], pl.Series, list[int], int]:
        """The positions of the subject cells of ``frame`` in ``coords``, refusing an unlisted cell unless ``missing="absent"``."""
        return _flat(
            self.frame,
            self.subject,
            coords,
            strict=self.missing == "refused",
            hint="; pass `missing='absent'` to leave them out",
        )

    def read(self, coords: CoordsLike) -> DataArray:
        """
        The label of ``dim`` of each subject cell over the subject dims of
        ``coords``, of the dtype of the ``dim`` column. With
        ``missing="absent"`` an unlisted cell is absent: NaN, or NaT for
        datetime labels, with integer labels read as floats.

        Examples
        --------
        >>> import pandas as pd
        >>> import linopy
        >>> gen = pd.Index(["g0", "g1"], name="gen")
        >>> frame = pd.DataFrame({"gen": ["g1", "g0"], "bus": ["b1", "b0"]})
        >>> linopy.Mapping(frame, "gen", "bus").read([gen]).values
        array(['b0', 'b1'], dtype=object)
        """
        target, flat, shape, size = self._flat(coords)
        values = _to_numpy(self.frame[self.dim])
        if len(flat) == size:
            out = np.empty_like(values)
            out[flat.to_numpy()] = values
        else:
            series = pd.Series(values, index=flat.to_numpy())
            out = series.reindex(pd.RangeIndex(size)).to_numpy()
        return DataArray(
            out.reshape(shape),
            coords=[target[s] for s in self.subject],
            dims=self.subject,
            name=self.dim,
        )
