#!/usr/bin/env python3
"""
Linopy common module.

This module contains commonly used functions.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping, Sequence
from functools import cached_property, reduce, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar
from warnings import warn

import numpy as np
import pandas as pd
import polars as pl
from numpy import nan, signedinteger
from numpy.typing import DTypeLike
from xarray import DataArray, Dataset, apply_ufunc, broadcast
from xarray import align as xr_align
from xarray.core import indexing
from xarray.namedarray.utils import is_dict_like

from linopy.alignment import _as_index
from linopy.config import options
from linopy.constants import (
    SIGNS,
    SIGNS_alternative,
    SIGNS_pretty,
    sign_replace_dict,
)
from linopy.types import (
    CONSTANT_TYPES,
    SideLike,
)

if TYPE_CHECKING:
    from linopy.constraints import Constraint
    from linopy.expressions import LinearExpression, QuadraticExpression
    from linopy.variables import Variable


def maybe_replace_sign(sign: str) -> str:
    """
    Replace the sign with an alternative sign if available.

    Parameters
    ----------
        sign (str): The sign to be replaced.

    Returns
    -------
        str: The replaced sign.

    Raises
    ------
        ValueError: If the sign is not in the available signs.
    """
    if sign in SIGNS_alternative:
        return sign_replace_dict[sign]
    elif sign in SIGNS:
        return sign
    else:
        raise ValueError(f"Sign {sign} not in {SIGNS} or {SIGNS_alternative}")


def maybe_replace_signs(sign: DataArray, allow_null: bool = False) -> DataArray:
    """
    Replace signs with alternative signs if available.

    Parameters
    ----------
        sign (np.ndarray): The signs to be replaced.
        allow_null (bool): Whether to keep null entries, e.g. absent rows.

    Returns
    -------
        np.ndarray: The replaced signs.
    """
    values = sign.values
    stored = values[tuple(slice(None) if s else slice(1) for s in values.strides)]
    is_str = values.dtype.kind == "U"
    candidates = stored.ravel() if is_str else pd.unique(stored.ravel())
    other = candidates[~np.isin(candidates, list(SIGNS))]
    if allow_null:
        other = other[pd.notna(other)]
    if not other.size:
        return sign
    data = values.astype(object)
    for alternative in pd.unique(other):
        data[values == alternative] = maybe_replace_sign(alternative)
    return sign.copy(data=data.astype(str) if is_str else data)


def format_string_as_variable_name(name: Hashable) -> str:
    """
    Format a string to a valid python variable name.

    Parameters
    ----------
        name (str): The name to be converted.

    Returns
    -------
        str: The formatted name.
    """
    return str(name).replace(" ", "_").replace("-", "_")


# TODO: rename to to_pandas_dataframe
def to_dataframe(
    ds: Dataset,
    mask_func: Callable[[dict[Hashable, np.ndarray]], pd.Series] | None = None,
) -> pd.DataFrame:
    """
    Convert an xarray Dataset to a pandas DataFrame.

    This is an memory efficient alternative implementation to the built-in `to_dataframe` method, which
    does not create a multi-indexed DataFrame.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to convert to a DataFrame.
    """
    data = broadcast(ds)[0]
    datadict = {k: v.values.reshape(-1) for k, v in data.items()}

    if mask_func is not None:
        mask = mask_func(datadict)
        for k, v in datadict.items():
            datadict[k] = v[mask]

    return pd.DataFrame(datadict, copy=False)


def check_has_nulls(df: pd.DataFrame, name: str) -> None:
    any_nan = df.isna().any()
    if any_nan.any():
        fields = ", ".join(df.columns[any_nan].to_list())
        raise ValueError(f"Fields {name} contains nan's in field(s) {fields}")


def to_polars(ds: Dataset, **kwargs: Any) -> pl.DataFrame:
    """
    Convert an xarray Dataset to a polars DataFrame.

    This is an memory efficient alternative implementation
    of `to_dataframe`.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to convert to a DataFrame.
    kwargs : dict
        Additional keyword arguments to be passed to the
        DataFrame constructor.
    """
    data = broadcast(ds)[0]
    return pl.DataFrame({k: v.values.reshape(-1) for k, v in data.items()}, **kwargs)


def check_has_nulls_polars(df: pl.DataFrame, name: str = "") -> None:
    """
    Checks if the given DataFrame contains any null or NaN values and raises a ValueError if it does.

    Args:
    ----
        df (pl.DataFrame): The DataFrame to check for null or NaN values.
        name (str): The name of the data container being checked.

    Raises:
    ------
        ValueError: If the DataFrame contains null or NaN values,
        a ValueError is raised with a message indicating the name of the constraint and the fields containing null/NaN values.
    """
    # Check for null values in all columns
    has_nulls = df.select(pl.col("*").is_null().any())
    null_columns = [col for col in has_nulls.columns if has_nulls[col][0]]

    # Check for NaN values only in numeric columns (avoid enum/categorical columns)
    numeric_cols = [
        col for col, dtype in zip(df.columns, df.dtypes) if dtype.is_numeric()
    ]

    nan_columns = []
    if numeric_cols:
        has_nans = df.select(pl.col(numeric_cols).is_nan().any())
        nan_columns = [col for col in has_nans.columns if has_nans[col][0]]

    invalid_columns = list(set(null_columns + nan_columns))
    if invalid_columns:
        raise ValueError(f"{name} contains nan's in field(s) {invalid_columns}")


def filter_nulls_polars(df: pl.DataFrame) -> pl.DataFrame:
    """
    Filter out rows containing "empty" values from a polars DataFrame.

    Args:
    ----
        df (pl.DataFrame): The DataFrame to filter.

    Returns:
    -------
        pl.DataFrame: The filtered DataFrame.
    """
    cond = []
    varcols = [c for c in df.columns if c.startswith("vars")]
    if varcols:
        cond.append(reduce(operator.or_, [pl.col(c).ne(-1) for c in varcols]))
    if "coeffs" in df.columns:
        cond.append(pl.col("coeffs").ne(0))
    if "labels" in df.columns:
        cond.append(pl.col("labels").ne(-1))

    cond = reduce(operator.and_, cond)  # type: ignore[arg-type]
    return df.filter(cond)


def group_terms_polars(df: pl.DataFrame) -> pl.DataFrame:
    """
    Groups terms in a polars DataFrame.

    Args:
    ----
        df (pl.DataFrame): The input DataFrame containing the terms.

    Returns:
    -------
        pl.DataFrame: The DataFrame with grouped terms.

    """
    varcols = [c for c in df.columns if c.startswith("vars")]
    agg_list = [pl.col("coeffs").sum().alias("coeffs")]
    for col in set(df.columns) - set(["coeffs", "labels", *varcols]):
        agg_list.append(pl.col(col).first().alias(col))

    by = [c for c in ["labels"] + varcols if c in df.columns]
    df = df.group_by(by, maintain_order=True).agg(agg_list)
    return df


def maybe_group_terms_polars(df: pl.DataFrame) -> pl.DataFrame:
    """
    Group terms only if there are duplicate (labels, vars) pairs.

    This avoids the expensive group_by operation when terms already
    reference distinct variables (e.g. ``x - y`` has ``_term=2`` but
    no duplicates). When skipping, columns are reordered to match the
    output of ``group_terms_polars``.
    """
    varcols = [c for c in df.columns if c.startswith("vars")]
    keys = [c for c in ["labels"] + varcols if c in df.columns]
    key_count = df.select(pl.struct(keys).n_unique()).item()
    if key_count < df.height:
        return group_terms_polars(df)
    # Match column order of group_terms (group-by keys, coeffs, rest)
    rest = [c for c in df.columns if c not in keys and c != "coeffs"]
    return df.select(keys + ["coeffs"] + rest)


def save_join(*dataarrays: DataArray, fill_dtype: DTypeLike | None = None) -> Dataset:
    """
    Join multiple xarray Dataarray's to a Dataset and warn if coordinates are not equal.

    If ``fill_dtype`` is given, values filled in by an outer join are set to -1
    and the arrays are cast to that dtype (used for integer label arrays).
    """
    try:
        arrs = xr_align(*dataarrays, join="exact")
    except ValueError:
        warn(
            "Coordinates across variables not equal. Perform outer join.",
            UserWarning,
        )
        arrs = xr_align(*dataarrays, join="outer")
        if fill_dtype is not None:
            arrs = tuple([ds.fillna(-1).astype(fill_dtype) for ds in arrs])
    return Dataset({ds.name: ds for ds in arrs})


def assign_fields(ds: Dataset, **fields: Any) -> Dataset:
    """
    Assign data variables to a Dataset, replacing existing ones wholesale.

    Unlike :meth:`xarray.Dataset.assign`, a replaced variable is dropped
    before the new one is added, so the new value never aligns against
    the old one (e.g. a ``_term`` dimension may change size).
    """
    remainders = [k for k in ds if k not in fields]
    return Dataset({**ds[remainders], **fields}, attrs=ds.attrs)


def _as_renamed_index(values: Any, name: Hashable, context: str) -> pd.Index:
    """
    Convert coordinate-like values to a pandas Index named ``name``.

    The dimension name is authoritative: a passed Index or DataArray with a
    different (or missing) name is renamed to ``name``, like
    :meth:`xarray.Dataset.assign_coords` does for keyword-assigned coords.
    """
    try:
        index = _as_index(values)
        if index.name != name:
            index = index.rename(name)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"New coordinates for dimension '{name}' on {context} must be "
            f"index-like, got {type(values).__name__}: {values!r}."
        ) from e
    return index


def validate_coords_reassignment(
    sizes: Mapping[str, int], coords: Mapping[str, Any], context: str
) -> dict[str, pd.Index]:
    """
    Validate values-only coordinate reassignment and convert the new values.

    Single-sourced per-item invariants for coordinate reassignment, used by
    the Dataset-backed (:func:`reassign_coords`) and the
    CSR-backed (``CSRStore``) paths alike, so every entry point is safe
    on its own. Model-level aggregate checks (dimension exists somewhere in
    the model, consistent lengths across containers) live on top of this.

    The keyword key is authoritative: values converted to an Index with a
    different (or missing) name are renamed to the target dimension, like
    :meth:`xarray.Dataset.assign_coords` does.

    Parameters
    ----------
    sizes : Mapping
        Existing dimension name to length, defining which coordinates may be
        reassigned.
    coords : Mapping
        New coordinate values, keyed by existing dimension name.
    context : str
        Name of the object being reassigned, used in error messages.

    Returns
    -------
    dict
        New coordinate values converted to named pandas Index objects, ready
        for assignment.

    Raises
    ------
    ValueError
        If a named coordinate does not exist in ``sizes``, the new values are
        not index-like, or their length differs from the existing dimension.
    """
    missing = [name for name in coords if name not in sizes]
    if missing:
        raise ValueError(f"Cannot assign missing coordinates {missing} to {context}.")
    new_indexes: dict[str, pd.Index] = {}
    for name, values in coords.items():
        index = _as_renamed_index(values, name, context)
        if len(index) != sizes[name]:
            raise ValueError(
                f"Cannot assign coordinates to dimension '{name}' on {context} "
                f"with a different length: expected {sizes[name]}, got "
                f"{len(index)}."
            )
        new_indexes[name] = index
    return new_indexes


def reassign_coords(ds: Dataset, **coords: Any) -> Dataset:
    """
    Reassign coordinate values on an existing Dataset, keeping the shape.

    Values-only replacement of existing dimension coordinates: each new value
    must match the length of the dimension it replaces. Neither the order of
    the dataset's variables nor the order of its coordinates is altered —
    plain :meth:`xarray.Dataset.assign_coords` moves every reassigned
    coordinate to the end, which breaks downstream dimension inference.

    Parameters
    ----------
    ds : Dataset
        Dataset to reassign the coordinates on.
    **coords : Any
        New coordinate values, keyed by existing dimension name. Accepted
        like in :meth:`xarray.Dataset.assign_coords`: index-likes such as
        numpy arrays, pandas Index objects, DataArrays or lists.

    Returns
    -------
    Dataset
        Dataset with reassigned coordinate values.
    """
    sizes = {str(name): coord.size for name, coord in ds.coords.items()}
    new_indexes = validate_coords_reassignment(sizes, coords, "dataset")
    ordered: dict[Any, Any] = {name: ds.coords[name].variable for name in ds.coords}
    for name, index in new_indexes.items():
        ordered[name] = index
    data_vars = {name: var.variable for name, var in ds.data_vars.items()}
    return Dataset(data_vars, coords=ordered, attrs=ds.attrs)


T = TypeVar("T", Dataset, DataArray, "Variable", "LinearExpression", "Constraint")


def iterate_slices(
    ds: T,
    slice_size: int | None = 10_000,
    slice_dims: list | None = None,
) -> Generator[T, None, None]:
    """
    Generate slices of an xarray Dataset or DataArray with a specified soft maximum size.

    The slicing is performed on the largest dimension of the input object.
    If the maximum size is larger than the total size of the object, the function yields
    the original object.

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        The input xarray Dataset or DataArray to be sliced.
    slice_size : int
        The maximum number of elements in each slice. If the maximum size is too small to accommodate any slice,
        the function splits the largest dimension.
    slice_dims : list, optional
        The dimensions to slice along. If None, all dimensions in `coord_dims` are used if
        `coord_dims` is an attribute of the input object. Otherwise, all dimensions are used.

    Yields
    ------
    xarray.Dataset or xarray.DataArray
        A slice of the input Dataset or DataArray.

    """
    if slice_dims is None:
        slice_dims = list(getattr(ds, "coord_dims", ds.dims))

    for indexers in slice_indexers(dict(ds.sizes), slice_size, slice_dims):
        yield ds.isel(indexers) if indexers else ds


def slice_indexers(
    sizes: Mapping[Hashable, int],
    slice_size: int | None,
    slice_dims: Sequence[Hashable],
) -> Generator[dict[Hashable, slice], None, None]:
    """
    Positional slices along the largest of ``slice_dims`` cutting an object
    of ``sizes`` into parts of about ``slice_size`` elements; a single empty
    indexer where no cut is needed.
    """
    if not set(slice_dims).issubset(sizes):
        raise ValueError(
            "Invalid slice dimensions. Must be a subset of the dataset dimensions."
        )
    size = np.prod(list(sizes.values()), dtype=int)
    dims = {dim: sizes[dim] for dim in slice_dims}
    if slice_size is None or size <= slice_size or not dims:
        yield {}
        return

    leading_dim = max(dims, key=dims.get)  # type: ignore
    n_slices = min(max((size + slice_size - 1) // slice_size, 1), dims[leading_dim])
    chunk_size = (dims[leading_dim] + n_slices - 1) // n_slices
    for i in range(n_slices):
        start = i * chunk_size
        yield {leading_dim: slice(start, min(start + chunk_size, dims[leading_dim]))}


def _remap(array: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    return mapping[array.ravel()].reshape(array.shape)


def count_initial_letters(word: str) -> int:
    """
    Count the number of initial letters in a word.
    """
    count = 0
    for char in word:
        if char.isalpha():
            count += 1
        else:
            break
    return count


def replace_by_map(ds: DataArray, mapping: np.ndarray) -> DataArray:
    """
    Replace values in a DataArray by a one-dimensional mapping.
    """
    return apply_ufunc(
        _remap,
        ds,
        kwargs=dict(mapping=mapping),
        dask="parallelized",
        output_dtypes=[mapping.dtype],
    )


def assigned_labels(labels: np.ndarray | DataArray) -> np.ndarray:
    """
    Flatten labels and drop the -1 sentinels.

    ``-1`` marks a masked entry in a variable's or constraint's labels, but an
    empty term slot in the ``vars`` field of a constraint or expression.
    Matching labels of one object against another must therefore ignore it,
    otherwise every masked entry compares equal to every empty term slot.
    """
    flat = np.asarray(labels).ravel()
    return flat[flat != -1]


def lookup_table(
    keys: np.ndarray,
    size: int,
    values: np.ndarray | None = None,
    dtype: DTypeLike = np.intp,
) -> np.ndarray:
    """
    Table of length ``size`` mapping ``keys`` to ``values``, -1 elsewhere.

    Without ``values``, each key maps to its position in ``keys``, which inverts
    a label-to-position array. Index the table only with keys in ``[0, size)``:
    a -1 sentinel would read the last entry.
    """
    table = np.full(size, -1, dtype=dtype)
    table[keys] = np.arange(keys.size) if values is None else values
    return table


def contains_labels(values: np.ndarray, labels: np.ndarray) -> bool:
    """
    Whether any entry of ``values`` is one of ``labels``.

    ``labels`` must not contain the ``-1`` sentinel, see :func:`assigned_labels`.
    Labels are handed out in ascending blocks, so restricting ``values`` to the
    label range is both a cheap prefilter and, whenever the block is gap-free, the
    complete answer.
    """
    if not labels.size:
        return False
    low, high = labels.min(), labels.max()
    candidates = values[(values >= low) & (values <= high)]
    if not candidates.size:
        return False
    is_gap_free = bool((np.diff(labels) == 1).all())
    if is_gap_free:
        return True
    return bool(np.isin(candidates, labels).any())


def to_path(path: str | Path | None) -> Path | None:
    """
    Convert a string to a Path object.
    """
    return Path(path) if path is not None else None


def best_int(max_value: int) -> type[signedinteger[Any]]:
    """
    Get the minimal int dtype for storing values <= max_value.
    """
    for t in (np.int8, np.int16, np.int32, np.int64):
        if max_value <= np.iinfo(t).max:
            return t
    raise ValueError(f"Value {max_value} is too large for int64.")


def generate_indices_for_printout(
    dim_sizes: Sequence[int], max_lines: int
) -> Generator[tuple[int | np.signedinteger[Any], ...] | None, None, None]:
    total_lines = int(np.prod(dim_sizes))
    lines_to_skip = total_lines - max_lines + 1 if total_lines > max_lines else 0
    if lines_to_skip > 0:
        half_lines = max_lines // 2
        for i in range(half_lines):
            yield np.unravel_index(i, dim_sizes)
        yield None
        for i in range(total_lines - half_lines, total_lines):
            yield tuple(np.unravel_index(i, dim_sizes))
    else:
        for i in range(total_lines):
            yield tuple(np.unravel_index(i, dim_sizes))


def align_lines_by_delimiter(lines: list[str], delimiter: str | list[str]) -> list[str]:
    # Determine the maximum position of the delimiter
    if isinstance(delimiter, str):
        delimiter = [delimiter]
    try:
        max_pos = max(line.index(d) for line in lines for d in delimiter if d in line)
    except ValueError:
        return lines

    # Create the formatted lines
    formatted_lines = []
    for line in lines:
        formatted_line = line
        for d in delimiter:
            if d in line:
                parts = line.split(d)
                formatted_line = f"{parts[0]:<{max_pos}}{d} {parts[1].strip()}"
        formatted_lines.append(formatted_line)
    return formatted_lines


def index_level_coords(ds: Dataset, dim: Hashable) -> list[str]:
    """
    Auxiliary (non-dimension) coords aligned solely to ``dim``, its levels.
    """
    return [
        str(name)
        for name, coord in ds.coords.items()
        if name != dim and coord.dims == (dim,)
    ]


def get_dims_with_index_levels(
    ds: Dataset, dims: Sequence[Hashable] | None = None
) -> list[str]:
    """
    Get the dimensions of a Dataset with their index levels.

    A 'node' with aux level coords ['region', 'tech'] renders as
    "dim (l0, l1)": ['time', 'node (region, tech)'].
    """
    if dims is None:
        dims = list(ds.dims)
    return [
        f"{dim} ({', '.join(levels)})"
        if (levels := index_level_coords(ds, dim))
        else str(dim)
        for dim in dims
    ]


def label_coord(obj: Any, dims: Sequence[Hashable], index: Sequence[int]) -> dict:
    """
    Identifying coordinate for a single flat position, per dimension:
    several aux levels stack into a tuple, one level is its bare value.
    """
    coord = {}
    for dim, i in zip(dims, index):
        levels = index_level_coords(obj, dim)
        if len(levels) > 1:
            coord[dim] = tuple(obj.coords[level].values[i] for level in levels)
        elif len(levels) == 1:
            coord[dim] = obj.coords[levels[0]].values[i]
        else:
            coord[dim] = obj.indexes[dim][i]
    return coord


def get_printout_labels(ds: Dataset, dims: Sequence[Hashable]) -> list[Any]:
    """
    Per-dim row-label sequences for a repr, indexable by dimension position —
    the vectorised sibling of ``label_coord``: aux levels zipped into tuples,
    one level as its bare values, else the bare dimension index.
    """
    labels: list[Any] = []
    for dim in dims:
        levels = index_level_coords(ds, dim)
        if len(levels) > 1:
            labels.append(list(zip(*(ds[level].values for level in levels))))
        elif len(levels) == 1:
            labels.append(ds[levels[0]].values)
        else:
            labels.append(ds.indexes[dim])
    return labels


class LabelPositionIndex:
    """
    Index for fast O(log n) lookup of label positions using binary search.

    This class builds a sorted index of label ranges and uses binary search
    to find which container (variable/constraint) a label belongs to.

    Parameters
    ----------
    obj : Any
        Container object with items() method returning (name, val) pairs,
        where val has .labels and .range attributes.
    """

    __slots__ = ("_starts", "_names", "_obj", "_built")

    def __init__(self, obj: Any) -> None:
        self._obj = obj
        self._starts: np.ndarray | None = None
        self._names: list[str] | None = None
        self._built = False

    def _build_index(self) -> None:
        """Build the sorted index of label ranges."""
        if self._built:
            return

        ranges = []
        for name, val in self._obj.items():
            start, stop = val.range
            ranges.append((start, name))

        # Sort by start value
        ranges.sort(key=lambda x: x[0])
        self._starts = np.array([r[0] for r in ranges])
        self._names = [r[1] for r in ranges]
        self._built = True

    def invalidate(self) -> None:
        """Invalidate the index (call when items are added/removed)."""
        self._built = False
        self._starts = None
        self._names = None

    def find_single(self, value: int) -> tuple[str, dict] | tuple[None, None]:
        """Find the name and coordinates for a single label value."""
        return self.find_single_with_index(value)[:2]

    def find_single_with_index(
        self, value: int
    ) -> tuple[str, dict, tuple[int, ...]] | tuple[None, None, None]:
        """
        Find name, coordinates, and raw numpy index for a single label value.

        Returns (name, coord, index) where index is a tuple of integers that
        can be used for direct numpy indexing (e.g., arr.values[index]).
        This avoids the overhead of xarray's .sel() method.
        """
        if value == -1:
            return None, None, None

        self._build_index()
        starts = self._starts
        names = self._names
        assert starts is not None and names is not None

        # Binary search to find the right range
        idx = int(np.searchsorted(starts, value, side="right")) - 1

        if idx < 0 or idx >= len(starts):
            raise ValueError(f"Label {value} is not existent in the model.")

        name = names[idx]
        val = self._obj[name]
        start, stop = val.range

        # Verify the value is in range
        if value < start or value >= stop:
            raise ValueError(f"Label {value} is not existent in the model.")

        labels = val.labels
        index = np.unravel_index(value - start, labels.shape)
        coord = label_coord(labels, labels.dims, index)
        return name, coord, index


class VariableLabelIndex:
    """
    Index for O(1) mapping between variable labels and dense positions.

    Both arrays are computed lazily and cached:
    - ``vlabels``: active variable labels in encounter order, shape (n_active_vars,)
    - ``label_to_pos``: derived from vlabels; size _xCounter, maps label -> position (-1 if masked)

    Invalidated by clearing the instance ``__dict__`` when variables are added or removed.
    """

    def __init__(self, variables: Any) -> None:
        self._variables = variables

    @cached_property
    def vlabels(self) -> np.ndarray:
        """Active variable labels in encounter order, shape (n_active_vars,)."""
        label_lists = []
        for _, var in self._variables.items():
            labels = var.labels.values.ravel()
            mask = labels != -1
            label_lists.append(labels[mask])
        return (
            np.concatenate(label_lists) if label_lists else np.array([], dtype=np.intp)
        )

    @cached_property
    def label_to_pos(self) -> np.ndarray:
        """
        Mapping from variable label to dense position, shape (_xCounter,).

        Positions share the model's label dtype, since they never exceed a label.

        Position i in the active variable array corresponds to label vlabels[i].
        Masked or unused labels map to -1.
        """
        vlabels = self.vlabels
        model = self._variables.model
        dtype = model._dtypes["labels"]
        return lookup_table(vlabels, model._xCounter, dtype=dtype)

    @property
    def n_active_vars(self) -> int:
        """Number of active (non-masked) variables."""
        return len(self.vlabels)

    def invalidate(self) -> None:
        """Clear cached arrays so they are recomputed on next access."""
        self.__dict__.pop("vlabels", None)
        self.__dict__.pop("label_to_pos", None)


class ConstraintLabelIndex:
    """
    Index for O(1) mapping between constraint labels and dense positions.

    Mirrors VariableLabelIndex on the constraint side, but without building
    the full constraint matrix — only labels and the row mask are computed.
    """

    def __init__(self, constraints: Any) -> None:
        self._constraints = constraints

    @cached_property
    def clabels(self) -> np.ndarray:
        """Active constraint labels in build order, shape (n_active_cons,)."""
        label_lists = [
            c.active_labels()
            for c in self._constraints.data.values()
            if not c.is_indicator
        ]
        dtype = self._constraints.model._dtypes["labels"]
        return np.concatenate([np.array([], dtype=dtype), *label_lists], dtype=dtype)

    @cached_property
    def label_to_pos(self) -> np.ndarray:
        """Mapping from constraint label to dense position, shape (_cCounter,)."""
        clabels = self.clabels
        model = self._constraints.model
        dtype = model._dtypes["labels"]
        return lookup_table(clabels, model._cCounter, dtype=dtype)

    @property
    def n_active_cons(self) -> int:
        return len(self.clabels)

    def invalidate(self) -> None:
        self.__dict__.pop("clabels", None)
        self.__dict__.pop("label_to_pos", None)


def get_label_position(
    obj: Any,
    values: int | np.ndarray,
    index: LabelPositionIndex | None = None,
) -> (
    tuple[str, dict]
    | tuple[None, None]
    | list[tuple[str, dict] | tuple[None, None]]
    | list[list[tuple[str, dict] | tuple[None, None]]]
):
    """
    Get tuple of name and coordinate for variable labels.

    Uses O(log n) binary search with a cached index for fast lookups.

    Parameters
    ----------
    obj : Any
        Container object with items() method (Variables or Constraints).
    values : int or np.ndarray
        Label value(s) to look up.
    index : LabelPositionIndex, optional
        Pre-built index for fast lookups. If None, one will be created.

    Returns
    -------
    tuple or list
        (name, coord) tuple for single values, or list of tuples for arrays.
    """
    if index is None:
        index = LabelPositionIndex(obj)

    if isinstance(values, int):
        return index.find_single(values)

    values = np.array(values)
    ndim = values.ndim
    if ndim == 0:
        return index.find_single(values.item())
    elif ndim == 1:
        return [index.find_single(int(v)) for v in values]
    elif ndim == 2:
        return [[index.find_single(int(v)) for v in col] for col in values.T]
    else:
        raise ValueError("Array's with more than two dimensions is not supported")


def format_coord(coord: dict[str, Any] | Iterable[Any]) -> str:
    """
    Format coordinates into a string representation.

    Args:
        coord: Dictionary or iterable containing coordinate values.
              Values can be numbers, strings, or nested iterables.

    Returns:
        Formatted string representation of coordinates in brackets,
        with nested coordinates grouped in parentheses.

    Examples:
        >>> format_coord({"x": 1, "y": 2})
        '[1, 2]'
        >>> format_coord([1, 2, 3])
        '[1, 2, 3]'
        >>> format_coord([(1, 2), (3, 4)])
        '[(1, 2), (3, 4)]'
    """
    # Handle empty input
    if not coord:
        return ""

    # Extract values if input is dictionary
    values = coord.values() if isinstance(coord, dict) else coord

    # Convert each coordinate component to string
    formatted = []
    for value in values:
        if isinstance(value, list | tuple):
            formatted.append(f"({', '.join(str(x) for x in value)})")
        else:
            formatted.append(str(value))

    return f"[{', '.join(formatted)}]"


def format_single_variable(model: Any, label: int) -> str:
    if label == -1:
        return "None"

    variables = model.variables
    name, coord, index = variables.get_label_position_with_index(label)

    var = variables[name]
    # Use direct numpy indexing instead of .sel() for performance
    lower = var.lower.values[index]
    upper = var.upper.values[index]

    if var.attrs["binary"]:
        bounds = " ∈ {0, 1}"
    elif var.attrs["integer"]:
        bounds = f" ∈ Z ⋂ [{lower:.4g},...,{upper:.4g}]"
    else:
        bounds = f" ∈ [{lower:.4g}, {upper:.4g}]"

    return f"{name}{format_coord(coord)}{bounds}"


def format_single_expression(
    c: np.ndarray,
    v: np.ndarray,
    const: float,
    model: Any,
) -> str:
    """
    Print a single linear expression based on the coefficients and variables.
    """
    c, v = np.atleast_1d(c), np.atleast_1d(v)

    # catch case that to many terms would be printed
    def format_line(
        expr: list[tuple[float, tuple[str, Any] | list[tuple[str, Any]]]], const: float
    ) -> str:
        res = []
        for i, (coeff, var) in enumerate(expr):
            coeff_string = f"{coeff:+.4g}"
            if i:
                # split sign and coefficient
                coeff_string = f"{coeff_string[0]} {coeff_string[1:]}"

            if isinstance(var, list):
                var_string = ""
                for name, coords in var:
                    if name is not None:
                        coord_string = format_coord(coords)
                        var_string += f" {name}{coord_string}"
            else:
                name, coords = var
                coord_string = format_coord(coords)
                var_string = f" {name}{coord_string}"

            res.append(f"{coeff_string}{var_string}")

        if not np.isnan(const) and not (const == 0.0 and len(res) >= 1):
            const_string = f"{const:+.4g}"
            if len(res):
                res.append(f"{const_string[0]} {const_string[1:]}")
            else:
                res.append(const_string)
        return " ".join(res) if len(res) else "None"

    if v.ndim == 1:
        mask = v != -1
        c, v = c[mask], v[mask]
    else:
        # case for quadratic expressions
        mask = (v != -1).any(0)
        c = c[mask]
        v = v[:, mask]

    max_terms = options.get_value("display_max_terms")
    if len(c) > max_terms:
        truncate = max_terms // 2
        positions = model.variables.get_label_position(v[..., :truncate])
        expr = list(zip(c[:truncate], positions))
        # the constant is printed once, after the last terms
        res = format_line(expr, np.nan)
        res += " ... "
        expr = list(
            zip(
                c[-truncate:],
                model.variables.get_label_position(v[..., -truncate:]),
            )
        )
        residual = format_line(expr, const)
        if residual != " None":
            res += residual
        return res
    expr = list(zip(c, model.variables.get_label_position(v)))
    return format_line(expr, const)


def format_single_constraint(model: Any, label: int) -> str:
    constraints = model.constraints
    name, coord = constraints.get_label_position(label)

    coeffs = model.constraints[name].coeffs.sel(coord).values
    vars = model.constraints[name].vars.sel(coord).values
    sign = model.constraints[name].sign.sel(coord).item()
    rhs = model.constraints[name].rhs.sel(coord).item()

    expr = format_single_expression(coeffs, vars, 0, model)
    sign = SIGNS_pretty[sign]

    return f"{name}{format_coord(coord)}: {expr} {sign} {rhs:.12g}"


def has_optimized_model(func: Callable[..., Any]) -> Callable[..., Any]:
    """
    Check if a reference model is set.
    """

    @wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self.model is None:
            raise AttributeError("No reference model set.")
        if self.model.status != "ok":
            raise AttributeError("Underlying model not optimized.")
        return func(self, *args, **kwargs)

    return wrapper


def forward_as_properties(**routes: list[str]) -> Callable[[type], type]:
    #
    def add_accessor(cls: Any, item: str, attr: str) -> None:
        def get(self: Any) -> Any:
            return getattr(getattr(self, item), attr)

        setattr(cls, attr, property(get))

    def deco(cls: Any) -> Any:
        for item, attrs in routes.items():
            for attr in attrs:
                add_accessor(cls, item, attr)
        return cls

    return deco


def check_common_keys_values(list_of_dicts: list[dict[str, Any]]) -> bool:
    """
    Check if all common keys among a list of dictionaries have the same value.

    Parameters
    ----------
    list_of_dicts : list of dict
        A list of dictionaries.

    Returns
    -------
    bool
        True if all common keys have the same value across all dictionaries, False otherwise.
    """
    common_keys = set.intersection(*(set(d.keys()) for d in list_of_dicts))
    return all(len({d[k] for d in list_of_dicts if k in d}) == 1 for k in common_keys)


LocT = TypeVar(
    "LocT",
    "Dataset",
    "Variable",
    "LinearExpression",
    "QuadraticExpression",
    "Constraint",
)


def is_full_indexer(index: pd.Index | None, labels: Any) -> bool:
    """
    Whether label-based ``labels`` select every label of ``index`` in order.

    True for ``slice(None)``, and for a non-boolean label list, one-dimensional
    array or ``pd.Index`` (unnamed or named after the dimension) equal to a
    unique, non-multi ``index``. Anything else, such as scalars, other slices
    or DataArrays, is left to ``sel``.
    """
    if index is None or isinstance(index, pd.MultiIndex):
        return False
    if isinstance(labels, slice):
        return labels == slice(None)
    if isinstance(labels, pd.Index):
        if labels.name is not None and labels.name != index.name:
            return False
    elif isinstance(labels, np.ndarray):
        if labels.ndim != 1:
            return False
    elif not isinstance(labels, list):
        return False
    if len(labels) != len(index) or not index.is_unique:
        return False
    labels = labels if isinstance(labels, pd.Index) else pd.Index(labels)
    return (
        labels.dtype.kind != "b"
        and not isinstance(labels, pd.MultiIndex)
        and index.equals(labels)
    )


SelectT = TypeVar("SelectT", bound=Callable[..., Any])


def skip_full_indexers(sel: SelectT) -> SelectT:
    """
    Wrap the ``sel`` method ``sel`` to leave out the indexers that select
    every label of their dimension in order, see :func:`is_full_indexer`.

    Such an indexer selects the same cells as no indexer, but xarray turns
    it into an integer array and copies every array of the object along that
    dimension. If every indexer is full, the result is ``obj._shallow_copy()``,
    a new object sharing the arrays of ``obj``. Selections with ``method``
    are passed on as given.
    """

    @wraps(sel)
    def wrapper(
        obj: Any,
        indexers: Mapping[Any, Any] | None = None,
        method: str | None = None,
        tolerance: Any = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ) -> Any:
        given = indexers_kwargs if indexers is None else indexers
        if (
            method is None
            and isinstance(given, Mapping)
            and given
            and (indexers is None or not indexers_kwargs)
        ):
            kept = _without_full(obj.indexes, given)
            if not kept:
                return obj._shallow_copy()
            if indexers is None:
                indexers_kwargs = kept
            else:
                indexers = kept
        return sel(
            obj,
            indexers,
            method=method,
            tolerance=tolerance,
            drop=drop,
            **indexers_kwargs,
        )

    return wrapper  # type: ignore[return-value]


def select_aux_coords(sel: SelectT) -> SelectT:
    """
    Wrap the ``sel`` method ``sel`` to also select by one-dimensional
    auxiliary coordinates, such as ``connection_unit`` along ``connection``.

    The keys naming auxiliary coordinates are grouped by their dimension
    and turned into positions on it, the rest goes to ``sel``. A scalar
    for every auxiliary coordinate of a dimension picks its single matching
    position and drops the dimension; otherwise the positions where every
    given label (scalar) or any of the given labels (list) is found are
    kept, in order. A label its coordinate lacks raises a ``KeyError``.
    """

    @wraps(sel)
    def wrapper(
        obj: Any,
        indexers: Mapping[Any, Any] | None = None,
        method: str | None = None,
        tolerance: Any = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ) -> Any:
        given = {**(indexers or {}), **indexers_kwargs}
        indexes = obj.indexes
        if set(given) <= set(indexes):
            return sel(obj, indexers, method, tolerance, drop, **indexers_kwargs)
        coords = obj.coords
        aux = {k: given[k] for k in given if _is_aux(coords, indexes, k)}
        if not aux:
            return sel(obj, indexers, method, tolerance, drop, **indexers_kwargs)
        if method is not None or tolerance is not None:
            raise ValueError(
                f"`method` and `tolerance` do not apply to the auxiliary "
                f"coordinates {list(aux)}."
            )
        every = [k for k in coords if _is_aux(coords, indexes, k)]
        picks: dict[Hashable, int | np.ndarray] = {}
        for dim in dict.fromkeys(coords[k].dims[0] for k in aux):
            keys = {k: v for k, v in aux.items() if coords[k].dims[0] == dim}
            full = set(keys) == {k for k in every if coords[k].dims == (dim,)}
            picks[dim] = _aux_positions(coords, dim, keys, full)
        obj = obj.isel(picks, drop=drop)
        rest = {k: v for k, v in given.items() if k not in aux}
        return sel(obj, rest, drop=drop) if rest else obj

    return wrapper  # type: ignore[return-value]


def _is_aux(coords: Any, indexes: Mapping[Any, pd.Index], name: Hashable) -> bool:
    """Whether ``name`` is a one-dimensional, non-index coordinate of ``coords``."""
    return (
        name in coords
        and name not in coords.dims
        and name not in indexes
        and coords[name].ndim == 1
    )


def _aux_positions(
    coords: Mapping[Hashable, DataArray],
    dim: Hashable,
    keys: dict[Hashable, Any],
    full: bool,
) -> int | np.ndarray:
    """
    The positions along ``dim`` where the auxiliary coordinates
    ``keys`` hold their labels; the single one if ``full`` and every label
    is a scalar, see :func:`select_aux_coords`.
    """
    hits = np.ones(coords[next(iter(keys))].size, bool)
    for name, labels in keys.items():
        values = pd.Index(coords[name].values)
        wanted = pd.Index(labels if np.ndim(labels) else [labels])
        missing = wanted[~wanted.isin(values)]
        if len(missing):
            raise KeyError(f"{list(missing)} not found in coordinate {name!r}.")
        hits &= values.isin(wanted)
    positions = np.flatnonzero(hits)
    if not full or any(np.ndim(v) for v in keys.values()):
        return positions
    key = tuple(keys.values())
    if len(positions) != 1:
        problem = "matches no position" if not len(positions) else "is not unique"
        raise KeyError(f"{key!r} {problem} of {dim!r} by {tuple(keys)}.")
    return int(positions[0])


def _without_full(
    indexes: Mapping[Any, pd.Index], indexers: Mapping[Any, Any]
) -> dict[Any, Any]:
    """``indexers`` without the full indexers, see :func:`is_full_indexer`."""
    return {
        dim: labels
        for dim, labels in indexers.items()
        if not is_full_indexer(indexes.get(dim), labels)
    }


class LocIndexer(Generic[LocT]):
    __slots__ = ("object",)
    object: LocT

    def __init__(self, obj: LocT) -> None:
        self.object = obj

    def __getitem__(
        self, key: dict[Hashable, Any] | tuple | slice | int | list
    ) -> LocT:
        if not is_dict_like(key):
            # expand the indexer so we can handle Ellipsis
            labels = indexing.expanded_indexer(key, self.object.ndim)
            key = dict(zip(self.object.dims, labels))
        return self.object.sel(key)


def is_constant(x: SideLike) -> bool:
    """
    Check if the given object is a constant type or an expression type without
    any variables.

    Note that an expression such as ``x - x + 1`` will evaluate to ``False`` as
    the expression is not simplified before evaluation.

    Parameters
    ----------
    x : SideLike
        The object to check.

    Returns
    -------
    bool
        True if the object is constant-like, False otherwise.
    """
    from linopy.expressions import (
        LinearExpression,
        QuadraticExpression,
    )
    from linopy.variables import ScalarVariable, Variable

    if isinstance(x, Variable | ScalarVariable):
        return False
    if isinstance(x, LinearExpression | QuadraticExpression):
        return x.is_constant
    if isinstance(x, CONSTANT_TYPES):
        return True
    raise TypeError(
        "Expected a constant, variable, or expression on the constraint side, "
        f"got {type(x)}."
    )


def values_to_lookup_array(
    values: np.ndarray, labels: np.ndarray, size: int | None = None
) -> np.ndarray:
    """
    Build a dense NaN-padded lookup array from values and integer labels.

    Non-negative labels are placed at their corresponding positions; negative
    labels are skipped. Gaps are filled with NaN.

    Parameters
    ----------
    values : np.ndarray
        Values to place into the lookup array.
    labels : np.ndarray
        Integer labels giving the target position for each value.
    size : int, optional
        Length of the returned array. Defaults to ``max(labels) + 1`` if any
        non-negative label is present, otherwise 0.

    Returns
    -------
    np.ndarray
        Dense float lookup array.
    """
    labels = np.asarray(labels, dtype=int)
    mask = labels >= 0
    if size is None:
        size = int(labels[mask].max()) + 1 if mask.any() else 0
    arr = np.full(size, nan, dtype=float)
    arr[labels[mask]] = values[mask]
    return arr


def coords_ascend(coords: np.ndarray) -> bool:
    """Whether ``coords`` are real numbers in strictly ascending order."""
    return bool(coords.dtype.kind in "iuf" and np.all(coords[1:] > coords[:-1]))


def coords_reorder_set(coords: np.ndarray) -> bool:
    """
    Whether ``coords`` order a set differently than the order it is declared in.

    Ascending coords state the declared order and descending ones reverse it,
    which leaves which members are adjacent unchanged. Non-numeric coords state
    no order at all.
    """
    if coords.dtype.kind not in "iuf":
        return False
    return not (coords_ascend(coords) or coords_ascend(coords[::-1]))


def sos_weights(coords: np.ndarray) -> np.ndarray:
    """
    SOS member weights stating the order ``coords`` is declared in.

    Ascending coords already state it and are passed through, which keeps the LP
    file unchanged. Anything else is weighted by position.
    """
    if coords_ascend(coords):
        return coords
    return np.arange(coords.size)
