#!/usr/bin/env python3
"""
Linopy expressions module.

This module contains definition related to affine expressions.
"""

from __future__ import annotations

import functools
import logging
import operator
from abc import ABC, abstractmethod
from collections.abc import (
    Callable,
    Hashable,
    ItemsView,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from itertools import product, zip_longest
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
    TypeAlias,
    TypeVar,
    cast,
    overload,
)
from warnings import warn

import numpy as np
import pandas as pd
import polars as pl
import scipy
import xarray as xr
import xarray.core.groupby
from numpy import array, nan
from numpy.typing import ArrayLike
from pandas.core.frame import DataFrame
from pandas.core.series import Series
from scipy.sparse import csc_matrix
from xarray import Coordinates, DataArray, Dataset, IndexVariable
from xarray.core.coordinates import DataArrayCoordinates, DatasetCoordinates
from xarray.core.indexes import Indexes
from xarray.core.types import JoinOptions
from xarray.core.utils import Frozen, either_dict_or_kwargs

try:
    # resolve breaking change in xarray 2025.03.0
    import xarray.computation.rolling
    from xarray.computation.rolling import DatasetRolling
except ImportError:
    import xarray.core.rolling
    from xarray.core.rolling import DatasetRolling  # type: ignore[no-redef]

from types import EllipsisType, NotImplementedType

from linopy import constraints, variables
from linopy.alignment import (
    _as_index,
    _coords_to_dict,
    _matmul_operand_to_dataarray,
    _matmul_operand_to_matrix,
    as_constant,
    as_dataarray,
    broadcast_to_coords,
    is_sparse_backed,
)
from linopy.common import (
    LocIndexer,
    assign_fields,
    check_has_nulls,
    check_has_nulls_polars,
    filter_nulls_polars,
    format_coord,
    format_single_expression,
    format_string_as_variable_name,
    forward_as_properties,
    generate_indices_for_printout,
    get_dims_with_index_levels,
    get_printout_labels,
    group_terms_polars,
    has_optimized_model,
    is_constant,
    iterate_slices,
    maybe_group_terms_polars,
    reassign_coords,
    save_join,
    skip_full_indexers,
    to_dataframe,
    to_polars,
    validate_coords_reassignment,
)
from linopy.config import options
from linopy.constants import (
    CV_DIM,
    EQUAL,
    FACTOR_DIM,
    GREATER_EQUAL,
    GROUP_DIM,
    GROUP_STACK_DIM,
    HELPER_DIMS,
    LESS_EQUAL,
    RELATION_DIM,
    STACKED_TERM_DIM,
    TERM_DIM,
    PerformanceWarning,
)
from linopy.csr import CSRStore, Grid, _densify_notice, _quiet_densify_notice
from linopy.long import Relation, _is_arrow_table, _positions, _to_numpy
from linopy.semantics import (
    AbsentType,
    FillValueLike,
    _shared_dim_mismatch_message,
    absorb_absence,
    assign_flat_coords,
    check_arithmetic_nan,
    check_join_fill_value,
    check_user_nan,
    enforce_aux_conflict,
    enforce_merge_dims,
    enforce_no_multiindex,
    first_mismatched_dim,
    is_nan_scalar,
    join_fill,
    reindex_like_if_needed,
    warn_outside_linopy,
)
from linopy.store import (
    FILL_VALUE,
    DenseStore,
    Reason,
    Store,
    coord_sizes_agree,
    expression_dataset,
    merge_datasets,
    merge_stores,
    pruned_terms,
    summed,
)
from linopy.types import (
    CONSTANT_TYPES,
    ConstantLike,
    DimsLike,
    ExpressionLike,
    SideLike,
    SignLike,
    VariableLike,
)

if TYPE_CHECKING:
    from xarray.core.types import ErrorOptionsWithWarn

    from linopy.constraints import (
        AnonymousScalarConstraint,
        Constraint,
    )
    from linopy.model import Model
    from linopy.variables import ScalarVariable, Variable


MethodT = TypeVar("MethodT", bound=Callable[..., Any])


def keeps_name(method: MethodT) -> MethodT:
    """
    Wrap the expression method ``method`` to give its result the expression's
    name. Subclass overrides of a wrapped method are wrapped too, see
    :meth:`BaseExpression.__init_subclass__`.
    """

    @functools.wraps(method)
    def wrapper(expr: BaseExpression, /, *args: Any, **kwargs: Any) -> Any:
        result = method(expr, *args, **kwargs)
        result.attrs["name"] = expr.attrs["name"]
        return result

    wrapper.keeps_name = True  # type: ignore[attr-defined]
    return cast(MethodT, wrapper)


def exprwrap(
    method: Callable, *default_args: Any, **new_default_kwargs: Any
) -> Callable:
    @functools.wraps(method)
    def _exprwrap(
        expr: LinearExpression | QuadraticExpression, *args: Any, **kwargs: Any
    ) -> LinearExpression | QuadraticExpression:
        for k, v in new_default_kwargs.items():
            kwargs.setdefault(k, v)
        data = expr._fallback(f"{method.__name__}(no sparse path)").data
        return expr.__class__(method(data, *default_args, *args, **kwargs), expr.model)

    _exprwrap.__doc__ = (
        f"Wrapper for the xarray {method.__qualname__} function for linopy.Variable"
    )
    if new_default_kwargs:
        _exprwrap.__doc__ += f" with default arguments: {new_default_kwargs}"

    return keeps_name(_exprwrap)


def _expr_unwrap(
    maybe_expr: Any | LinearExpression | QuadraticExpression,
) -> Any:
    if isinstance(maybe_expr, LinearExpression | QuadraticExpression):
        return maybe_expr.data

    return maybe_expr


logger = logging.getLogger(__name__)


def _check_override_sizes(left: DataArray, right: DataArray) -> None:
    """
    Reject ``join="override"`` when a shared dim has different sizes.

    ``override`` is the explicit form of positional alignment (§10), so pairing
    mismatched sizes would relabel one operand's data onto the other's labels —
    the silent-wrong-answer hazard the join is meant to make explicit.
    """
    shared = set(left.dims) & set(right.dims)
    bad = sorted((d for d in shared if left.sizes[d] != right.sizes[d]), key=str)
    if not bad:
        return
    sizes = ", ".join(
        f"{d!r}: left={left.sizes[d]}, right={right.sizes[d]}" for d in bad
    )
    raise ValueError(
        f"join='override' requires matching sizes on shared dimensions, but "
        f"sizes differ on {sizes}. Use join='inner' / 'outer' / 'left' / "
        f"'right' to combine by label, or reshape one side first."
    )


def _resolve_group(group: Any, data: Dataset) -> Any:
    """
    Normalize a groupby key.

    Unwrap a single-element key list to the scalar key, and resolve a string
    naming a coordinate to that coordinate -- so ``groupby("name")`` behaves
    like ``groupby(data["name"])``, mirroring xarray. Other inputs (Series,
    DataFrame, DataArray, multi-key lists) are returned unchanged.
    """
    if (
        isinstance(group, pl.DataFrame)
        or (isinstance(group, pd.DataFrame) and group.index.name is None)
        or _is_arrow_table(group)
    ):
        raise TypeError(
            "Grouping by a frame needs a pandas index named after a dimension, "
            "use `linopy.Relation(frame, member, group)` for member-group pairs."
        )
    if isinstance(group, (list, tuple)) and len(group) == 1:
        group = group[0]
    if isinstance(group, str) and group in data.coords:
        group = data[group]
    return group


def _multikey_value_frame(group: Any, data: Dataset) -> pd.DataFrame | None:
    """
    Gather a multi-key list of coordinate names into a value frame.

    Return a DataFrame of the named coordinates when all keys are 1-D
    coordinates sharing a single dimension -- so the list rides the fast
    reindex path -- otherwise None.
    """
    is_name_list = (
        isinstance(group, (list, tuple))
        and len(group) > 1
        and all(isinstance(g, str) and g in data.coords for g in group)
    )
    if not is_name_list:
        return None
    coord_dims = {data[g].dims for g in group}
    if len(coord_dims) != 1 or len(next(iter(coord_dims))) != 1:
        return None
    names = list(group)
    return data[names].to_dataframe()[names]


def _flatten_multidim_group(
    group: DataArray, data: Dataset
) -> tuple[pd.Series, Dataset]:
    """
    Flatten an N-D DataArray grouper into a 1-D key over a stacked dimension.

    A multi-dimensional grouper defines its groups jointly over all its dims, so
    the data is stacked over those dims and the grouper's values are raveled into
    a Series aligned with the stacked axis. This lets the fast path reduce over
    every grouper dim at once instead of leaking the extra dims into the result.
    """
    group_dims = list(group.dims)
    data = data.stack({GROUP_STACK_DIM: group_dims}, create_index=False)
    series = pd.Series(group.transpose(*group_dims).values.reshape(-1), name=group.name)
    series.index.name = GROUP_STACK_DIM
    return series, data


def _grouper_dims(group: Any) -> list[Hashable] | None:
    """
    The dims a grouper consumes when grouping, or None for grouper types whose
    dims are unknown here (exotic hashables, validated by xarray's groupby).
    """
    if isinstance(group, (DataArray, IndexVariable)):
        return list(group.dims)
    if isinstance(group, (pd.Series, pd.DataFrame)):
        return [group.index.name]
    return None


def _restore_group_dim_position(
    result: Dataset,
    original_dims: tuple[Hashable, ...],
    grouped_dims: Sequence[Hashable] | None = None,
) -> Dataset:
    """
    Move the new group dimension into the slot the grouped dimension occupied,
    matching xarray's groupby-reduce and linopy <= 0.8.0.

    Surviving dims keep their order; the group dim(s) are reinserted where the
    consumed dim(s) used to be. The coordinate variables are reordered too so the
    dataset's canonical dim order (which the constructor's ``broadcast`` re-derives
    from coordinate-insertion order) matches, instead of trailing the group dim.
    This covers the fallback, which appends the group dim, and normalises the
    scatter kernel's target-ordered output.

    ``grouped_dims`` names the dims the grouping consumed. It must be passed
    whenever the grouper's name can equal a grouped dim (the replacement dim then
    shadows the consumed one, so it cannot be inferred from the dims alone);
    when None, the consumed dims are inferred as those absent from the result.

    Numpy-backed terms are made C-contiguous so downstream flattening (LP/solver
    export) ravels a view instead of copying; a no-op when already contiguous, as
    the scatter kernel's output is. Dask arrays are left lazy.
    """
    if grouped_dims is None:
        consumed = [d for d in original_dims if d not in result.dims]
    else:
        consumed = [d for d in original_dims if d in set(grouped_dims)]
    if not consumed:
        return result
    new_dims = [str(d) for d in result.dims if d not in original_dims or d in consumed]
    order: list[Hashable] = []
    for d in original_dims:
        if d not in consumed:
            order.append(d)
        elif new_dims:
            order.extend(new_dims)
            new_dims = []
    result = result.transpose(*order, missing_dims="ignore")
    reordered_coords = {d: result[d] for d in order if d in result.coords}
    result = result.assign_coords(reordered_coords)
    for name in ("coeffs", "vars"):
        term = result[name]
        if term.chunks is None:
            result[name] = (term.dims, np.ascontiguousarray(term.values))
    return result


def _warn_dense_grid(frame: pd.DataFrame) -> None:
    """
    Warn before materialising a multi-key cartesian grid when most cells
    would be absent, pointing to ``observed=True`` for a compact result.
    """
    observed = len(frame.drop_duplicates())
    grid = int(np.prod([frame[k].nunique() for k in frame.columns]))
    if grid > 2 * observed and grid - observed > 10_000:
        warn(
            f"Grouping a LinearExpression by {list(frame.columns)} produces a "
            f"dense {grid:,}-cell grid, but only {observed:,} of those "
            f"combinations occur -- the {grid - observed:,} absent ones are "
            f"carried as empty cells. Pass `observed=True` to keep the result "
            f"compact over only the observed combinations.",
            UserWarning,
            stacklevel=3,
        )


def _check_grouper_alignment(group: Any, data: Dataset) -> None:
    """
    Ensure an indexed grouper's labels match the data along each shared dim.

    The fast path matches a ``pd.Series``, ``pd.DataFrame`` or ``DataArray``
    grouper to the expression by position, so a grouper whose coordinates are
    reordered -- or a different set entirely -- relative to the expression would
    silently regroup. linopy does not reindex the grouper: it checks that the
    labels match and raises otherwise, leaving the caller to align the grouper
    explicitly. A grouper without an index along a dimension has nothing to align
    by and keeps the positional match.
    """
    shared: list[tuple[Hashable, pd.Index]]
    if isinstance(group, (pd.Series, pd.DataFrame)):
        shared = [(group.index.name, group.index)]
    elif isinstance(group, DataArray):
        shared = [
            (dim, group.get_index(dim)) for dim in group.dims if dim in group.indexes
        ]
    else:
        return
    for dim, index in shared:
        if dim not in data.indexes or index.equals(data.indexes[dim]):
            continue
        detail = (
            "the same labels in a different order"
            if set(index) == set(data.indexes[dim])
            else "a different set of labels"
        )
        raise ValueError(
            f"the grouper's labels along dimension {dim!r} do not match the "
            f"expression's coordinates ({detail}). linopy matches groupers by "
            f"position and does not reindex; reorder the grouper to the "
            f"expression's {dim!r} coordinates before grouping."
        )


def _encode_multikey_group(
    frame: pd.DataFrame,
) -> tuple[pd.Series, pd.MultiIndex]:
    """
    Encode a multi-key group frame as a single integer-coded Series.

    ``_grouped_sum`` groups by one key, so each row's tuple of key values is
    mapped to an integer. The codes are sorted by key tuple, so the group order
    of the result matches the single-key path, which sorts as well. The frame is
    already aligned to the data (see :func:`_check_grouper_alignment`), so no
    reindexing is needed. The returned uniques let
    :func:`_restore_multikey_index` rebuild the MultiIndex on the result.
    """
    codes, uniques = pd.factorize(pd.MultiIndex.from_frame(frame), sort=True)
    coded = pd.Series(codes, index=frame.index)
    return coded, uniques.set_names([str(col) for col in frame.columns])


def _restore_multikey_index(
    ds: Dataset,
    uniques: pd.MultiIndex,
    stacked_survives: bool,
) -> Dataset:
    """
    Rebuild the multi-key group labels encoded by _encode_multikey_group.

    A stacked result that survives (``stacked_survives``) keeps a flat group
    dimension with the key values as auxiliary coordinates. Otherwise the keys
    become a MultiIndex, because the caller unstacks it right after.
    """
    index = uniques.take(ds.indexes[GROUP_DIM])
    level_names = list(index.names)
    index.name = GROUP_DIM
    if stacked_survives:
        return ds.assign_coords(
            {n: (GROUP_DIM, index.get_level_values(n)) for n in level_names}
        )
    return ds.assign_coords(Coordinates.from_pandas_multiindex(index, GROUP_DIM))


@dataclass
@forward_as_properties(groupby=["dims", "groups"])
class LinearExpressionGroupby:
    """
    GroupBy object specialized to grouping LinearExpression objects.

    ``obj`` is the grouped expression, or its dense dataset. A CSR-backed
    expression is only densified by operations without a sparse path.
    """

    obj: xr.Dataset | BaseExpression
    group: Hashable | DataArray | IndexVariable | pd.Series | pd.DataFrame | Relation
    model: Any
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    @property
    def data(self) -> Dataset:
        obj = self.obj
        if isinstance(obj, Dataset):
            return obj
        return obj._fallback("groupby.map(no sparse path)").data

    @property
    def _store(self) -> Store:
        obj = self.obj
        if isinstance(obj, LinearExpression):
            return obj._store
        return DenseStore(self.data, self.model)

    @property
    def _labels(self) -> Dataset:
        """The coordinates to resolve groupers against, without densifying."""
        store = self._store
        if isinstance(store, CSRStore):
            return store.grid.to_dataset()
        return self.data

    @property
    def groupby(self) -> xarray.core.groupby.DatasetGroupBy:
        """
        Groups the data using the specified group and kwargs.

        Returns
        -------
        xarray.core.groupby.DataArrayGroupBy
            The groupby object.
        """
        return self._dataset_groupby(self.data)

    def _dataset_groupby(self, data: Dataset) -> xarray.core.groupby.DatasetGroupBy:
        """The xarray groupby of the dense dataset ``data``."""
        group = _resolve_group(self.group, data)

        if isinstance(group, pd.DataFrame):
            raise ValueError(
                "Grouping by a DataFrame only supported for `sum` operation with `use_fallback=False`."
            )
        if isinstance(group, pd.Series):
            group = DataArray(group, name=group.name or "group")

        # detach an attached free coordinate (never an indexed/level coord)
        if (
            isinstance(group, DataArray)
            and group.name in set(data.coords) - set(data.dims)
            and group.name not in data.xindexes
        ):
            data = data.drop_vars([group.name])

        return data.groupby(group=group, **self.kwargs)

    def map(
        self,
        func: Callable[..., Dataset],
        args: tuple[()] = (),
        **kwargs: Any,
    ) -> LinearExpression:
        """
        Apply a specified function to the groupby object.

        Parameters
        ----------
        func : callable
            The function to apply.
        args : tuple, optional
            The arguments to pass to the function.
        **kwargs
            Arbitrary keyword arguments.

        Returns
        -------
        LinearExpression
            The result of applying the function to the groupby object. A
            quadratic expression stays a QuadraticExpression.
        """
        ds = self.groupby.map(func, args=args, **kwargs)
        if FACTOR_DIM in ds.vars.dims:
            return cast(LinearExpression, QuadraticExpression(ds, self.model))
        return LinearExpression(ds, self.model)

    def sum(
        self,
        use_fallback: bool = False,
        observed: bool = False,
    ) -> LinearExpression:
        """
        Sum the expression over each group.

        Replaces the grouped dimension with one entry per group, each holding
        the sum of its members' terms.

        Parameters
        ----------
        use_fallback : bool
            Use the slower fallback groupby-sum implementation instead of the
            default one. Kept as an escape hatch. Leave at False unless the
            default misbehaves. Defaults to False.
        observed : bool
            Only applies when grouping by a list of coordinate names. If True,
            keep the result stacked over the observed key combinations (a flat
            ``group`` dimension with the key values as auxiliary coordinates)
            instead of unstacking into one dimension per key, which
            materialises the dense cartesian grid.
            Defaults to False, mirroring xarray. Not supported together with
            `use_fallback`.

        Returns
        -------
        LinearExpression
            The summed expression, with one entry per group. A quadratic
            expression stays a QuadraticExpression.
        """
        if observed and use_fallback:
            raise ValueError(
                "`observed=True` is not supported with `use_fallback=True`."
            )

        if isinstance(self.group, Relation):
            if isinstance(self.obj, QuadraticExpression):
                raise NotImplementedError(
                    "Grouping a quadratic expression by a relation is not supported."
                )
            if use_fallback or observed:
                raise ValueError(
                    "`use_fallback` and `observed` are not supported when "
                    "grouping by a relation."
                )
            return self._relation_sum(self.group)

        labels = self._labels
        group = _resolve_group(self.group, labels)
        _check_grouper_alignment(group, labels)

        multikey_frame = None if use_fallback else _multikey_value_frame(group, labels)

        store = self._store
        store_cls = result_store_cls(store, self.model)
        if multikey_frame is not None and not observed:
            _warn_dense_grid(multikey_frame)

        if store_cls is CSRStore:
            grouper = multikey_frame
            if grouper is None:
                is_1d = isinstance(group, DataArray) and group.ndim == 1
                grouper = group.to_pandas() if is_1d else group
            coord_dims = store.dims
            carries_factor = isinstance(self.obj, QuadraticExpression) or (
                isinstance(self.obj, Dataset) and FACTOR_DIM in self.obj.vars.dims
            )
            supported = (
                not use_fallback
                and not carries_factor
                and isinstance(grouper, (pd.Series, pd.DataFrame))
                and grouper.index.name in coord_dims
            )
            if supported:
                stacked = observed or multikey_frame is None
                group_name = (
                    "group"
                    if isinstance(grouper, pd.DataFrame)
                    else str(grouper.name or "group")
                )
                res = store_cls.from_grouper(
                    store, self.model, grouper, group_name, stacked, coord_dims
                )
                return LinearExpression._from_store(res, self.model)
            if not (use_fallback or carries_factor) and self._sums_cells(group):
                assert isinstance(group, DataArray)
                return self._cells_sum(group)
            reason = "groupby.sum(grouper without a sparse path)"
            if isinstance(self.obj, LinearExpression) and self.obj.is_sparse:
                data = self.obj._fallback(reason).data
            else:
                if not carries_factor:
                    _densify_notice(reason, self.model)
                data = self.data
        else:
            data = self.data

        if multikey_frame is not None:
            group = multikey_frame

        dense = data
        original_dims = data.coeffs.dims
        grouped_dims = _grouper_dims(group)
        is_multidim_grouper = (
            isinstance(group, DataArray)
            and group.ndim > 1
            and set(group.dims) <= set(data.dims)
        )
        if is_multidim_grouper and not use_fallback:
            group, data = _flatten_multidim_group(group, data)

        fast_path_types = (pd.Series, pd.DataFrame, xr.DataArray)
        if isinstance(group, fast_path_types) and not use_fallback:
            final_group_name = (
                "group"
                if isinstance(group, pd.DataFrame)
                else getattr(group, "name", "group") or "group"
            )

            if isinstance(group, DataArray):
                group = group.to_pandas()

            multikey_decode = None
            if isinstance(group, pd.DataFrame):
                group, multikey_decode = _encode_multikey_group(group)

            assert isinstance(group, pd.Series)
            ds = self._grouped_sum(group, data)

            if multikey_decode is not None:
                ds = _restore_multikey_index(
                    ds,
                    multikey_decode,
                    stacked_survives=multikey_frame is None or observed,
                )

            ds = ds.rename({GROUP_DIM: final_group_name})
            if multikey_frame is not None and not observed:
                ds = ds.unstack(
                    final_group_name, fill_value=LinearExpression._fill_value
                )
        else:
            grouped = self._dataset_groupby(dense)

            def func(ds: Dataset) -> Dataset:
                ds = LinearExpression._sum(ds, str(grouped._group_dim))
                ds = ds.assign_coords({TERM_DIM: np.arange(len(ds._term))})
                return ds

            ds = grouped.map(func)

        ds = _restore_group_dim_position(ds, original_dims, grouped_dims)
        if FACTOR_DIM in ds.vars.dims:
            return cast(LinearExpression, QuadraticExpression(ds, self.model))
        return LinearExpression(ds, self.model)

    def _relation_sum(self, relation: Relation) -> LinearExpression:
        """
        Sum over a relation: every row adds its member cell's terms to its
        group, so a member listed in several rows lands in several groups and
        one not listed in none, see :meth:`_members_sum`.
        """
        obj = self.obj
        assert isinstance(obj, LinearExpression)
        store = obj._store
        dims, members, group = store.dims, relation.members, relation.group
        if group in dims:
            raise ValueError(
                f"relation group column {group!r} must not name an "
                f"existing dimension {list(dims)}."
            )
        for m in members:
            if m not in dims:
                raise ValueError(
                    f"relation member column {m!r} must name a dimension "
                    f"of {list(dims)}."
                )
        positions = {
            m: _positions(store.grid.indexes[m], relation.frame[m]).to_numpy()
            for m in members
        }
        labels = _to_numpy(relation.frame[group])
        res = self._members_sum(positions, labels, group)
        if relation.groups is not None:
            res = res.reindex({group: relation.groups.rename(group)}).fillna(0)
        return res

    def _sums_cells(self, group: Any) -> bool:
        """
        Whether ``group`` is a multi-dimensional DataArray grouper that
        :meth:`_cells_sum` serves: it matches the expression's dims by
        position and its name names no dim it keeps.
        """
        obj = self.obj
        if not (
            isinstance(obj, LinearExpression)
            and isinstance(group, DataArray)
            and group.ndim > 1
        ):
            return False
        sizes = obj.sizes
        kept = set(obj.coord_dims) - set(group.dims)
        fits = all(sizes.get(d) == n for d, n in group.sizes.items())
        return fits and (group.name or "group") not in kept

    def _cells_sum(self, group: DataArray) -> LinearExpression:
        """
        Sum over the multi-dimensional grouper ``group``: every cell over its
        dims is a member of the group its value names, as for a relation
        listing each cell once.
        """
        positions = np.indices(group.shape).reshape(group.ndim, -1)
        members = {str(d): p for d, p in zip(group.dims, positions)}
        name = str(group.name or "group")
        return self._members_sum(members, group.to_numpy().reshape(-1), name)

    def _members_sum(
        self, positions: Mapping[str, np.ndarray], labels: np.ndarray, group: str
    ) -> LinearExpression:
        """
        Sum the member cells at ``positions``, one per entry of ``labels``,
        into the groups ``labels`` names. The member cells are gathered by a
        vectorised :meth:`~BaseExpression.isel`, rows sorted by group, and
        summed by group as a series grouper over the rows; the group dim
        takes the slot of the first member dim.
        """
        obj = self.obj
        assert isinstance(obj, LinearExpression)
        dims = obj._store.dims
        codes, _ = pd.factorize(labels, sort=True)
        order = np.argsort(codes, kind="stable")
        rows = pd.RangeIndex(len(order), name=RELATION_DIM)
        indexers = {m: DataArray(p[order], coords=[rows]) for m, p in positions.items()}
        grouper = pd.Series(labels[order], index=rows, name=group)
        res = obj.isel(indexers).groupby(grouper).sum()
        slot = min(dims.index(m) for m in positions)
        kept = [d for d in dims if d not in positions]
        order_dims = [*kept[:slot], group, *kept[slot:]]
        return LinearExpression._from_store(
            res._store.transpose(order_dims), self.model
        )

    def _grouped_sum(self, group: pd.Series, data: Dataset | None = None) -> Dataset:
        """
        Sum groups by scattering all terms directly into the final padded arrays.

        Every group member keeps its block of ``nterm`` terms, so the resulting
        term dimension has size ``max_group_size * nterm`` and smaller groups are
        padded with fill values. The group dimension replaces the grouped one in
        place: all surviving dimensions are passed as core dims, so ``apply_ufunc``
        emits the target axis order and the padded arrays are allocated once,
        contiguous. The constant is reduced before the term scatters so its
        temporaries are freed before the padded arrays exist, keeping peak memory
        at input + result. Dask arrays are collapsed to a single chunk (no per-dim
        parallelism) since every dimension is now a core dim.
        """
        data = self.data if data is None else data
        group_dim = group.index.name
        fill_value = LinearExpression._fill_value

        if data.chunks:
            data = data.chunk(-1)

        codes, unique_groups = pd.factorize(group, sort=True)
        if (codes == -1).any():
            raise ValueError(
                "Cannot group by a pandas object containing NaN values. "
                "Drop or fill the corresponding entries before grouping."
            )

        n_groups = len(unique_groups)
        max_size = int(np.bincount(codes, minlength=n_groups).max()) if n_groups else 0
        position_in_group = pd.Series(codes).groupby(codes).cumcount().to_numpy()
        nterm = data.sizes[TERM_DIM]

        def scatter(da: DataArray, fill: Any) -> DataArray:
            """
            Scatter each member's terms into its group's padded slot, keeping
            the grouped dimension's position.
            """
            da = da.transpose(..., TERM_DIM)
            dims_in = list(da.dims)
            group_axis = dims_in.index(group_dim)
            target = [GROUP_DIM if d == group_dim else d for d in dims_in]

            def scatter_terms(values: np.ndarray) -> np.ndarray:
                surv_shape = [
                    n_groups if d == group_dim else s
                    for d, s in zip(dims_in, values.shape)
                    if d != TERM_DIM
                ]
                out = np.full((*surv_shape, nterm, max_size), fill, dtype=values.dtype)
                grouped = np.moveaxis(out, group_axis, 0)
                grouped[codes, ..., :, position_in_group] = np.moveaxis(
                    values, group_axis, 0
                )
                return out.reshape((*surv_shape, nterm * max_size))

            return xr.apply_ufunc(
                scatter_terms,
                da,
                input_core_dims=[dims_in],
                output_core_dims=[target],
                exclude_dims={group_dim, TERM_DIM},
                dask="parallelized",
                dask_gufunc_kwargs={
                    "output_sizes": {GROUP_DIM: n_groups, TERM_DIM: nterm * max_size}
                },
                output_dtypes=[da.dtype],
            )

        def group_sum(da: DataArray) -> DataArray:
            """
            Sum the constant term within each group, keeping the grouped
            dimension's position.
            """
            dims_in = list(da.dims)
            group_axis = dims_in.index(group_dim)
            target = [GROUP_DIM if d == group_dim else d for d in dims_in]

            def reduce(values: np.ndarray) -> np.ndarray:
                members = np.moveaxis(values, group_axis, 0)
                summed = np.zeros((n_groups, *members.shape[1:]), dtype=values.dtype)
                np.add.at(summed, codes, np.where(np.isnan(members), 0, members))
                return np.moveaxis(summed, 0, group_axis)

            return xr.apply_ufunc(
                reduce,
                da,
                input_core_dims=[dims_in],
                output_core_dims=[target],
                exclude_dims={group_dim},
                dask="parallelized",
                dask_gufunc_kwargs={"output_sizes": {GROUP_DIM: n_groups}},
                output_dtypes=[da.dtype],
            )

        const = group_sum(data.const)
        ds = Dataset(
            {
                "coeffs": scatter(data.coeffs, fill_value["coeffs"]),
                "vars": scatter(data.vars, fill_value["vars"]),
                "const": const,
            }
        )
        return ds.assign_coords({GROUP_DIM: unique_groups})

    def roll(self, **kwargs: Any) -> LinearExpression:
        """
        Roll the groupby object.

        **kwargs
            Arbitrary keyword arguments.

        Returns
        -------
        LinearExpression
            The result of rolling over the groups.
        """
        return self.map(Dataset.roll, **kwargs)


@dataclass
@forward_as_properties(rolling=["center", "dim", "obj", "rollings", "window"])
class LinearExpressionRolling:
    """
    GroupBy object specialized to grouping LinearExpression objects.
    """

    rolling: DatasetRolling
    model: Any
    store: CSRStore | None = None

    def sum(self, **kwargs: Any) -> LinearExpression:
        if self.store is not None:
            windows = self.rolling.construct("_rolling_term", fill_value=-1)
            rows = self.store._take_positions(windows["rows"])
            summed = rows.sum(["_rolling_term"])
            return LinearExpression._from_store(summed, self.model)
        data = self.rolling.construct("_rolling_term", keep_attrs=True)
        ds = (
            data[["coeffs", "vars"]]
            .rename({TERM_DIM: STACKED_TERM_DIM})
            .stack({TERM_DIM: [STACKED_TERM_DIM, "_rolling_term"]}, create_index=False)
        )
        ds = assign_fields(ds, const=data.const.sum("_rolling_term"))
        return LinearExpression(ds, self.model)


def _constant_polars(const: DataArray, columns: list[str]) -> pl.DataFrame:
    """
    The present cells of a constant expression in the long format of
    ``to_polars``: one row per non-NaN ``const``, the term ``columns`` null.
    """
    values = const.values.reshape(-1)
    df = pl.DataFrame({"const": values[~np.isnan(values)]})
    nulls = [pl.lit(None).alias(c) for c in columns if c != "const"]
    return df.with_columns(nulls).select(columns)


def _log_extra_rhs_dims(rhs: DataArray, dims: Iterable[Hashable]) -> None:
    """Log the dims a constant rhs adds to the expression's, each a copy of its rows."""
    if extra_dims := set(rhs.dims) - set(dims):
        logger.warning(
            f"Constant RHS contains dimensions {extra_dims} not present "
            f"in the expression, which might lead to inefficiencies. "
            f"Consider collapsing the dimensions by taking min/max."
        )


def _grid_of(ds: Dataset | DataArray, dims: tuple[str, ...]) -> Grid | None:
    """
    The grid of ``ds`` over ``dims``, or None if ``ds`` leaves it: other or
    unlabelled dimensions, a MultiIndex, or coordinates that are no auxiliary
    coordinates of the grid.
    """
    indexes = ds.indexes
    if set(ds.dims) != set(dims) or not set(dims) <= set(indexes):
        return None
    if any(isinstance(indexes[d], pd.MultiIndex) for d in dims):
        return None
    grid = Grid.from_dataset(ds, dims)
    return grid if set(ds.coords) == set(dims) | set(grid.aux) else None


def _on_grid_positions(grid: Grid, indexers: Mapping[Any, Any]) -> bool:
    """Whether ``indexers`` picks dims of ``grid`` by integer or slice only."""
    return all(
        d in grid.indexes
        and isinstance(i, slice | int | np.integer)
        and not isinstance(i, bool)
        for d, i in indexers.items()
    )


def _const_grid(grid: Grid, const: DataArray) -> Grid | None:
    """
    ``grid`` carrying the auxiliary coordinates of ``const``, or None if
    ``const`` does not lie on ``grid`` or its coordinates clash with it.
    """
    own = Grid.from_dataset(const, grid.dims)
    merged = replace(grid, aux=grid.aux | own.aux)
    held = set(const.coords) <= {*grid.dims, *own.aux}
    fits = held and set(const.dims) == set(grid.dims) and own.same_layout(grid)
    return merged if fits and merged == replace(grid, aux=own.aux | grid.aux) else None


def _check_full_const(value: Any, like: DataArray) -> None:
    """
    Raise if the constant ``value``, aligned to ``like``, is missing at a cell
    where ``like`` is present: a NaN (§5) or an uncovered coordinate. A NaN
    where ``like`` is absent keeps that cell absent.
    """
    value = DataArray(value)
    missing = value.broadcast_like(like).isnull() & like.notnull()
    if not missing.any():
        return
    if value.isnull().any():
        check_user_nan("`const`")
    raise ValueError(
        "The assigned `const` does not cover every coordinate of the "
        "expression. Reindex it to the expression's coordinates first, "
        "e.g. with .reindex_like(expr.const, fill_value=0)."
    )


def _without_contracted_aux(
    expr: LinearExpression, other: DataArray, contracted: Sequence[Hashable]
) -> tuple[LinearExpression, DataArray]:
    """
    ``expr`` and ``other`` without the aux coords that lie solely on the
    ``contracted`` dims of a ``@`` and name a dim of the other operand: they
    vanish with the contraction, so they are no §11 clash.
    """

    def clashing(a: Any, b: Any) -> list[Hashable]:
        return [
            n
            for n, c in a.coords.items()
            if n not in a.dims and c.ndim and set(c.dims) <= set(contracted)
            if n in b.dims
        ]

    if names := clashing(expr, other):
        expr = expr.drop_vars(names)
    if names := clashing(other, expr):
        other = other.drop_vars(names)
    return expr, other


def _densified_operand(other: DataArray, reason: str) -> DataArray:
    """
    ``other``, a pydata/sparse-backed operand, densified with a
    :class:`~linopy.constants.PerformanceWarning` naming ``reason``.

    Unlike the conversion notice, the warning is on by default in a dense
    model too, since a pydata/sparse operand is always passed on purpose;
    only ``options["warn_on_densify"] = False`` silences it.
    """
    if options["warn_on_densify"] is not False:
        warn_outside_linopy(
            f"Sparse (pydata/sparse) operand densified: {reason}.", PerformanceWarning
        )
    return other.copy(data=other.data.todense())


class BaseExpression(ABC):
    __slots__ = ("_model",)
    __array_ufunc__ = None
    __array_priority__ = 10000
    __pandas_priority__ = 10000

    _fill_value = FILL_VALUE

    @property
    @abstractmethod
    def flat(self) -> pd.DataFrame: ...

    @abstractmethod
    def to_polars(self) -> pl.DataFrame: ...

    @abstractmethod
    def linear_terms(self) -> tuple[np.ndarray, np.ndarray]: ...

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name, method in list(vars(cls).items()):
            inherited = getattr(super(cls, cls), name, None)
            if getattr(inherited, "keeps_name", False):
                setattr(cls, name, keeps_name(method))

    def __init__(self, data: Dataset | Any | None, model: Model) -> None:
        from linopy.model import Model

        if not isinstance(model, Model):
            raise ValueError("model must be an instance of linopy.Model")

        self._model = model
        self._set_data(expression_dataset(data, model))

    @abstractmethod
    def _set_data(self, data: Dataset) -> None:
        """Replace the expression's content by the normalized dataset ``data``."""

    def _assign_fields(self, **fields: Any) -> None:
        self._set_data(assign_fields(self.data, **fields))

    def _fallback(self, reason: Reason | None) -> Self:
        """This expression, see :meth:`LinearExpression._fallback`; dense already."""
        return self

    def __repr__(self) -> str:
        """
        Print the expression arrays.
        """
        max_lines = options["display_max_rows"]
        dims = list(self.coord_dims)
        dim_names = self.coord_names
        ndim = len(dims)
        dim_sizes = list(self.coord_sizes.values())
        size = np.prod(dim_sizes)  # that the number of theoretical printouts
        lines = []

        header_string = f"{self.type} (sparse)" if self.is_sparse else self.type

        if size > 1 or ndim > 0:
            row_labels = get_printout_labels(self.coords.to_dataset(), dims)
            for indices in generate_indices_for_printout(dim_sizes, max_lines):
                if indices is None:
                    lines.append("\t\t...")
                else:
                    coord = [row_labels[i][ind] for i, ind in enumerate(indices)]
                    expr = format_single_expression(
                        *self._printout_cell(indices), self.model
                    )
                    lines.append(format_coord(coord) + f": {expr}")

            shape_str = ", ".join(f"{d}: {s}" for d, s in zip(dim_names, dim_sizes))
            underscore = "-" * (len(shape_str) + len(header_string) + 4)
            lines.insert(0, f"{header_string} [{shape_str}]:\n{underscore}")
        elif size == 1:
            expr = format_single_expression(*self._printout_cell(()), self.model)
            lines.append(f"{header_string}\n{'-' * len(header_string)}\n{expr}")
        else:
            lines.append(f"{header_string}\n{'-' * len(header_string)}\n<empty>")

        return "\n".join(lines)

    def _printout_cell(
        self, indices: tuple[Any, ...]
    ) -> tuple[np.ndarray, np.ndarray, Any]:
        """Coefficients, variable labels and constant of one cell of the repr."""
        return (
            self.coeffs.values[indices],
            self.vars.values[indices],
            self.const.values[indices],
        )

    @property
    def is_sparse(self) -> bool:
        """Whether the expression is backed by a sparse CSR matrix (:mod:`linopy.csr`)."""
        return False

    @property
    def is_constant(self) -> bool:
        """True if the expression contains no variables."""
        vars_ = self.data.vars.values
        return not self.data.sizes[TERM_DIM] or bool(vars_.size and vars_.max() < 0)

    def print(self, display_max_rows: int = 20, display_max_terms: int = 20) -> None:
        """
        Print the linear expression.

        Parameters
        ----------
        display_max_rows : int
            Maximum number of rows to be displayed.
        display_max_terms : int
            Maximum number of terms to be displayed.
        """
        with options as opts:
            opts.set_value(
                display_max_rows=display_max_rows, display_max_terms=display_max_terms
            )
            print(self)

    @abstractmethod
    def __add__(self, other: SideLike) -> Self | QuadraticExpression: ...

    @abstractmethod
    def __radd__(self, other: SideLike) -> Self: ...

    @abstractmethod
    def __sub__(self, other: SideLike) -> Self | QuadraticExpression: ...

    @abstractmethod
    def __rsub__(self, other: SideLike) -> Self: ...

    @abstractmethod
    def __mul__(self, other: SideLike) -> Self | QuadraticExpression: ...

    @abstractmethod
    def __rmul__(self, other: SideLike) -> Self | QuadraticExpression: ...

    @abstractmethod
    def __matmul__(self, other: SideLike) -> Self | QuadraticExpression: ...

    @abstractmethod
    def __pow__(self, other: int) -> QuadraticExpression: ...

    def __neg__(self) -> Self:
        """
        Get the negative of the expression.
        """
        data = assign_fields(self.data, coeffs=-self.coeffs, const=-self.const)
        return self.__class__(data, self.model)

    def _multiply_by_linear_expression(
        self, other: LinearExpression | ScalarLinearExpression
    ) -> LinearExpression | QuadraticExpression:
        if isinstance(other, ScalarLinearExpression):
            other = other.to_linexpr()

        if other.is_constant:
            return cast(
                LinearExpression, self._apply_constant_op(other.const, operator.mul)
            )
        if self.is_constant:
            return cast(
                LinearExpression, other._apply_constant_op(self.const, operator.mul)
            )

        if other.nterm > 1:
            if self.nterm > 1:
                raise TypeError("Multiplication of multiple terms is not supported.")
            # The product is symmetric, so a one-term factor on the left is handled
            # the same way as on the right.
            return other._multiply_by_linear_expression(cast(LinearExpression, self))

        # multiplication: (v1 + c1) * (v2 + c2) = v1 * v2 + c1 * v2 + c2 * v1 + c1 * c2
        # with v being the variables and c the constants
        # merge on factor dimension only returns v1 * v2 + c1 * c2
        enforce_merge_dims(
            [self.data, other.data],
            concat_dim=FACTOR_DIM,
            joinable=False,
        )
        ds = other.data[["coeffs", "vars"]].sel(_term=0).broadcast_like(self.data)
        ds = assign_fields(ds, const=other.const)
        join: JoinOptions = (
            "override" if coord_sizes_agree([self.data, ds]) else "outer"
        )
        res = merge([self, ds], dim=FACTOR_DIM, cls=QuadraticExpression, join=join)
        if self.has_constant:
            res = res + other.reset_const() * self.const.fillna(0)
        if other.has_constant:
            res = res + self.reset_const() * other.const.fillna(0)
        return cast(QuadraticExpression, res)

    def _align_constant(
        self,
        other: DataArray,
        fill_value: FillValueLike = 0,
        join: JoinOptions | None = None,
    ) -> tuple[DataArray, DataArray, bool]:
        """
        Align a constant DataArray with self.const.

        Parameters
        ----------
        other : DataArray
            The constant to align.
        fill_value : float or ABSENT, default: 0
            Value the constant takes at the positions the join creates.
            ``ABSENT`` fills both sides with NaN, so the created position
            comes out absent instead of carrying either operand's value.
        join : str, optional
            Alignment method. When None, shared dims must carry identical
            labels in identical order.

        Returns
        -------
        self_const : DataArray
            The expression's const, potentially reindexed.
        aligned : DataArray
            The aligned constant.
        needs_data_reindex : bool
            Whether the expression's data needs reindexing. ``False`` whenever
            the shared-dim indexes already agree (``override`` / ``left`` /
            ``exact``), so the caller skips a full-dataset ``reindex_like``
            deepcopy on the hot multiply/add path; only the label-changing
            joins (inner / outer / right) return ``True``.

        Notes
        -----
        The §11 aux-coord check runs on every join path — gating it behind
        ``join is None`` would let ``join="override"`` silently drop a
        conflicting coord (#295). The ``exact`` mismatch is detected here
        rather than by ``xr.align(join="exact")``, whose wording is not
        API-stable across xarray releases.
        """
        enforce_aux_conflict([self.const, other])
        other_fill = {other.name: join_fill(fill_value, 0)}
        if join is None:
            join = "exact"

        if join == "override":
            _check_override_sizes(self.const, other)
            return self.const, other.assign_coords(coords=self.coords), False
        if join == "left":
            aligned = other.reindex_like(self.const, fill_value=other_fill)
            return self.const, aligned, False
        if join == "exact":
            mismatch = first_mismatched_dim(self.const, other)
            if mismatch is not None:
                raise ValueError(_shared_dim_mismatch_message(*mismatch))
            return self.const, other, False
        self_const, aligned = xr.align(
            self.const, other, join=join, fill_value=other_fill
        )
        self_fill = np.nan if isinstance(fill_value, AbsentType) else 0
        self_const = reindex_like_if_needed(self.const, self_const, self_fill)
        return self_const, aligned, True

    def _broadcast_and_align(
        self,
        other: ConstantLike,
        fill_value: FillValueLike,
        join: JoinOptions | None,
    ) -> tuple[DataArray, DataArray, bool]:
        """
        Broadcast a constant operand, enforce §5 on its NaN, and align it.

        The scalar check is not covered by the array check below: an expression
        with an empty dimension has no position for a NaN scalar to show up in.
        """
        if is_nan_scalar(other):
            check_user_nan()
        if isinstance(other, DataArray):
            # §11 before the broadcast, which fails on a clash with xarray's text
            enforce_no_multiindex(other, context="The constant")
            enforce_aux_conflict([self.const, other])
        da = broadcast_to_coords(other, coords=self.coords, strict=False)
        if da.isnull().any():
            check_user_nan()
        return self._align_constant(da, fill_value=fill_value, join=join)

    def _reindexed_to(self, const: DataArray, needs_data_reindex: bool) -> Self:
        """Reindex the terms onto ``const`` when the join moved labels."""
        if not needs_data_reindex:
            return self
        data = self.data.reindex_like(const, fill_value=self._fill_value)
        return self.__class__(data, self.model)

    def _combined_with_constant(
        self,
        self_const: DataArray,
        operand: Any,
        op: Callable[[Any, Any], Any],
        *,
        needs_data_reindex: bool,
        scale: bool,
    ) -> Self:
        """
        Combine the aligned constant ``operand`` into ``const`` with ``op``,
        and into the coefficients too if ``scale``.
        """
        expr = self._reindexed_to(self_const, needs_data_reindex)
        fields = {"const": op(self_const, operand)}
        check_arithmetic_nan(fields["const"], op, operand, self_const)
        if scale:
            fields["coeffs"] = op(expr.coeffs, operand)
            check_arithmetic_nan(fields["coeffs"], op, operand, labels=expr.vars)
        return self.__class__(assign_fields(expr.data, **fields), self.model)

    def _apply_constant_op(
        self,
        other: ConstantLike,
        op: Callable[[Any, Any], Any],
        *,
        join: JoinOptions | None = None,
        fill_value: FillValueLike = None,
    ) -> Self:
        """
        Combine a constant operand into the expression with ``op``.

        ``fill_value`` is what the operand takes at join-created positions and
        defaults to the identity of ``op``. Addition touches the constant only;
        multiplication and division scale the coefficients too.
        """
        scale = op is not operator.add
        if fill_value is None:
            fill_value = np.inf if op is operator.truediv else 0
        if not scale and join is None and np.isscalar(other):
            if is_nan_scalar(other):
                check_user_nan()
            return self._combined_with_constant(
                self.const, other, op, needs_data_reindex=False, scale=False
            )
        self_const, da, needs_reindex = self._broadcast_and_align(
            other, fill_value, join
        )
        return self._combined_with_constant(
            self_const, da, op, needs_data_reindex=needs_reindex, scale=scale
        )

    def __truediv__(self, other: SideLike) -> Self:
        other = as_constant(other)
        try:
            if isinstance(other, SUPPORTED_EXPRESSION_TYPES):
                raise TypeError(
                    "unsupported operand type(s) for /: "
                    f"{type(self)} and {type(other)}"
                    "Non-linear expressions are not yet supported."
                )
            return self._apply_constant_op(other, operator.truediv)
        except TypeError:
            return NotImplemented

    def __le__(self, rhs: SideLike) -> Constraint:
        return self.to_constraint(LESS_EQUAL, rhs)

    def __ge__(self, rhs: SideLike) -> Constraint:
        return self.to_constraint(GREATER_EQUAL, rhs)

    def __eq__(self, rhs: SideLike) -> Constraint:  # type: ignore[override]
        return self.to_constraint(EQUAL, rhs)

    def __gt__(self, other: Any) -> NotImplementedType:
        raise NotImplementedError(
            "Inequalities only ever defined for >= rather than >."
        )

    def __lt__(self, other: Any) -> NotImplementedType:
        raise NotImplementedError(
            "Inequalities only ever defined for >= rather than >."
        )

    def add(
        self,
        other: SideLike,
        join: JoinOptions | None = None,
        fill_value: FillValueLike = None,
    ) -> Self | QuadraticExpression:
        """
        Add an expression to others.

        Parameters
        ----------
        other : expression-like
            The expression to add.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.
        fill_value : float or ABSENT, optional
            Value the constant operand takes at the positions the join creates.
            Defaults to 0, the additive identity. ``linopy.ABSENT`` keeps those
            positions absent instead of filling them, for a constant or an
            expression ``other`` alike. Requires an explicit ``join``.
        """
        check_join_fill_value(fill_value, join)
        if join is None:
            return self.__add__(other)
        if isinstance(other, CONSTANT_TYPES):
            return self._apply_constant_op(
                other, operator.add, join=join, fill_value=fill_value
            )
        if fill_value is not None and not isinstance(fill_value, AbsentType):
            raise ValueError(
                "A numeric fill_value= applies to constant operands only. An "
                "expression that is missing at a label contributes the zero "
                "expression, or nothing at all with fill_value=linopy.ABSENT."
            )
        other = as_expression(other, model=self.model, dims=self.coord_dims)
        if isinstance(self, LinearExpression) and isinstance(
            other, QuadraticExpression
        ):
            return merge(
                [self.to_quadexpr(), other],
                cls=QuadraticExpression,
                join=join,
                fill_value=fill_value,
            )
        if isinstance(self, QuadraticExpression) and isinstance(
            other, LinearExpression
        ):
            other = other.to_quadexpr()
        return merge(
            [self, other], cls=self.__class__, join=join, fill_value=fill_value
        )

    def sub(
        self,
        other: SideLike,
        join: JoinOptions | None = None,
        fill_value: FillValueLike = None,
    ) -> Self | QuadraticExpression:
        """
        Subtract others from expression.

        Parameters
        ----------
        other : expression-like
            The expression to subtract.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.
        fill_value : float or ABSENT, optional
            Value the subtrahend takes at the positions the join creates.
            Defaults to 0; ``linopy.ABSENT`` keeps them absent, for a constant
            or an expression ``other`` alike. Requires an explicit ``join``.
        """
        if join is None and fill_value is None:
            return cast("Self | QuadraticExpression", self.__sub__(other))
        return self.add(
            -other, join=join, fill_value=None if fill_value is None else -fill_value
        )

    def mul(
        self,
        other: SideLike,
        join: JoinOptions | None = None,
        fill_value: FillValueLike = None,
    ) -> Self | QuadraticExpression:
        """
        Multiply the expr by a factor.

        Parameters
        ----------
        other : expression-like
            The factor to multiply by.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.
        fill_value : float or ABSENT, optional
            Value the factor takes at the positions the join creates. Defaults
            to 0, so a term without a factor evaluates to zero;
            ``linopy.ABSENT`` keeps them absent instead. Requires an explicit
            ``join``.
        """
        check_join_fill_value(fill_value, join)
        if join is None:
            return self.__mul__(other)
        if isinstance(other, SUPPORTED_EXPRESSION_TYPES):
            raise TypeError(
                "join parameter is not supported for expression-expression multiplication"
            )
        return self._apply_constant_op(
            other, operator.mul, join=join, fill_value=fill_value
        )

    def div(
        self,
        other: VariableLike | ConstantLike,
        join: JoinOptions | None = None,
        fill_value: FillValueLike = None,
    ) -> Self | QuadraticExpression:
        """
        Divide the expr by a factor.

        Parameters
        ----------
        other : constant-like
            The divisor.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.
        fill_value : float or ABSENT, optional
            Value the divisor takes at the positions the join creates. By
            default that term evaluates to zero; pass ``1`` to keep it
            unscaled, or ``linopy.ABSENT`` to keep it absent. Requires an
            explicit ``join``.
        """
        check_join_fill_value(fill_value, join)
        if join is None:
            return self.__truediv__(other)
        if isinstance(other, SUPPORTED_EXPRESSION_TYPES):
            raise TypeError(
                "unsupported operand type(s) for /: "
                f"{type(self)} and {type(other)}. "
                "Non-linear expressions are not yet supported."
            )
        return self._apply_constant_op(
            other, operator.truediv, join=join, fill_value=fill_value
        )

    def le(
        self,
        rhs: SideLike,
        join: JoinOptions | None = None,
    ) -> Constraint:
        """
        Less than or equal constraint.

        Parameters
        ----------
        rhs : expression-like
            Right-hand side of the constraint.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.
        """
        return self.to_constraint(LESS_EQUAL, rhs, join=join)

    def ge(
        self,
        rhs: SideLike,
        join: JoinOptions | None = None,
    ) -> Constraint:
        """
        Greater than or equal constraint.

        Parameters
        ----------
        rhs : expression-like
            Right-hand side of the constraint.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.
        """
        return self.to_constraint(GREATER_EQUAL, rhs, join=join)

    def eq(
        self,
        rhs: SideLike,
        join: JoinOptions | None = None,
    ) -> Constraint:
        """
        Equality constraint.

        Parameters
        ----------
        rhs : expression-like
            Right-hand side of the constraint.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.
        """
        return self.to_constraint(EQUAL, rhs, join=join)

    def pow(self, other: int) -> QuadraticExpression:
        """
        Power of the expression with a coefficient.
        """
        return self.__pow__(other)

    def dot(self, other: SideLike) -> Self | QuadraticExpression:
        """
        Matrix multiplication with other, similar to xarray dot.

        Identical to ``@``. For a :class:`LinearExpression` that includes the
        sparse contraction; :class:`QuadraticExpression` always takes
        the dense path. The result is CSR-backed for a sparse model
        (``Model(sparse=True)``) or a CSR-backed input.

        Accepts a pydata/sparse-backed DataArray; see
        :meth:`LinearExpression.__matmul__`.
        """
        return self.__matmul__(other)

    @keeps_name
    def __getitem__(
        self, selector: int | slice | list | tuple[Any, ...] | dict | DataArray
    ) -> Self:
        """
        Get selection from the expression.
        This is a wrapper around the xarray __getitem__ method. It returns a
        new LinearExpression object with the selected data.
        """
        data = Dataset({k: self.data[k][selector] for k in self.data}, attrs=self.attrs)
        return self.__class__(data, self.model)

    @property
    def attrs(self) -> dict[Any, Any]:
        """
        Get the attributes of the expression
        """
        return self.data.attrs

    @property
    def coords(self) -> DatasetCoordinates:
        """
        Get the coordinates of the expression
        """
        return self.data.coords

    @property
    def indexes(self) -> Indexes:
        """
        Get the indexes of the expression
        """
        return self.data.indexes

    @property
    def sizes(self) -> Frozen:
        """
        Get the sizes of the expression
        """
        return self.data.sizes

    @property
    def ndim(self) -> int:
        """
        Get the number of dimensions.
        """
        return self.const.ndim

    @property
    def loc(self) -> LocIndexer:
        return LocIndexer(self)

    @property
    def type(self) -> str:
        return self.__class__.__name__

    @property
    def name(self) -> str:
        """
        Return the name of the variable.
        """
        return str(self.attrs["name"])

    @property
    @abstractmethod
    def data(self) -> Dataset: ...

    def _to_dataset(self) -> Dataset:
        """The dense dataset, without converting a sparse expression."""
        return self.data

    def _to_netcdf_ds(self) -> Dataset:
        """The dataset written to netcdf by :func:`linopy.io.to_netcdf`."""
        return self._to_dataset()

    @property
    def model(self) -> Model:
        return self._model

    @property
    def dims(self) -> tuple[Hashable, ...]:
        # do explicitly sort as in vars (same as in coeffs)
        return self.vars.dims

    @property
    def coord_dims(self) -> tuple[Hashable, ...]:
        return tuple(k for k in self.dims if k not in HELPER_DIMS)

    @property
    def coord_sizes(self) -> dict[Hashable, int]:
        return {k: self.sizes[k] for k in self.coord_dims}

    @property
    def coord_names(self) -> list[str]:
        return get_dims_with_index_levels(self.coords.to_dataset(), self.coord_dims)

    @property
    def vars(self) -> DataArray:
        """Variable labels referenced by each term of the expression."""
        return self.data.vars

    @vars.setter
    def vars(self, value: DataArray) -> None:
        self._assign_fields(vars=value)

    @property
    def coeffs(self) -> DataArray:
        """Coefficient applied to each term of the expression."""
        return self.data.coeffs

    @coeffs.setter
    def coeffs(self, value: DataArray) -> None:
        self._assign_fields(coeffs=value)

    @property
    def const(self) -> DataArray:
        """Constant offset added to the expression."""
        return self.data.const

    @const.setter
    def const(self, value: DataArray) -> None:
        _check_full_const(value, self.const)
        self._assign_fields(const=value)

    def _assign_coords(self, **coords: Any) -> Self:
        """
        Reassign coordinate values on the expression, keeping the shape.

        Internal: values-only replacement of existing dimension coordinates,
        used by :meth:`linopy.Model.assign_coords`. No relabeling, no
        reindexing, no shape change, and the order of the underlying data is
        preserved.
        """
        self._set_data(reassign_coords(self.data, **coords))
        return self

    @property
    def has_constant(self) -> DataArray:
        return self.const.any()

    # create a dummy for a mask, which can be implemented later
    @property
    def mask(self) -> None:
        return None

    @has_optimized_model
    def _label_solution(self, labels: np.ndarray) -> np.ndarray:
        """
        Solution values indexed by variable label, with a trailing NaN that
        label ``-1`` reads.

        Raises if ``labels`` reference variables missing from the model.
        """
        m = self.model
        known = np.append(m.variables.label_index.label_to_pos != -1, True)
        if not known[labels].all():
            raise KeyError("Expression references variables missing from the model.")
        sol = np.full(m._xCounter + 1, np.nan)
        for var in m.variables.data.values():
            sol[var.labels.values] = var.solution.values
        sol[-1] = np.nan
        return sol

    def _map_solution(self) -> DataArray:
        """
        Replace variable labels by solution values.
        """
        labels = self.vars
        values = self._label_solution(labels.values)[labels.values]
        return xr.DataArray(values, dims=labels.dims, coords=labels.coords)

    def sum(
        self,
        dim: DimsLike | None = None,
        drop_zeros: bool = False,
    ) -> Self:
        """
        Sum the expression over all or a subset of dimensions.

        This stack all terms of the dimensions, that are summed over, together.

        Parameters
        ----------
        dim : str/list, optional
            Dimension(s) to sum over. The default is None which results in all
            dimensions.

        Returns
        -------
        linopy.LinearExpression
            Summed expression.
        """
        res = self.__class__(self._sum(self, dim=dim), self.model)

        if drop_zeros:
            res = res.densify_terms()

        return res

    def cumsum(
        self,
        dim: DimsLike | None = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
        **kwargs: Any,
    ) -> LinearExpression:
        """
        Cumulated sum along a given axis.

        Docstring and arguments are borrowed from `xarray.Dataset.cumsum`

        Parameters
        ----------
        dim : str, Iterable of Hashable, "..." or None, default: None
            Name of dimension[s] along which to apply ``cumsum``. For e.g. ``dim="x"``
            or ``dim=["x", "y"]``. If "..." or None, will reduce over all dimensions.
        skipna : bool or None, optional
            If True, skip missing values (as marked by NaN). By default, only
            skips missing values for float dtypes; other dtypes either do not
            have a sentinel missing value (int) or ``skipna=True`` has not been
            implemented (object, datetime64 or timedelta64).
        keep_attrs : bool or None, optional
            If True, ``attrs`` will be copied from the original
            object to the new one.  If False, the new object will be
            returned without attributes.
        **kwargs : Any
            Additional keyword arguments passed on to the appropriate array
            function for calculating ``cumsum`` on this object's data.
            These could include dask-specific kwargs like ``split_every``.

        Returns
        -------
        linopy.expression.LinearExpression
        """
        # Along every dimensions, we want to perform cumsum along, get the size of the
        # dimension to pass that to self.rolling.
        if not dim or isinstance(dim, EllipsisType):
            dim = self.coord_dims
        elif isinstance(dim, str):
            dim = [dim]
        dim_dict = {dim_name: self.sizes[dim_name] for dim_name in dim}
        return self.rolling(dim=dim_dict).sum(keep_attrs=keep_attrs, skipna=skipna)

    def to_constraint(
        self, sign: SignLike, rhs: SideLike, join: JoinOptions | None = None
    ) -> Constraint:
        """
        Convert a linear expression to a constraint.

        Parameters
        ----------
        sign : str, array-like
            Sign(s) of the constraints.
        rhs : constant, Variable, LinearExpression
            Right-hand side of the constraint. A constant is broadcast onto
            the expression coordinates and aligned according to ``join``;
            NaN entries raise a ValueError.
        join : str, optional
            How to align coordinates. One of "outer", "inner", "left",
            "right", "exact", "override". When None (default), shared
            dimensions must carry identical labels (same labels, same
            order) — a reorder or a differing set raises.

        Returns
        -------
        Constraint with strict separation of the linear expressions of variables
        which are moved to the left-hand-side and constant values which are moved
        to the right-hand side.

        Notes
        -----
        The RHS is a user-supplied constant like any other operand: its NaN
        raises (§5) and ``sub`` does the §8 alignment, rather than a silent
        ``reindex_like``-pad that would mask a coordinate mismatch. An absent
        slot propagated into the RHS reads as "no constraint at this row" (§12).
        """
        rhs = as_constant(rhs)
        if self.is_constant and is_constant(rhs):
            raise ValueError(
                f"Both sides of the constraint are constant. At least one side must contain variables. {self} {rhs}"
            )

        if isinstance(rhs, int | float | np.number):
            if is_nan_scalar(rhs):
                check_user_nan()
        elif isinstance(rhs, CONSTANT_TYPES):
            rhs = self._broadcast_rhs(rhs)
            if rhs.isnull().any():
                check_user_nan()

        all_to_lhs = self.sub(rhs, join=join)
        if not isinstance(all_to_lhs, LinearExpression):
            raise TypeError("The lhs of a constraint must be a linear expression.")
        const = all_to_lhs.const
        return constraints.Constraint(
            all_to_lhs.reset_const(),
            sign,
            const.copy(deep=False, data=0.0 - const.values),
            self.model,
        )

    def _broadcast_rhs(self, rhs: ConstantLike) -> DataArray:
        """Broadcast a constant RHS onto the expression's coordinates."""
        if isinstance(rhs, DataArray):
            # §11 before the broadcast, which fails on a clash with xarray's text
            enforce_no_multiindex(rhs, context="The constant")
            enforce_aux_conflict([self.const, rhs])
        rhs = broadcast_to_coords(rhs, coords=self.coords, strict=False)
        _log_extra_rhs_dims(rhs, self.coord_dims)
        return rhs

    def reset_const(self) -> Self:
        """
        Reset the constant of the linear expression to zero.
        """
        return self.__class__(self.data[["coeffs", "vars"]], self.model)

    def isnull(self) -> DataArray:
        """
        Get a boolean mask reporting which slots are absent.

        A slot is absent iff ``const`` is NaN (§3) — every operator propagates
        const NaN from an absent operand, so this is the universal signal. A
        term with ``vars == -1`` is a *dead term* (contributes nothing), not a
        slot-level absence: ``fillna(value)`` revives an absent slot to a
        present constant while leaving the sentinel term in place.
        """
        return self.const.isnull()

    @keeps_name
    def where(
        self,
        cond: DataArray | Callable[[Any], DataArray],
        other: LinearExpression
        | int
        | float
        | DataArray
        | dict[str, float | int | DataArray]
        | None = None,
        drop: bool = False,
    ) -> Self:
        """
        Filter variables based on a condition.

        This operation call ``xarray.Dataset.where`` but sets the default
        fill value to -1 for variables and ensures preserving the linopy.LinearExpression type.

        Parameters
        ----------
        cond : DataArray or callable
            Locations at which to preserve this object's values. dtype must be `bool`.
            If a callable, it must expect this object as its only parameter.
        other : expression-like, DataArray or scalar, optional
            Data to use in place of values where cond is False.
            If a DataArray or a scalar is provided, it is only used to fill
            the missing values of constant values (`const`).
            If a DataArray, its coordinates must match this object's.
        drop : bool, default False
            Whether to drop the coordinate labels where ``cond`` is False
            throughout, as ``xarray.Dataset.where``.

        Returns
        -------
        linopy.LinearExpression or linopy.QuadraticExpression
        """
        enforce_no_multiindex(cond, context="The condition")
        enforce_no_multiindex(other, context="The constant")
        # Cannot set `other` if drop=True
        _other: dict[str, float] | dict[str, int | float | DataArray] | DataArray | None
        if other is None or other is np.nan:
            if not drop:
                _other = FILL_VALUE
            else:
                _other = None
        elif isinstance(other, int | float | DataArray):
            _other = {**self._fill_value, "const": other}
        else:
            _other = _expr_unwrap(other)
        cond = _expr_unwrap(cond)
        if isinstance(cond, DataArray):
            if helper_dims := set(HELPER_DIMS).intersection(cond.dims):
                raise ValueError(
                    f"Filtering by a DataArray with a helper dimension(s) ({helper_dims!r}) is not supported."
                )
        return self.__class__(
            self.data.where(cond, other=_other, drop=drop), self.model
        )

    @keeps_name
    def fillna(
        self,
        value: int
        | float
        | DataArray
        | Dataset
        | LinearExpression
        | dict[str, float | int | DataArray],
    ) -> Self:
        """
        Fill missing values with a given value.

        This method fills missing values in the data with a given value. It calls the `fillna` method of the underlying
        `xarray.Dataset` object, but sets the default fill value to -1 for variables and ensures that the output is of
        type `linopy.LinearExpression`.

        Parameters
        ----------
        value : scalar or array_like
            Value(s) to use to fill missing values. If a scalar is provided, it will be used to fill all missing values as a constant.
            If an array-like object is provided, it should have the same shape as the data and will be used to fill missing values element-wise as a constant.

        Returns
        -------
        linopy.LinearExpression or linopy.QuadraticExpression
            A new object with missing values filled with the given value.

        Notes
        -----
        This fills ``NaN`` entries only, which is how absence is carried.
        """
        enforce_no_multiindex(value, context="The constant")
        value = _expr_unwrap(value)
        if isinstance(value, DataArray | np.floating | np.integer | int | float):
            value = {"const": value}
        return self.__class__(self.data.fillna(value), self.model)

    def diff(self, dim: str, n: int = 1) -> Self:
        """
        Calculate the n-th order discrete difference along given axis.

        This operation call ``xarray.Dataset.diff`` but ensures preserving the
        linopy.LinearExpression type.

        Parameters
        ----------
        dim : str
            Dimension over which to calculate the finite difference.
        n : int, optional
            The number of times values are differenced.

        Returns
        -------
        linopy.LinearExpression or linopy.QuadraticExpression
        """
        return self - self.shift({dim: n})

    def groupby(
        self,
        group: DataFrame | Series | DataArray | Relation,
        restore_coord_dims: bool | None = None,
        **kwargs: Any,
    ) -> LinearExpressionGroupby:
        """
        Returns a LinearExpressionGroupBy object for performing grouped
        operations.

        Docstring and arguments are borrowed from `xarray.Dataset.groupby`

        Parameters
        ----------
        group : str, DataArray, IndexVariable, pandas.Series, pandas.DataFrame or linopy.Relation
            Array whose unique values should be used to group this array. If a
            string, must be the name of a variable contained in this dataset.
            A :class:`~linopy.long.Relation` maps members to groups, possibly
            several groups per member: ``sum`` adds each member to each of
            its groups.
        restore_coord_dims : bool, optional
            If True, also restore the dimension order of multi-dimensional
            coordinates.

        Returns
        -------
        grouped
            A `LinearExpressionGroupBy` containing the xarray groups and ensuring
            the correct return type.
        """
        kwargs = dict(restore_coord_dims=restore_coord_dims, **kwargs)
        return LinearExpressionGroupby(self, group, model=self.model, kwargs=kwargs)

    def rolling(
        self,
        dim: Mapping[Any, int] | None = None,
        min_periods: int | None = None,
        center: bool | Mapping[Any, bool] = False,
        **window_kwargs: int,
    ) -> LinearExpressionRolling:
        """
        Rolling window object.

        Docstring and arguments are borrowed from `xarray.Dataset.rolling`

        Parameters
        ----------
        dim : dict, optional
            Mapping from the dimension name to create the rolling iterator
            along (e.g. `time`) to its moving window size.
        min_periods : int, default: None
            Minimum number of observations in window required to have a value
            (otherwise result is NA). The default, None, is equivalent to
            setting min_periods equal to the size of the window.
        center : bool or mapping, default: False
            Set the labels at the center of the window.
        **window_kwargs : optional
            The keyword arguments form of ``dim``.
            One of dim or window_kwargs must be provided.

        Returns
        -------
        linopy.expression.LinearExpressionRolling
        """
        ds = self.data
        rolling = ds.rolling(
            dim=dim, min_periods=min_periods, center=center, **window_kwargs
        )
        return LinearExpressionRolling(rolling, model=self.model)

    @property
    def nterm(self) -> int:
        """
        Get the number of terms in the linear expression.
        """
        return len(self.data._term)

    @property
    def has_terms(self) -> DataArray:
        """
        Get a boolean array which is true at slots with at least one live term.

        A term is live when it references a variable (``vars != -1``). Slots
        without any live term arise from outer joins in
        :func:`merge <linopy.expressions.merge>`, from reindexing past the
        original coordinates, or from masking. In contrast to
        :meth:`isnull`, the constant is ignored: a slot carrying only a
        constant has no terms.

        Returns
        -------
        xr.DataArray

        Examples
        --------
        Mask out constraint rows whose left-hand side has no terms:

        >>> import linopy
        >>> import pandas as pd
        >>> m = linopy.Model()
        >>> x = m.add_variables(coords=[pd.RangeIndex(3, name="i")], name="x")
        >>> lhs = (1 * x).reindex(i=pd.RangeIndex(5, name="i"))
        >>> lhs.has_terms.values
        array([ True,  True,  True, False, False])
        """
        helper_dims = set(self.vars.dims).intersection(HELPER_DIMS)
        return (self.vars != -1).any(helper_dims).rename("has_terms")

    @property
    def variable_names(self) -> set[str]:
        """
        Get the names of the unique variables present in the expression.
        """
        all_labels = self._variable_labels()
        unique_labels = np.unique(all_labels[all_labels != -1])

        if len(unique_labels) == 0:
            return set()

        # Batch lookup variable names for all labels
        positions = self.model.variables.get_label_position(unique_labels)

        return {p[0] for p in positions if p[0] is not None}

    def _variable_labels(self) -> np.ndarray:
        """The variable labels of all terms, ``-1`` for an absent term."""
        return self.vars.values.ravel()

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Get the total shape of the linear expression.
        """
        assert self.vars.shape == self.coeffs.shape
        return self.vars.shape

    @property
    def size(self) -> int:
        """
        Get the total size of the linear expression.
        """
        return self.vars.size

    @property
    def empty(self) -> bool:
        """
        Get whether the linear expression is empty.
        """
        return not self.size

    def densify_terms(self) -> Self:
        """
        Move all non-zero term entries to the front and cut off all-zero
        entries in the term-axis.
        """
        data = self.data
        pruned = pruned_terms(data)
        return self if pruned is data else self.__class__(pruned, self.model)

    def equals(self, other: BaseExpression) -> bool:
        left, right = _dense_copies([self, other], None)
        return left.data.equals(_expr_unwrap(right))

    def __iter__(self) -> Iterator[Hashable]:
        return self.data.__iter__()

    @classmethod
    def _sum(
        cls,
        expr: BaseExpression | Dataset,
        dim: DimsLike | None = None,
    ) -> Dataset:
        data = _expr_unwrap(expr)
        if cls is QuadraticExpression:
            dim = dim or list(set(data.dims) - set(HELPER_DIMS))
        return summed(data, dim)

    def assign(self, **fields: Any) -> Self:
        """
        Assign the data variables ``fields``, replacing existing ones wholesale.

        An assigned ``const`` must cover every present cell of the expression
        without NaN, as for the ``const`` setter; NaN at an absent cell keeps it
        absent.
        """
        if "const" in fields:
            _check_full_const(fields["const"], self.const)
        data = self._fallback(f"assignment({', '.join(fields)})").data
        return self.__class__(assign_fields(data, **fields), self.model)

    # Wrapped function which would convert variable to dataarray

    assign_attrs = exprwrap(Dataset.assign_attrs)

    assign_coords = exprwrap(assign_flat_coords)

    astype = exprwrap(Dataset.astype)

    bfill = exprwrap(Dataset.bfill)

    broadcast_like = exprwrap(Dataset.broadcast_like, exclude=HELPER_DIMS)

    chunk = exprwrap(Dataset.chunk)

    drop = exprwrap(Dataset.drop)

    drop_vars = exprwrap(Dataset.drop_vars)

    drop_sel = exprwrap(Dataset.drop_sel)

    drop_isel = exprwrap(Dataset.drop_isel)

    expand_dims = exprwrap(Dataset.expand_dims)

    ffill = exprwrap(Dataset.ffill)

    sel = skip_full_indexers(exprwrap(Dataset.sel))

    @abstractmethod
    def _shallow_copy(self) -> Self:
        """A new expression on the same model sharing this one's arrays."""

    isel = exprwrap(Dataset.isel)

    shift = exprwrap(Dataset.shift)

    swap_dims = exprwrap(Dataset.swap_dims)

    set_index = exprwrap(Dataset.set_index)

    reindex = exprwrap(Dataset.reindex, fill_value=_fill_value)

    reindex_like = exprwrap(Dataset.reindex_like, fill_value=_fill_value)

    rename = exprwrap(Dataset.rename)

    reset_index = exprwrap(Dataset.reset_index)

    rename_dims = exprwrap(Dataset.rename_dims)

    roll = exprwrap(Dataset.roll)

    stack = exprwrap(Dataset.stack)

    unstack = exprwrap(Dataset.unstack)

    iterate_slices = iterate_slices


GenericExpression = TypeVar("GenericExpression", bound=BaseExpression)


class LinearExpression(BaseExpression):
    """
    A linear expression consisting of terms of coefficients and variables.

    The LinearExpression class is a subclass of xarray.Dataset which allows to
    apply most xarray functions on it. However most arithmetic operations are
    overwritten. Like this you can easily expand and modify the linear
    expression.

    Examples
    --------
    >>> from linopy import Model
    >>> import pandas as pd
    >>> m = Model()
    >>> x = m.add_variables(pd.Series([0, 0]), 1, name="x")
    >>> y = m.add_variables(4, pd.Series([8, 10]), name="y")

    Combining expressions:

    >>> expr = 3 * x
    >>> type(expr)
    <class 'linopy.expressions.LinearExpression'>

    >>> other = 4 * y
    >>> type(expr + other)
    <class 'linopy.expressions.LinearExpression'>

    Multiplying:

    >>> type(3 * expr)
    <class 'linopy.expressions.LinearExpression'>

    Summation over dimensions

    >>> type(expr.sum(dim="dim_0"))
    <class 'linopy.expressions.LinearExpression'>
    """

    __slots__ = ("_store", "_attrs")

    _store: Store
    _attrs: dict[Any, Any]

    @classmethod
    def _from_store(cls, store: Store, model: Model) -> Self:
        """Construct an expression holding ``store``."""
        obj = cls.__new__(cls)
        obj._model = model
        obj._store = store
        obj._attrs = {"name": None}
        return obj

    def __init__(self, data: Dataset | Any | None, model: Model) -> None:
        self._attrs = {"name": None}
        super().__init__(data, model)

    def _set_data(self, data: Dataset) -> None:
        self._store = DenseStore(absorb_absence(data), self._model)

    def _dense_store(self, reason: Reason | None) -> DenseStore:
        """
        The dense store; for a sparse expression a converted copy carrying
        the attributes, with a densify notice naming ``reason`` if given.
        """
        store = self._store
        if isinstance(store, DenseStore):
            return store
        if reason is None:
            _quiet_densify_notice()
        ds = store.to_dense(reason).ds.assign_attrs(self._attrs)
        return DenseStore(ds, self._model)

    @property
    def data(self) -> Dataset:
        """The dense Dataset; for a CSR-backed expression a converted copy."""
        return self._dense_store(None).ds

    def _to_dataset(self) -> Dataset:
        return self._store.to_dataset()

    def _to_netcdf_ds(self) -> Dataset:
        return self._store.to_netcdf_vars()

    def _fallback(self, reason: Reason | None) -> Self:
        """
        A dense copy for an operation without a sparse path, with a densify
        notice naming ``reason`` if given; the receiver keeps its store.
        """
        return type(self)._from_store(self._dense_store(reason), self._model)

    def __iter__(self) -> Iterator[Hashable]:
        store = self._store
        return iter(
            store.ds if isinstance(store, DenseStore) else ("const", "coeffs", "vars")
        )

    def _assign_coords(self, **coords: Any) -> Self:
        store = self._store
        if not isinstance(store, CSRStore):
            return super()._assign_coords(**coords)
        sizes = dict(zip(store.grid.dims, store.grid.shape))
        new_indexes = validate_coords_reassignment(sizes, coords, "dataset")
        self._store = store.with_grid(store.grid.with_indexes(new_indexes))
        return self

    def _assign_fields(self, **fields: Any) -> None:
        data = self._fallback(f"assignment({next(iter(fields))})").data
        self._set_data(assign_fields(data, **fields))

    @property
    def attrs(self) -> dict[Any, Any]:
        """
        Get the attributes of the expression; a CSR-backed expression keeps
        them next to its store.
        """
        if self.is_sparse:
            return self._attrs
        return super().attrs

    @property
    def is_sparse(self) -> bool:
        """
        Whether the expression is backed by a sparse CSR matrix
        (:mod:`linopy.csr`) instead of a dense Dataset. Reading ``.data``, or
        an operation without a sparse path, works on a dense copy.
        """
        return isinstance(self._store, CSRStore)

    @property
    def is_constant(self) -> bool:
        """True if the expression contains no variables."""
        return self._store.is_constant

    @property
    def coord_dims(self) -> tuple[Hashable, ...]:
        if self.is_sparse:
            return self._store.grid.dims
        return super().coord_dims

    @property
    def dims(self) -> tuple[Hashable, ...]:
        if self.is_sparse:
            return (*self._store.grid.dims, TERM_DIM)
        return super().dims

    @property
    def shape(self) -> tuple[int, ...]:
        if self.is_sparse:
            return (*self._store.grid.shape, self._store.nterm)
        return super().shape

    @property
    def size(self) -> int:
        if self.is_sparse:
            return int(np.prod(self.shape, dtype=np.int64))
        return super().size

    @property
    def sizes(self) -> Frozen:
        if self.is_sparse:
            return Frozen(dict(zip(self.dims, self.shape)))
        return super().sizes

    @property
    def coords(self) -> DatasetCoordinates:
        if self.is_sparse:
            return self._store.grid.to_dataset().coords
        return super().coords

    @property
    def indexes(self) -> Indexes:
        if self.is_sparse:
            return self._store.grid.to_dataset().indexes
        return super().indexes

    @property
    def const(self) -> DataArray:
        store = self._store
        if not isinstance(store, CSRStore):
            return super().const
        return store.grid.dataarray(store.const, name="const")

    @const.setter
    def const(self, value: DataArray) -> None:
        _check_full_const(value, self.const)
        store = self._store
        if isinstance(store, CSRStore) and isinstance(value, DataArray):
            const = value.broadcast_like(self.const)
            if (grid := _const_grid(store.grid, const)) is not None:
                flat = const.transpose(*grid.dims).to_numpy().reshape(-1)
                self._store = store.with_grid(grid).assign_const(flat)
                return
        self._assign_fields(const=value)

    @property
    def has_terms(self) -> DataArray:
        """
        Get a boolean array which is true at slots with at least one live
        term, see :attr:`BaseExpression.has_terms`.
        """
        store = self._store
        return store.dataarray(store.has_terms(), "has_terms")

    @property
    def solution(self) -> DataArray:
        """
        Get the optimal values of the expression.

        The function raises an error in case no model is set as a
        reference or the model is not optimized.
        """
        store = self._store
        return store.dataarray(store.solution(self._label_solution), "solution")

    def _combined_with_constant(
        self,
        self_const: DataArray,
        operand: Any,
        op: Callable[[Any, Any], Any],
        *,
        needs_data_reindex: bool,
        scale: bool,
    ) -> Self:
        const = op(self_const, operand)
        check_arithmetic_nan(const, op, operand, self_const)
        factor = operand if scale else None
        store = self._store.combine(const, op, factor, needs_data_reindex)
        if isinstance(store, str):
            dense = self._fallback(store)
            flags = {"needs_data_reindex": needs_data_reindex, "scale": scale}
            return dense._combined_with_constant(self_const, operand, op, **flags)
        return type(self)._from_store(store, self._model)

    def _apply_constant_op(
        self,
        other: ConstantLike,
        op: Callable[[Any, Any], Any],
        *,
        join: JoinOptions | None = None,
        fill_value: FillValueLike = None,
    ) -> Self:
        store = self._store
        if join is None and isinstance(store, DenseStore):
            operand = store.on_cells(other)
            if operand is not None:
                scale = op is not operator.add
                return type(self)._from_store(
                    store.combined(operand, op, scale), self._model
                )
        return super()._apply_constant_op(other, op, join=join, fill_value=fill_value)

    def _printout_cell(
        self, indices: tuple[Any, ...]
    ) -> tuple[np.ndarray, np.ndarray, Any]:
        if self.is_sparse:
            return self._store.cell(indices)
        return super()._printout_cell(indices)

    def _selected(
        self, select: Callable[[DataArray], DataArray], name: str
    ) -> Store | Reason:
        """
        Apply the dense selection ``select`` to the grid's row numbers and
        gather the selected rows, a row number of ``-1`` or NaN leaving the
        cell absent. The reason where the selection leaves the grid:
        unlabelled dimensions, or coordinates that are no auxiliary
        coordinates of the grid.
        """
        store = self._store
        reason = f"{name.strip('_')}(new dimensions or coordinates)"
        rows = select(store.grid.dataarray(np.arange(store.n_cells)))
        grid = _grid_of(rows, tuple(str(d) for d in rows.dims))
        if grid is None:
            return reason
        flat = rows.fillna(-1).to_numpy().reshape(-1).astype(np.int64)
        return store.take(flat, grid)

    def _gathered(
        self, name: str, dense: Callable[..., Self], /, *args: Any, **kwargs: Any
    ) -> Self:
        """
        Apply the dense method ``name`` to the grid's row numbers via
        :meth:`_selected`, on a dense copy off the grid; ``dense`` serves a
        dense expression.
        """
        if not self.is_sparse:
            return dense(*args, **kwargs)
        method = operator.methodcaller(name, *args, **kwargs)
        store = self._selected(method, name)
        if isinstance(store, str):
            return method(self._fallback(store))
        return type(self)._from_store(store, self._model)

    @skip_full_indexers
    def sel(self, *args: Any, **kwargs: Any) -> Self:
        """
        Select by label as ``Dataset.sel``. For a CSR-backed expression,
        returns a CSR-backed result when the selection stays on the grid.
        """
        return self._gathered("sel", super().sel, *args, **kwargs)

    def _shallow_copy(self) -> Self:
        store = self._store
        if isinstance(store, DenseStore):
            store = DenseStore(store.ds.copy(deep=False), self._model)
        obj = type(self)._from_store(store, self._model)
        obj._attrs = dict(self.attrs)
        return obj

    def isel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        drop: bool = False,
        missing_dims: ErrorOptionsWithWarn = "raise",
        **indexers_kwargs: Any,
    ) -> Self:
        """
        Select by position as ``Dataset.isel``. For a CSR-backed expression,
        returns a CSR-backed result when the selection stays on the grid.
        """
        picks = indexers or indexers_kwargs
        sole = not (indexers and indexers_kwargs)
        if self.is_sparse and sole and _on_grid_positions(self._store.grid, picks):
            return type(self)._from_store(self._store.isel(picks, drop), self._model)
        args = (indexers, drop, missing_dims)
        return self._gathered("isel", super().isel, *args, **indexers_kwargs)

    def __getitem__(
        self, selector: int | slice | list | tuple[Any, ...] | dict | DataArray
    ) -> Self:
        return self._gathered("__getitem__", super().__getitem__, selector)

    def shift(self, *args: Any, **kwargs: Any) -> Self:
        """
        Shift along dimensions as ``Dataset.shift``. For a CSR-backed
        expression, returns a CSR-backed result with the shifted-in cells
        absent, unless a ``fill_value`` is passed.
        """
        if self.is_sparse and (len(args) > 1 or "fill_value" in kwargs):
            return self._fallback("shift(fill_value)").shift(*args, **kwargs)
        return self._gathered("shift", super().shift, *args, **kwargs)

    def roll(self, *args: Any, **kwargs: Any) -> Self:
        """
        Roll along dimensions as ``Dataset.roll``. For a CSR-backed
        expression, returns a CSR-backed result.
        """
        return self._gathered("roll", super().roll, *args, **kwargs)

    def rolling(
        self,
        dim: Mapping[Any, int] | None = None,
        min_periods: int | None = None,
        center: bool | Mapping[Any, bool] = False,
        **window_kwargs: int,
    ) -> LinearExpressionRolling:
        """
        Rolling window object as :meth:`BaseExpression.rolling`. For a
        CSR-backed expression, the windows gather the stored rows, so the
        rolling sum is CSR-backed.
        """
        store = self._store
        if not isinstance(store, CSRStore):
            return super().rolling(dim, min_periods, center, **window_kwargs)
        rows = Dataset({"rows": store.grid.dataarray(np.arange(store.n_cells))})
        rolling = rows.rolling(dim, min_periods, center, **window_kwargs)
        return LinearExpressionRolling(rolling, self.model, store)

    def _variable_labels(self) -> np.ndarray:
        return self._store.variable_labels()

    def assign_coords(self, *args: Any, **kwargs: Any) -> Self:
        """
        Assign coordinates as ``Dataset.assign_coords``. For a CSR-backed
        expression, returns a CSR-backed result when the coordinates lie on
        the grid: new labels for a dimension, or one-dimensional or scalar
        auxiliary coordinates.
        """
        store = self._store
        if not isinstance(store, CSRStore):
            return super().assign_coords(*args, **kwargs)
        ds = assign_flat_coords(store.grid.to_dataset(), *args, **kwargs)
        grid = _grid_of(ds, store.grid.dims)
        if grid is None:
            reason = "assign_coords(new dimensions or coordinates)"
            return self._fallback(reason).assign_coords(*args, **kwargs)
        return type(self)._from_store(store.with_grid(grid), self._model)

    def where(
        self,
        cond: DataArray | Callable[[Any], DataArray],
        other: LinearExpression
        | int
        | float
        | DataArray
        | dict[str, float | int | DataArray]
        | None = None,
        drop: bool = False,
    ) -> Self:
        absent = other is None or other is np.nan
        dense = self._store
        if isinstance(dense, DenseStore):
            if (
                absent
                and not drop
                and isinstance(cond, DataArray)
                and cond.dtype == bool
                and (keep := dense.on_cells(cond)) is not None
            ):
                return type(self)._from_store(dense.masked(keep), self._model)
            return super().where(cond, other, drop)
        enforce_no_multiindex(cond, context="The condition")
        cond_da = _expr_unwrap(cond)
        store: Store | Reason
        if not isinstance(cond_da, DataArray):
            store = "where(condition no DataArray)"
        elif not absent and not isinstance(other, int | float):
            store = "where(non-scalar other)"
        elif not absent and drop:
            store = "where(other with drop)"
        else:
            store = self._selected(
                lambda rows: (
                    rows.where(cond_da, drop=True) if drop else rows.where(cond_da, -1)
                ),
                "where",
            )
        if isinstance(store, str):
            dense, other = _dense_copies([self, other], store)
            return dense.where(cond, other, drop)
        if not absent:
            const = self.const.where(cond_da, other).transpose(*store.grid.dims)
            store = store.assign_const(const.to_numpy().reshape(-1))
        return type(self)._from_store(store, self._model)

    def sum(
        self,
        dim: DimsLike | None = None,
        drop_zeros: bool = False,
    ) -> Self:
        store = self._store
        dims: list[str] | None = None
        if dim is not None and not isinstance(dim, EllipsisType):
            listed = [dim] if isinstance(dim, str) else list(dim)
            dims = [str(d) for d in listed if d != TERM_DIM]
            if missing := [d for d in dims if d not in store.dims]:
                raise KeyError(missing[0])
        res = store.sum(dims)
        return type(self)._from_store(res.prune() if drop_zeros else res, self._model)

    def densify_terms(self) -> Self:
        store = self._store.prune()
        return (
            self if store is self._store else type(self)._from_store(store, self._model)
        )

    def reset_const(self) -> Self:
        store = self._store
        return type(self)._from_store(
            store.assign_const(np.broadcast_to(0.0, store.n_cells)), self._model
        )

    @property
    def nterm(self) -> int:
        """
        Get the number of terms in the linear expression.
        """
        return self._store.nterm

    def __neg__(self) -> Self:
        """
        Get the negative of the expression.
        """
        return type(self)._from_store(self._store.scale(-1.0), self._model)

    def fillna(
        self,
        value: int
        | float
        | DataArray
        | Dataset
        | LinearExpression
        | dict[str, float | int | DataArray],
    ) -> Self:
        if isinstance(value, np.floating | np.integer | int | float) and not isinstance(
            value, bool
        ):
            return type(self)._from_store(self._store.fillna(float(value)), self._model)
        if isinstance(value, LinearExpression):
            value = value._to_dataset()
        dense = self._fallback("fillna(non-scalar value)")
        return BaseExpression.fillna(dense, value)

    def to_constraint(
        self, sign: SignLike, rhs: SideLike, join: JoinOptions | None = None
    ) -> Constraint:
        store = self._store
        if isinstance(store, CSRStore) and not isinstance(sign, str):
            dense = self._fallback("to_constraint(non-scalar sign)")
            return dense.to_constraint(sign, rhs, join)
        if join is None:
            operand = store.on_cells(rhs)
            if operand is not None:
                lhs, moved = store.moved(operand)
                return constraints.Constraint(
                    type(self)._from_store(lhs, self.model), sign, moved, self.model
                )
        return super().to_constraint(sign, rhs, join)

    @overload
    def __add__(
        self,
        other: ConstantLike | VariableLike | ScalarLinearExpression | LinearExpression,
    ) -> LinearExpression: ...

    @overload
    def __add__(self, other: QuadraticExpression) -> QuadraticExpression: ...

    def __add__(
        self,
        other: ConstantLike
        | VariableLike
        | ScalarLinearExpression
        | LinearExpression
        | QuadraticExpression,
    ) -> LinearExpression | QuadraticExpression:
        """
        Add an expression to others.

        Note: If other is a numpy array or pandas object without axes names,
        dimension names of self will be filled in other
        """
        other = as_constant(other)
        if isinstance(other, QuadraticExpression):
            return other.__add__(self)

        try:
            if isinstance(other, CONSTANT_TYPES):
                return self._apply_constant_op(other, operator.add)
            else:
                other = as_expression(other, model=self.model, dims=self.coord_dims)
                return merge([self, other], cls=self.__class__)
        except TypeError:
            return NotImplemented

    def __radd__(self, other: ConstantLike) -> LinearExpression:
        try:
            return self + other
        except TypeError:
            return NotImplemented

    @overload
    def __sub__(
        self,
        other: ConstantLike | VariableLike | ScalarLinearExpression | LinearExpression,
    ) -> LinearExpression: ...

    @overload
    def __sub__(self, other: QuadraticExpression) -> QuadraticExpression: ...

    def __sub__(
        self,
        other: ConstantLike
        | VariableLike
        | ScalarLinearExpression
        | LinearExpression
        | QuadraticExpression,
    ) -> LinearExpression | QuadraticExpression:
        other = as_constant(other)
        if type(self) is LinearExpression and type(other) is LinearExpression:
            store, subtrahend = self._store, other._store
            if isinstance(store, DenseStore) and isinstance(subtrahend, DenseStore):
                enforce_no_multiindex(self, context="merge input")
                enforce_no_multiindex(other, context="merge input")
                res = store.subtracted(subtrahend)
                if res is not None:
                    return type(self)._from_store(res, self._model)
        try:
            return self.__add__(-other)
        except TypeError:
            return NotImplemented

    def __rsub__(self, other: ConstantLike | Variable) -> LinearExpression:
        try:
            return (self * -1) + other
        except TypeError:
            return NotImplemented

    @overload
    def __mul__(self, other: ConstantLike) -> LinearExpression: ...

    @overload
    def __mul__(self, other: VariableLike | ExpressionLike) -> QuadraticExpression: ...

    def __mul__(
        self,
        other: SideLike,
    ) -> LinearExpression | QuadraticExpression:
        """
        Multiply the expr by a factor.
        """
        if isinstance(other, int | float | np.number) and not is_nan_scalar(other):
            return type(self)._from_store(self._store.scale(float(other)), self._model)
        other = as_constant(other)
        if isinstance(other, QuadraticExpression):
            return other.__rmul__(self)

        try:
            if isinstance(other, variables.Variable):
                other = other._linexpr(DenseStore)
            elif isinstance(other, variables.ScalarVariable):
                other = other.to_linexpr()

            if isinstance(other, ScalarLinearExpression):
                other = other.to_linexpr()
            if isinstance(other, LinearExpression):
                pair: list[LinearExpression] = [self, other]
                if not (self.is_constant or other.is_constant):
                    pair = _dense_copies(pair, None)
                return pair[0]._multiply_by_linear_expression(pair[1])
            return self._apply_constant_op(other, operator.mul)
        except TypeError:
            return NotImplemented

    def __pow__(self, other: int) -> QuadraticExpression:
        """
        Power of the expression with a coefficient. The only coefficient allowed is 2.
        """
        if not other == 2:
            raise ValueError("Power must be 2.")
        return self * self  # type: ignore

    def __rmul__(self, other: ConstantLike) -> LinearExpression:
        """
        Right-multiply the expr by a factor.
        """
        try:
            return self * other
        except TypeError:
            return NotImplemented

    @overload
    def __matmul__(self, other: ConstantLike) -> LinearExpression: ...

    @overload
    def __matmul__(
        self, other: VariableLike | ExpressionLike
    ) -> QuadraticExpression: ...

    def __matmul__(
        self, other: ConstantLike | VariableLike | ExpressionLike
    ) -> LinearExpression | QuadraticExpression:
        """
        Matrix multiplication with other, similar to xarray dot.

        A constant ``other`` is contracted as one sparse matrix
        product (:meth:`_sparse_matmul`) instead of the dense broadcast
        ``(self * other).sum(dim)``. The result is then the compact canonical
        form -- duplicate variables summed, terms label-ordered, explicit
        zeros pruned -- so its term count may differ from the dense path's
        while the values agree. Returns a CSR-backed result when ``self`` is
        CSR-backed or the model is sparse.

        ``other`` may be a sparse-backed :class:`xarray.DataArray` whose data
        is a `pydata/sparse <https://sparse.pydata.org>`_ array (e.g.
        ``sparse.COO``, fill value 0), labelled like a dense operand. It
        takes the same sparse product without ever being densified, so e.g.
        a large incidence matrix costs memory in its non-zeros only. Where
        the sparse product does not apply (see :meth:`_sparse_matmul`), the
        operand is densified with a ``PerformanceWarning``. Unlike the other
        densify notices it is on by default in a dense model too; only
        ``linopy.options["warn_on_densify"] = False`` silences it.
        """
        other = as_constant(other)
        other_is_const = not isinstance(other, LinearExpression | variables.Variable)
        expr: LinearExpression = self
        reason = "matmul"
        if other_is_const and type(self) is LinearExpression:
            sparse = self._sparse_matmul(other)
            if not isinstance(sparse, str):
                return sparse
            reason = sparse
            expr = self._fallback(sparse)
        if other_is_const:
            other = _matmul_operand_to_dataarray(other, expr.coords, expr.coord_dims)
            if is_sparse_backed(other):
                other = _densified_operand(other, reason)

        common_dims = list(set(expr.coord_dims).intersection(other.dims))
        if other_is_const:
            enforce_aux_conflict([expr.const, other], contracted=common_dims)
            expr, other = _without_contracted_aux(expr, other, common_dims)
        res = (expr * other).sum(dim=common_dims)
        if other_is_const and common_dims and bool((other == 0).any()):
            res = res.densify_terms()
        return res

    def _sparse_matmul(self, other: ConstantLike) -> LinearExpression | Reason:
        """
        Contract against a constant as one sparse matrix product, skipping the
        dense broadcast intermediate of ``(self * other).sum(dim)``.

        Returns the reason where the dense path owns the semantics: a dense
        expression with coordinates the grid cannot hold, non-unique grid
        labels, a zero-size grid, an operand sharing no dimension with the
        grid, and an unlabelled output dimension. The result is the compact
        canonical form of :meth:`CSRStore.dot`, so its term
        count may differ from the dense path's while the values agree; the
        result is CSR-backed when the input was or the model is sparse.
        """
        if is_nan_scalar(other):
            check_user_nan()
        if not self.coord_dims:
            return "matmul(zero-dimensional expression)"
        csr = self._store.to_sparse()
        if isinstance(csr, str):
            return f"matmul({csr})"
        if not csr.grid.is_unique:
            return "matmul(non-unique labels)"
        if csr.grid.size == 0:
            return "matmul(zero-size grid)"
        coords = csr.grid.to_dataset().coords
        da = _matmul_operand_to_dataarray(other, coords, csr.grid.dims)
        contracted = [d for d in csr.grid.dims if d in da.dims]
        new_dims = [str(d) for d in da.dims if d not in csr.grid.dims]
        if not contracted or any(d not in da.indexes for d in new_dims):
            return "matmul(operand sharing no dimension or with an unlabelled one)"
        matrix = _matmul_operand_to_matrix(
            da, contracted, new_dims, csr.grid.indexes, csr.grid.aux
        )
        new_indexes = [da.indexes[d].rename(d) for d in new_dims]
        store_cls = result_store_cls(self._store, self.model)
        res = store_cls.from_matmul(csr, matrix, contracted, new_indexes)
        return type(self)._from_store(res, self.model)

    @property
    def flat(self) -> pd.DataFrame:
        """
        Convert the expression to a pandas DataFrame.

        The resulting DataFrame represents a long table format of the all
        expressions with non-zero coefficients. It contains the
        columns `coeffs` and `vars`.

        Returns
        -------
        df : pandas.DataFrame
        """
        if self.is_sparse:
            df = pd.DataFrame(self._store_terms())
        else:

            def mask_func(data: dict) -> pd.Series:
                mask = (data["vars"] != -1) & (data["coeffs"] != 0)
                return mask

            df = to_dataframe(self.data, mask_func=mask_func)
        df = df.groupby("vars", as_index=False).sum()
        check_has_nulls(df, name=self.type)
        return df

    def reindex(
        self,
        indexers: Mapping[Any, Any] | None = None,
        *,
        method: str | None = None,
        tolerance: Any = None,
        copy: bool = True,
        fill_value: Any = FILL_VALUE,
        **indexers_kwargs: Any,
    ) -> LinearExpression:
        """
        Conform to new coordinates as ``Dataset.reindex``. For a CSR-backed
        expression, returns a CSR-backed result when only grid labels change
        and no other keyword argument is given.
        """
        indexers = either_dict_or_kwargs(indexers, indexers_kwargs, "reindex")
        if tolerance is not None and method is None:
            raise ValueError(
                "tolerance argument only valid if doing pad, backfill or nearest "
                "reindexing"
            )
        store = self._store
        reason = _reindex_reason(indexers, self.indexes, fill_value, method, copy)
        if not isinstance(store, CSRStore) or reason is not None:
            dense = self._fallback(reason)
            kwargs: dict[str, Any] = dict(method=method, tolerance=tolerance, copy=copy)
            return BaseExpression.reindex(
                dense, indexers, fill_value=fill_value, **kwargs
            )
        grid = store.grid.with_indexes(indexers)
        return type(self)._from_store(store.reindex(grid), self._model)

    def rename(
        self,
        name_dict: Mapping[Any, Any] | None = None,
        **names: Any,
    ) -> LinearExpression:
        """
        Rename dimensions as ``Dataset.rename``. For a CSR-backed expression,
        returns a CSR-backed result when only grid dims are relabelled.
        """
        name_dict = either_dict_or_kwargs(name_dict, names, "rename")
        store = self._store
        if not set(name_dict) <= set(store.dims):
            dense = self._fallback("rename(non-dimension names)")
            return BaseExpression.rename(dense, name_dict)
        relabel = {str(k): str(v) for k, v in name_dict.items()}
        return type(self)._from_store(store.rename(relabel), self._model)

    def drop_vars(
        self,
        names: str | Iterable[Hashable] | Callable[[Dataset], str | Iterable[Hashable]],
        *,
        errors: Literal["raise", "ignore"] = "raise",
    ) -> Self:
        """Drop auxiliary coordinates without materializing sparse terms."""
        store = self._store
        if not self.is_sparse:
            return super().drop_vars(names, errors=errors)
        if callable(names):
            return self._fallback("drop_vars(callable)").drop_vars(names, errors=errors)
        names = [names] if isinstance(names, str) else list(names)
        if set(names) & (set(store.grid.dims) | {"coeffs", "vars", "const"}):
            dense = self._fallback("drop_vars(dimension or data variable)")
            return dense.drop_vars(names, errors=errors)
        coords = store.grid.to_dataset().drop_vars(names, errors=errors)
        grid = Grid.from_dataset(coords, store.grid.dims)
        return type(self)._from_store(store.with_grid(grid), self._model)

    def to_quadexpr(self) -> QuadraticExpression:
        """
        Convert LinearExpression to QuadraticExpression.

        A QuadraticExpression has no sparse (CSR) backing; a CSR-backed
        expression converts to dense without a densify notice.
        """
        data = self._dense_store(None).ds
        vars = data.vars.expand_dims(FACTOR_DIM)
        fill_value = self._fill_value["vars"]
        vars = xr.concat([vars, xr.full_like(vars, fill_value)], dim=FACTOR_DIM)
        data = data.assign(vars=vars)
        return QuadraticExpression(data, self.model)

    def to_polars(self) -> pl.DataFrame:
        """
        Convert the expression to a polars DataFrame.

        The resulting DataFrame represents a long table format of the all
        non-masked expressions with non-zero coefficients. It contains the
        columns `coeffs`, `vars`, `const`. The coeffs and vars columns will be null if the expression is constant.

        Returns
        -------
        df : polars.DataFrame
        """
        if self.is_constant:
            return _constant_polars(self.const, ["vars", "coeffs", "const"])
        if self.is_sparse:
            df = pl.DataFrame(self._store_terms())
        else:
            df = filter_nulls_polars(to_polars(self.data))
        df = maybe_group_terms_polars(df)
        check_has_nulls_polars(df, name=self.type)
        return df

    def _store_terms(self) -> dict[str, np.ndarray]:
        """
        Live terms of the store as ``const``, ``coeffs`` and ``vars``
        columns, dropping absent cells and zero coefficients like the dense
        long format.
        """
        rows, vars_, coeffs = self.to_coo()
        return {"const": self._store.const[rows], "coeffs": coeffs, "vars": vars_}

    def linear_terms(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Variable labels and coefficients of the stored terms. For a CSR-backed
        expression, reads the CSR arrays directly; otherwise reads the dense
        term arrays. Absent terms and zero coefficients are dropped, duplicate
        labels are not summed.
        """
        if self.is_sparse:
            _, labels, coeffs = self._store.terms()
            return labels, coeffs
        labels = self.data.vars.values.ravel()
        coeffs = self.data.coeffs.values.ravel()
        keep = (labels != -1) & (coeffs != 0)
        return labels[keep], coeffs[keep]

    def simplify(self) -> LinearExpression:
        """
        Simplify the linear expression by combining terms with the same variable.

        This method finds all terms that reference the same variable and adds
        their coefficients together, reducing the number of terms in the expression.

        Returns
        -------
        LinearExpression
            A new LinearExpression with combined terms.

        Examples
        --------
        >>> from linopy import Model
        >>> m = Model()
        >>> x = m.add_variables(name="x")
        >>> expr = 2 * x + 3 * x  # Creates two terms
        >>> simplified = expr.simplify()  # Combines into one term: 5 * x
        """

        def _simplify_row(vars_row: np.ndarray, coeffs_row: np.ndarray) -> np.ndarray:
            """
            For a given combination of expression coordinates, try to simplify by reducing duplicate variables
            """
            input_len = len(vars_row)

            # Filter out invalid entries
            mask = (vars_row != -1) & (coeffs_row != 0) & ~np.isnan(coeffs_row)
            valid_vars = vars_row[mask]
            valid_coeffs = coeffs_row[mask]

            if len(valid_vars) == 0:
                # Return arrays filled with -1 and 0.0, same length as input
                return np.vstack(
                    [
                        np.full(input_len, -1, dtype=float),
                        np.zeros(input_len, dtype=float),
                    ]
                )

            # Use bincount to sum coefficients for each variable ID efficiently
            max_var = int(valid_vars.max())
            summed = np.bincount(
                valid_vars, weights=valid_coeffs, minlength=max_var + 1
            )

            # Get non-zero entries
            unique_vars = np.where(summed != 0)[0]
            unique_coeffs = summed[unique_vars]

            # Pad to match input length
            result_vars = np.full(input_len, -1, dtype=float)
            result_coeffs = np.zeros(input_len, dtype=float)

            n_unique = len(unique_vars)
            result_vars[:n_unique] = unique_vars
            result_coeffs[:n_unique] = unique_coeffs

            return np.vstack([result_vars, result_coeffs])

        store = self._store
        if isinstance(store, CSRStore):
            res = type(self)._from_store(store.canonical().prune(), self._model)
            res._attrs = dict(self._attrs)
            return res

        # Coeffs and vars have dimensions (.., TERM_DIM) where .. are the coordinate dimensions of the expression
        # An operation is applied over the coordinate dimensions on both coeffs and vars, which are stacked together over a new "CV_DIM" dimension
        data = self.data
        combined: xr.DataArray = xr.apply_ufunc(
            _simplify_row,
            data.vars,
            data.coeffs,
            input_core_dims=[[TERM_DIM], [TERM_DIM]],
            output_core_dims=[[CV_DIM, TERM_DIM]],
            vectorize=True,
        )
        # Combined has dimensions (.., CV_DIM, TERM_DIM)

        # Drop terms where all vars are -1 (i.e., empty terms across all coordinates)
        vars = combined.isel({CV_DIM: 0}).astype(self.model._dtypes["labels"])
        non_empty_terms = (vars != -1).any(dim=[d for d in vars.dims if d != TERM_DIM])
        combined = combined.isel({TERM_DIM: non_empty_terms})

        # Extract vars and coeffs from the combined result
        vars = combined.isel({CV_DIM: 0}).astype(self.model._dtypes["labels"])
        coeffs = combined.isel({CV_DIM: 1})

        # Create new dataset with simplified data
        new_data = assign_fields(data.copy(), vars=vars, coeffs=coeffs)

        return LinearExpression(new_data, self.model)

    @classmethod
    def _from_scalarexpression_list(
        cls,
        exprs: list[ScalarLinearExpression],
        coords: Mapping,
        model: Model,
    ) -> LinearExpression:
        """
        Create a LinearExpression from a list of lists with different lengths.
        """
        if model.sparse:
            grid = Grid({str(d): coords[d].to_index() for d in coords})
            rows = np.repeat(np.arange(len(exprs)), [len(e.vars) for e in exprs])
            vars_ = np.concatenate([e.vars for e in exprs]).astype(np.int64)
            coeffs = np.concatenate([e.coeffs for e in exprs]).astype(float)
            terms = Dataset({"vars": ("_coo", vars_), "coeffs": ("_coo", coeffs)})
            store = CSRStore.from_labels(terms, model).aggregate(grid, rows)
            return cls._from_store(store, model)

        shape = list(map(len, coords.values()))

        coeffs = array(tuple(zip_longest(*(e.coeffs for e in exprs), fillvalue=nan)))
        vars = array(tuple(zip_longest(*(e.vars for e in exprs), fillvalue=-1)))

        nterm = vars.shape[0]
        coeffs = coeffs.reshape((nterm, *shape))
        vars = vars.reshape((nterm, *shape))

        coeffdata = DataArray(coeffs, coords, dims=(TERM_DIM, *coords))
        vardata = DataArray(vars, coords, dims=(TERM_DIM, *coords))
        ds = Dataset({"coeffs": coeffdata, "vars": vardata}).transpose(..., TERM_DIM)

        return cls(ds, model)

    @classmethod
    def from_rule(
        cls,
        model: Model,
        rule: Callable,
        coords: Sequence[Sequence | pd.Index] | Mapping | None = None,
    ) -> LinearExpression:
        """
        Create a linear expression from a rule and a set of coordinates.

        This functionality mirrors the assignment of linear expression as done by
        Pyomo.


        Parameters
        ----------
        model : linopy.Model
            Passed to function `rule` as a first argument.
        rule : callable
            Function to be called for each combinations in `coords`.
            The first argument of the function is the underlying `linopy.Model`.
            The following arguments are given by the coordinates for accessing
            the variables. The function has to return a
            `ScalarLinearExpression`. Therefore use the `.at` accessor when
            indexing variables.
        coords : coordinate-like
            Coordinates to processed by `xarray.DataArray`.
            For each combination of coordinates, the function
            given by `rule` is called. The order and size of coords has
            to be same as the argument list followed by `model` in
            function `rule`.


        Returns
        -------
        linopy.LinearExpression

        Examples
        --------
        >>> from linopy import Model, LinearExpression
        >>> m = Model()
        >>> coords = pd.RangeIndex(10), ["a", "b"]
        >>> x = m.add_variables(0, 100, coords)
        >>> def bound(m, i, j):
        ...     if i % 2:
        ...         return (i - 1) * x.at[i - 1, j]
        ...     else:
        ...         return i * x.at[i, j]
        ...
        >>> expr = LinearExpression.from_rule(m, bound, coords)
        >>> con = m.add_constraints(expr <= 10)
        """
        if not isinstance(coords, DataArrayCoordinates):
            coords = DataArray(coords=coords).coords

        # test output type
        output = rule(model, *[c.values[0] for c in coords.values()])
        if not isinstance(output, ScalarLinearExpression) and output is not None:
            msg = f"`rule` has to return ScalarLinearExpression not {type(output)}."
            raise TypeError(msg)

        combinations = product(*[c.values for c in coords.values()])

        placeholder = ScalarLinearExpression((np.nan,), (-1,), model)
        exprs = [rule(model, *coord) or placeholder for coord in combinations]
        return cls._from_scalarexpression_list(exprs, coords, model)

    @classmethod
    def from_tuples(
        cls,
        *tuples: tuple[ConstantLike, str | Variable | ScalarVariable] | ConstantLike,
        model: Model | None = None,
    ) -> LinearExpression:
        """
        Create a linear expression by using tuples of coefficients and
        variables.

        The function internally checks that all variables in the tuples belong to the same
        reference model.

        Parameters
        ----------
        tuples : A list of elements. Each element is either:
            * (coefficients, variables)
            * constant

            Each (coefficients, variables) tuple represents one term in the resulting linear expression,
            which can possibly span over multiple dimensions:

            * coefficients : int/float/array_like
                The coefficient(s) in the term, if the coefficients array
                contains dimensions which do not appear in
                the variables, the variables are broadcasted.
            * variables : str/array_like/linopy.Variable
                The variable(s) going into the term. These may be referenced
                by name.
            * constant: int/float/array_like
                The constant value to add to the expression
        model : The linopy.Model. If None this can be inferred from the provided variables

        Returns
        -------
        linopy.LinearExpression

        Examples
        --------
        >>> from linopy import Model
        >>> import pandas as pd
        >>> m = Model()
        >>> x = m.add_variables(pd.Series([0, 0]), 1)
        >>> y = m.add_variables(4, pd.Series([8, 10]))
        >>> expr = LinearExpression.from_tuples((10, x), (1, y), 1)

        This is the same as calling ``10*x + y`` + 1 but a bit more performant.
        """

        def process_one(
            t: tuple[ConstantLike, str | Variable | ScalarVariable]
            | tuple[ConstantLike]
            | ConstantLike,
        ) -> LinearExpression:
            nonlocal model

            if isinstance(t, CONSTANT_TYPES):
                if model is None:
                    raise ValueError("Model must be provided when using constants.")
                expr = LinearExpression(t, model)
                return expr

            if not isinstance(t, tuple):
                raise ValueError("Expected tuple or constant.")

            if len(t) == 2:
                # assume first element is coefficient and second is variable
                c, v = t
                if isinstance(v, variables.ScalarVariable):
                    if not isinstance(c, int | float):
                        raise TypeError(
                            "Expected int or float as coefficient of scalar variable (first element of tuple)."
                        )
                    expr = v.to_linexpr(c)
                elif isinstance(v, variables.Variable):
                    if not isinstance(c, CONSTANT_TYPES):
                        raise TypeError(
                            "Expected constant as coefficient of variable (first element of tuple)."
                        )
                    expr = v.to_linexpr(c)
                else:
                    raise TypeError("Expected variable as second element of tuple.")

                if model is None:
                    model = expr.model  # TODO: Ensure equality of models
                return expr

            raise ValueError("Expected tuples of length 2")

        exprs = [process_one(t) for t in tuples]

        return merge(exprs, cls=cls) if len(exprs) > 1 else exprs[0]

    @classmethod
    def from_constant(cls, model: Model, constant: ConstantLike) -> LinearExpression:
        """
        Create a linear expression from a constant value or series

        The result is built on the model's store class
        (:attr:`~linopy.model.Model.store_cls`): CSR-backed in a sparse
        model (``Model(sparse=True)``), dense otherwise.

        Parameters
        ----------
        model : linopy.Model
            The model to which the constant expression will belong.
        constant : int/float/array_like
            The constant value for the linear expression.

        Returns
        -------
        linopy.LinearExpression
            A linear expression representing the constant value.
        """
        expr = LinearExpression(as_dataarray(constant), model)
        store = expr._store.to_sparse() if model.sparse else expr._store
        return expr if isinstance(store, str) else cls._from_store(store, model)

    @classmethod
    def from_coo(
        cls,
        model: Model,
        coords: Sequence[Sequence | pd.Index] | Mapping,
        rows: ArrayLike,
        vars: ArrayLike,
        coeffs: ArrayLike,
    ) -> LinearExpression:
        """
        Create a linear expression from COO triplets on a coordinate grid.

        Each triplet ``(rows[k], vars[k], coeffs[k])`` adds the term
        ``coeffs[k] * x[vars[k]]`` to the cell ``rows[k]`` of the grid
        spanned by ``coords``, cells being numbered in C order (the last
        dimension varying fastest, as by ``numpy.ravel_multi_index``), e.g.
        an incidence matrix times a variable.

        The result equals one term per triplet summed by
        ``groupby(rows).sum()`` and reindexed to the grid: cells no triplet
        addresses are absent, cells addressed only by masked labels (``-1``)
        are present with value 0.

        The result is built on the model's store class
        (:attr:`~linopy.model.Model.store_cls`): CSR-backed in a sparse
        model (``Model(sparse=True)``), dense otherwise.

        Parameters
        ----------
        model : linopy.Model
            The model the variable labels belong to.
        coords : list/dict/xarray.Coordinates
            The coordinates of the result: a mapping of dimension names to
            labels, or a sequence of named ``pandas.Index`` or
            ``(name, values)`` tuples. Every dimension must be named.
        rows : array_like of int
            Flat C-order cell position of each term, in
            ``[0, prod(grid shape))``.
        vars : array_like of int
            Variable label of each term, e.g. taken from
            ``Variable.labels``; ``-1`` masks the term.
        coeffs : array_like of float
            Coefficient of each term; NaN raises unless ``vars`` is ``-1``.

        Returns
        -------
        linopy.LinearExpression

        Examples
        --------
        Sum two generators and a line into the balance of two buses, the
        line leaving bus ``a`` and entering bus ``b``:

        >>> import numpy as np
        >>> import pandas as pd
        >>> from linopy import LinearExpression, Model
        >>> m = Model()
        >>> time = pd.RangeIndex(2, name="time")
        >>> bus = pd.Index(["a", "b"], name="bus")
        >>> g = pd.Index(["g1", "g2"], name="gen")
        >>> gen = m.add_variables(coords=[time, g], name="p")
        >>> line = m.add_variables(coords=[time], name="line")
        >>> gen_bus = np.array([0, 1])  # bus position of g1 and g2
        >>> t = np.arange(2)[:, None]
        >>> rows = np.concatenate([(t * 2 + gen_bus).ravel(), (t * 2 + [0, 1]).ravel()])
        >>> vars = np.concatenate(
        ...     [gen.labels.values.ravel(), np.repeat(line.labels.values, 2)]
        ... )
        >>> coeffs = np.concatenate([np.ones(4), np.tile([-1.0, 1.0], 2)])
        >>> balance = LinearExpression.from_coo(m, [time, bus], rows, vars, coeffs)
        >>> balance
        LinearExpression (sparse) [time: 2, bus: 2]:
        --------------------------------------------
        [0, a]: +1 p[0, g1] - 1 line[0]
        [0, b]: +1 p[0, g2] + 1 line[0]
        [1, a]: +1 p[1, g1] - 1 line[1]
        [1, b]: +1 p[1, g2] + 1 line[1]
        """
        dims = _coords_to_dict(coords)
        if not isinstance(coords, Mapping) and len(dims) != len(coords):
            raise ValueError(
                "`coords` must name every dimension, e.g. with a named "
                "pandas.Index, and must not repeat a name."
            )
        grid = Grid({str(d): _as_index(v).rename(str(d)) for d, v in dims.items()})
        rows_, vars_, coeffs_ = (np.array(a).reshape(-1) for a in (rows, vars, coeffs))
        if not rows_.size == vars_.size == coeffs_.size:
            raise ValueError(
                "`rows`, `vars` and `coeffs` must have the same length, got "
                f"{rows_.size}, {vars_.size} and {coeffs_.size}."
            )
        for name, values in (("rows", rows_), ("vars", vars_)):
            if values.size and values.dtype.kind not in "iu":
                raise TypeError(
                    f"`{name}` must hold integers, got dtype {values.dtype}."
                )
        rows_ = rows_.astype(np.intp, copy=False)
        coeffs_ = coeffs_.astype(float, copy=False)
        n_cells = grid.size
        if rows_.size and (rows_.min() < 0 or rows_.max() >= n_cells):
            bad = rows_[(rows_ < 0) | (rows_ >= n_cells)]
            raise IndexError(
                f"`rows` must lie in [0, {n_cells}) for a grid of shape "
                f"{grid.shape}, got e.g. {bad[:5].tolist()}."
            )
        if vars_.size and (vars_.min() < -1 or vars_.max() >= model._xCounter):
            bad = vars_[(vars_ < -1) | (vars_ >= model._xCounter)]
            raise ValueError(
                "`vars` must be variable labels of the model (or -1 to mask a "
                f"term), in [0, {model._xCounter}); got e.g. {bad[:5].tolist()}."
            )
        if np.isnan(coeffs_[vars_ != -1]).any():
            check_user_nan("coefficient")
        terms = Dataset({"vars": ("_coo", vars_), "coeffs": ("_coo", coeffs_)})
        store = CSRStore.from_labels(terms, model).aggregate(grid, rows_)
        return cls._from_store(store if model.sparse else store.to_dense(), model)

    def to_coo(
        self, active: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the live terms of the expression as COO triplets.

        ``rows[k]`` is the flat C-order position of a cell on the grid of
        :attr:`coord_dims`, ``vars[k]`` the variable label and ``coeffs[k]``
        the coefficient of one of its terms. A term is live when its cell is
        present and, if given, ``active``, its label is not ``-1`` and its
        coefficient is nonzero. The terms come in cell order, their order
        within a cell is unspecified and a variable may appear more than once
        in a cell. A sparse (CSR) expression is read without a dense copy.
        The constant is not part of the triplets.

        :meth:`from_coo` rebuilds the terms from the triplets. A cell without
        live terms comes back absent, as it has no triplet.

        Parameters
        ----------
        active : numpy.ndarray, optional
            One boolean per cell in the order of ``rows``; terms of inactive
            cells are left out. For the left-hand side of a constraint, pass
            ``con.labels.values.ravel() != -1`` to leave out masked rows.

        Returns
        -------
        rows, vars, coeffs : numpy.ndarray

        Examples
        --------
        >>> import pandas as pd
        >>> from linopy import Model
        >>> m = Model()
        >>> x = m.add_variables(coords=[pd.RangeIndex(2, name="t")], name="x")
        >>> rows, vars, coeffs = (2 * x).to_coo()
        >>> rows.tolist(), vars.tolist(), coeffs.tolist()
        ([0, 1], [0, 1], [2.0, 2.0])
        """
        n_cells = self._store.n_cells
        if active is not None and active.shape != (n_cells,):
            raise ValueError(
                f"active must hold one boolean per cell, shape ({n_cells},), "
                f"got shape {active.shape}."
            )
        counts, vars_, coeffs = self._store.terms(active=active)
        rows = np.repeat(np.arange(n_cells), counts)
        labels_dtype = self.model._dtypes["labels"]
        return (
            rows,
            vars_.astype(labels_dtype, copy=False),
            coeffs.astype(float, copy=False),
        )


class QuadraticExpression(BaseExpression):
    """
    A quadratic expression consisting of terms of coefficients and variables.

    The QuadraticExpression class is a subclass of LinearExpression which allows to
    apply most xarray functions on it.
    """

    __slots__ = ("_data",)

    _data: Dataset

    def __init__(self, data: Dataset | None, model: Model) -> None:
        if data is None:
            da = xr.DataArray([[], []], dims=[FACTOR_DIM, TERM_DIM])
            data = Dataset({"coeffs": da, "vars": da, "const": 0.0})
        super().__init__(data, model)
        data = self._data
        if FACTOR_DIM not in data.vars.dims:
            raise ValueError(f"Data does not include dimension {FACTOR_DIM}")
        elif data.sizes[FACTOR_DIM] != 2:
            raise ValueError(f"Size of dimension {FACTOR_DIM} must be 2.")

        # transpose data to have _term as last dimension and _factor as second last
        data = data.transpose(..., FACTOR_DIM, TERM_DIM)
        self._data = data

    def _set_data(self, data: Dataset) -> None:
        self._data = absorb_absence(data)

    def _shallow_copy(self) -> Self:
        obj = type(self).__new__(type(self))
        obj._model = self._model
        obj._data = self._data.copy(deep=False)
        return obj

    @property
    def data(self) -> Dataset:
        return self._data

    @property
    def shape(self) -> tuple[int, ...]:
        # TODO Implement this
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support shape property"
        )

    def __mul__(self, other: SideLike) -> QuadraticExpression:
        """
        Multiply the expr by a factor.
        """
        other = as_constant(other)
        if isinstance(other, SUPPORTED_EXPRESSION_TYPES):
            raise TypeError(
                "unsupported operand type(s) for *: "
                f"{type(self)} and {type(other)}. "
                "Higher order non-linear expressions are not yet supported."
            )
        try:
            return self._apply_constant_op(other, operator.mul)
        except TypeError:
            return NotImplemented

    def __rmul__(self, other: SideLike) -> QuadraticExpression:
        return self * other

    def __add__(self, other: SideLike) -> QuadraticExpression:
        """
        Add an expression to others.

        Note: If other is a numpy array or pandas object without axes names,
        dimension names of self will be filled in other
        """
        other = as_constant(other)
        try:
            if isinstance(other, CONSTANT_TYPES):
                return self._apply_constant_op(other, operator.add)
            else:
                other = as_expression(other, model=self.model, dims=self.coord_dims)

                if isinstance(other, LinearExpression):
                    other = other.to_quadexpr()

                return merge([self, other], cls=self.__class__)
        except TypeError:
            return NotImplemented

    def __radd__(self, other: ConstantLike) -> QuadraticExpression:
        """
        Add others to expression.
        """
        return self.__add__(other)

    def __sub__(self, other: SideLike) -> QuadraticExpression:
        """
        Subtract others from expression.

        Note: If other is a numpy array or pandas object without axes names,
        dimension names of self will be filled in other
        """
        other = as_constant(other)
        try:
            return self.__add__(-other)
        except TypeError:
            return NotImplemented

    def __rsub__(self, other: SideLike) -> QuadraticExpression:
        """
        Subtract expression from others.
        """
        try:
            return (self * -1) + other
        except TypeError:
            return NotImplemented

    def __pow__(self, other: SideLike) -> QuadraticExpression:
        raise TypeError("Higher order non-linear expressions are not yet supported.")

    def __matmul__(
        self, other: ConstantLike | VariableLike | ExpressionLike
    ) -> QuadraticExpression:
        """
        Matrix multiplication with other, similar to xarray dot.
        """
        other = as_constant(other)
        if isinstance(other, SUPPORTED_EXPRESSION_TYPES):
            raise TypeError(
                "Higher order non-linear expressions are not yet supported."
            )

        other = _matmul_operand_to_dataarray(other, self.coords, self.coord_dims)
        if is_sparse_backed(other):
            other = _densified_operand(other, "matmul on a quadratic expression")
        common_dims = list(set(self.coord_dims).intersection(other.dims))
        return (self * other).sum(dim=common_dims)

    @property
    def solution(self) -> DataArray:
        """
        Get the optimal values of the expression.

        The function raises an error in case no model is set as a
        reference or the model is not optimized.
        """
        vals = self._map_solution()
        sol = (self.coeffs * vals.prod(FACTOR_DIM)).sum(TERM_DIM) + self.const
        return sol.rename("solution")

    def to_constraint(
        self, sign: SignLike, rhs: SideLike, join: JoinOptions | None = None
    ) -> NotImplementedType:
        raise NotImplementedError(
            "Quadratic expressions cannot be used in constraints."
        )

    @property
    def flat(self) -> DataFrame:
        """
        Return a flattened expression.
        """
        vars = self.data.vars.assign_coords(
            {FACTOR_DIM: ["vars1", "vars2"]}
        ).to_dataset(FACTOR_DIM)
        ds = self.data.drop_vars("vars").assign(vars)

        def mask_func(data: dict) -> pd.Series:
            mask = ((data["vars1"] != -1) | (data["vars2"] != -1)) & (
                data["coeffs"] != 0
            )
            return mask

        df = to_dataframe(ds, mask_func=mask_func)
        # Group repeated variables in the same constraint
        df = df.groupby(["vars1", "vars2"], as_index=False).sum()
        check_has_nulls(df, name=self.type)
        return df

    def linear_terms(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Variable labels and coefficients of the terms with a single variable;
        zero coefficients are dropped, duplicate labels are not summed.
        """
        coeffs = self.data.coeffs
        factors = self.data.vars.transpose(FACTOR_DIM, *coeffs.dims).values
        vars1, vars2 = factors[0].ravel(), factors[1].ravel()
        labels = np.where(vars1 != -1, vars1, vars2)
        values = coeffs.values.ravel()
        keep = ((vars1 == -1) | (vars2 == -1)) & (labels != -1) & (values != 0)
        return labels[keep], values[keep]

    def to_polars(self, **kwargs: Any) -> pl.DataFrame:
        """
        Convert the expression to a polars DataFrame.

        The resulting DataFrame represents a long table format of the all
        non-masked expressions with non-zero coefficients. It contains the
        columns `vars1`, `vars2`, `coeffs`, `const`. If the expression is constant, the `vars1` and `vars2` and `coeffs` columns will be null.

        Returns
        -------
        df : polars.DataFrame
        """
        if self.is_constant:
            return _constant_polars(self.const, ["vars1", "vars2", "coeffs", "const"])

        vars = self.data.vars.assign_coords(
            {FACTOR_DIM: ["vars1", "vars2"]}
        ).to_dataset(FACTOR_DIM)
        ds = self.data.drop_vars("vars").assign(vars)
        df = to_polars(ds, **kwargs)
        df = filter_nulls_polars(df)
        df = group_terms_polars(df)
        check_has_nulls_polars(df, name=self.type)
        return df

    def to_matrix(self) -> scipy.sparse._csc.csc_matrix:
        """
        Return a sparse matrix representation of the expression only including
        quadratic terms.

        Note that the matrix is formulated following the convention of the
        optimization problem, i.e. the quadratic term is 0.5 x^T Q x.
        The matrix Q is therefore symmetric and the diagonal terms are doubled.

        """
        df = self.flat
        # drop linear terms
        df = df[(df.vars1 != -1) & (df.vars2 != -1)]

        # symmetrize cross terms and double diagonal terms
        cross_terms = df.vars1 != df.vars2
        df.loc[~cross_terms, "coeffs"] *= 2
        vals = dict(vars1=df.vars2[cross_terms], vars2=df.vars1[cross_terms])
        df = pd.concat([df, df[cross_terms].assign(**vals)])

        # assign matrix
        data = df.coeffs
        row = df.vars1
        col = df.vars2
        nvars = self.model.shape[1]
        return csc_matrix((data, (row, col)), shape=(nvars, nvars))


def as_expression(
    obj: Any, model: Model, **kwargs: Any
) -> LinearExpression | QuadraticExpression:
    """
    Convert an object to a LinearExpression or QuadraticExpression.

    Parameters
    ----------
    obj : Variable, ScalarVariable, LinearExpression, array_like
        Object to convert to LinearExpression.
    model : linopy.Model, optional
        Assigned model, by default None
    **kwargs :
        Keyword arguments passed to `linopy.alignment.broadcast_to_coords`.

    Returns
    -------
    expr : LinearExpression

    Raises
    ------
    ValueError
        If object cannot be converted to LinearExpression.
    """
    if isinstance(obj, LinearExpression | QuadraticExpression):
        return obj
    elif isinstance(obj, variables.Variable | variables.ScalarVariable):
        return obj.to_linexpr()
    else:
        try:
            obj = broadcast_to_coords(obj, strict=False, **kwargs)
        except ValueError as e:
            raise ValueError(f"Cannot convert to LinearExpression: {e}") from e
        return LinearExpression(obj, model)


def result_store_cls(store: Store, model: Model) -> type[Store]:
    """The store class an operation on ``store`` builds its result on."""
    return CSRStore if isinstance(store, CSRStore) else model.store_cls


def _dense_copies(exprs: Sequence[Any], reason: Reason | None) -> list[Any]:
    """
    ``exprs`` with every CSR-backed LinearExpression replaced by a dense
    copy, one notice naming ``reason`` for all, none without a ``reason``.
    """
    copies: dict[int, LinearExpression] = {}
    for e in exprs:
        if _is_sparse(e) and id(e) not in copies:
            copies[id(e)] = e._fallback(None if copies else reason)
    return [copies.get(id(e), e) for e in exprs]


def _reindex_reason(
    indexers: Mapping[Any, Any],
    indexes: Indexes,
    fill_value: Any,
    method: str | None,
    copy: bool,
) -> Reason | None:
    """Why a reindex runs on the dense dataset, None if the store serves it."""
    if method is not None:
        return "reindex(method=...)"
    if not copy:
        return "reindex(copy=False)"
    if fill_value is not FILL_VALUE:
        return "reindex(fill_value=...)"
    if not set(indexers) <= set(indexes):
        return "reindex(indexers off the grid)"
    for d, labels in indexers.items():
        source, target = indexes[d], pd.Index(labels)
        if not (source.equals(target) or (source.is_unique and target.is_unique)):
            return "reindex(non-unique index)"
    return None


Mergeable: TypeAlias = BaseExpression | Dataset


def _is_sparse(e: Mergeable) -> bool:
    return isinstance(e, LinearExpression) and e.is_sparse


@overload
def merge(
    exprs: Sequence[Mergeable],
    *,
    dim: str = ...,
    cls: type[GenericExpression],
    join: JoinOptions | None = None,
    fill_value: FillValueLike = None,
    **kwargs: Any,
) -> GenericExpression: ...


@overload
def merge(
    exprs: Sequence[Mergeable],
    *,
    dim: str = ...,
    cls: None = ...,
    join: JoinOptions | None = None,
    fill_value: FillValueLike = None,
    **kwargs: Any,
) -> BaseExpression: ...


def merge(
    exprs: Sequence[Mergeable],
    *,
    dim: str = TERM_DIM,
    cls: type[BaseExpression] | None = None,
    join: JoinOptions | None = None,
    fill_value: FillValueLike = None,
    **kwargs: Any,
) -> BaseExpression:
    """
    Merge multiple expression together.

    This function is a bit faster than summing over multiple linear expressions.
    In case a list of LinearExpression with exactly the same shape is passed
    and the dimension to concatenate on is TERM_DIM, the concatenation uses
    the coordinates of the first object as a basis which overrides the
    coordinates of the consecutive objects.

    Parameters
    ----------
    exprs : list
        List of linear expressions to merge.
    dim : str
        Dimension along which the expressions should be concatenated.
    cls : type
        Explicitly set the type of the resulting expression (So that the type checker will know the return type)
    join : str, optional
        How to align coordinates. One of "outer", "inner", "left", "right",
        "exact", "override". When None (default), auto-detects based on
        expression shapes.
    fill_value : ABSENT, optional
        Pass ``linopy.ABSENT`` to leave the positions the join creates absent
        instead of contributing the zero expression there. Requires an
        explicit ``join``.
    **kwargs
        Additional keyword arguments passed to xarray.concat. Defaults to
        {coords: "minimal", compat: "override"} or, in the special case described
        above, to {coords: "minimal", compat: "override", "join": "override"}.

    Returns
    -------
    res : linopy.LinearExpression or linopy.QuadraticExpression

    Notes
    -----
    An absent slot of any operand stays absent in the result (§6), so
    the term reduction runs with ``skipna=False`` instead of collapsing NaN to
    the additive (or, for the quadratic build, multiplicative) identity.
    """
    check_join_fill_value(fill_value, join)
    if fill_value is not None and not isinstance(fill_value, AbsentType):
        raise ValueError(
            "merge only accepts fill_value=linopy.ABSENT — an expression that "
            "is missing at a label contributes the zero expression or nothing."
        )
    if isinstance(fill_value, AbsentType) and dim != TERM_DIM:
        raise ValueError(
            f"fill_value=ABSENT is only defined for a merge along {TERM_DIM!r}."
        )
    has_quad_expression = any(isinstance(e, QuadraticExpression) for e in exprs)
    has_linear_expression = any(isinstance(e, LinearExpression) for e in exprs)
    if cls is None:
        cls = QuadraticExpression if has_quad_expression else LinearExpression

    if (
        issubclass(cls, QuadraticExpression)
        and dim == TERM_DIM
        and has_linear_expression
    ):
        raise ValueError(
            "Cannot merge linear and quadratic expressions along term dimension."
            "Convert to QuadraticExpression first."
        )

    if has_quad_expression and not issubclass(cls, QuadraticExpression):
        raise ValueError("Cannot merge linear expressions to QuadraticExpression")

    for e in exprs:
        enforce_no_multiindex(e, context="merge input")

    model = exprs[0].model
    fill = join_fill(fill_value, 0.0)
    linear = issubclass(cls, LinearExpression)

    if linear and all(type(e) is LinearExpression for e in exprs):
        stores = [cast(LinearExpression, e)._store for e in exprs]
        res = merge_stores(stores, dim, join, fill, kwargs)
        if not isinstance(res, str):
            return LinearExpression._from_store(res, model)
        exprs = _dense_copies(exprs, res)
    elif any(map(_is_sparse, exprs)):
        reason = "merge(operand not a LinearExpression)" if linear else None
        exprs = _dense_copies(exprs, reason)

    data = [e.data if isinstance(e, BaseExpression) else e for e in exprs]
    return cls(merge_datasets(data, dim, join, fill, kwargs, linear), model)


def copy_expression(
    expr: LinearExpression | QuadraticExpression, model: Model, deep: bool = True
) -> LinearExpression | QuadraticExpression:
    """*expr* on *model* with its own attributes, its arrays copied if *deep*."""
    if isinstance(expr, LinearExpression):
        return LinearExpression._from_store(expr._store.copy(model, deep), model)
    return QuadraticExpression(expr._to_dataset().copy(deep=deep), model)


@dataclass(repr=False)
class Expressions:
    """
    An expressions container used for storing multiple expression arrays.
    """

    data: dict[str, LinearExpression | QuadraticExpression]
    model: Model

    dataset_attrs = ["coeffs", "vars", "const"]

    def _formatted_names(self) -> dict[str, str]:
        """
        Get a dictionary of formatted names to the proper variable names.
        This map enables a attribute like accession of variable names which
        are not valid python variable names.
        """
        return {format_string_as_variable_name(n): n for n in self}

    @overload
    def __getitem__(self, names: str) -> LinearExpression | QuadraticExpression: ...

    @overload
    def __getitem__(self, names: list[str]) -> Expressions: ...

    def __getitem__(
        self, names: str | list[str]
    ) -> LinearExpression | QuadraticExpression | Expressions:
        if isinstance(names, str):
            return self.data[names]
        return Expressions({name: self.data[name] for name in names}, self.model)

    def __getattr__(self, name: str) -> LinearExpression | QuadraticExpression:
        # If name is an attribute of self (including methods and properties), return that
        if name in self.data:
            return self.data[name]
        else:
            if name in (formatted_names := self._formatted_names()):
                return self.data[formatted_names[name]]
        raise AttributeError(
            f"Expressions has no attribute `{name}` or the attribute is not accessible / raises an error."
        )

    def __getstate__(self) -> dict:
        return self.__dict__

    def __setstate__(self, d: dict) -> None:
        self.__dict__.update(d)

    def __dir__(self) -> list[str]:
        base_attributes = list(super().__dir__())
        formatted_names = [
            n for n in self._formatted_names() if n not in base_attributes
        ]
        return base_attributes + formatted_names

    def _format_items(self, exclude: set[str] | None = None) -> str:
        """Format expression items, optionally excluding names in a group."""
        r = ""
        count = 0
        for name, ds in self.items():
            if exclude and name in exclude:
                continue
            count += 1
            coords = (
                " (" + ", ".join(str(coord) for coord in ds.coords) + ")"
                if ds.coords
                else ""
            )
            r += f" * {name}{coords}\n"
        if count == 0:
            r += "<empty>\n"
        return r

    def __repr__(self) -> str:
        """
        Return a string representation of the expressions container.
        """
        r = "linopy.model.Expressions"
        line = "-" * len(r)
        r += f"\n{line}\n"
        r += self._format_items()
        return r

    def __len__(self) -> int:
        return self.data.__len__()

    def __iter__(self) -> Iterator[str]:
        return self.data.__iter__()

    def items(self) -> ItemsView[str, LinearExpression | QuadraticExpression]:
        return self.data.items()

    def _ipython_key_completions_(self) -> list[str]:
        """
        Provide method for the key-autocompletions in IPython.

        See
        http://ipython.readthedocs.io/en/stable/config/integrating.html#tab-completion
        For the details.
        """
        return list(self)

    def add(self, expression: LinearExpression | QuadraticExpression) -> None:
        """
        Add an expression to the expressions container.
        """
        self.data[expression.name] = expression

    def remove(self, name: str) -> None:
        """
        Remove variable `name` from the variables.
        """
        self.data.pop(name)

    @property
    def solution(self) -> Dataset:
        """
        Get the solution of variables.
        """
        return save_join(*[v.solution.rename(k) for k, v in self.items()])


class ScalarLinearExpression:
    """
    A scalar linear expression container.

    In contrast to the LinearExpression class, a ScalarLinearExpression
    only contains one label. Use this class to create a constraint
    in a rule.
    """

    __slots__ = ("_coeffs", "_vars", "_model")

    def __init__(
        self,
        coeffs: tuple[int | float, ...],
        vars: tuple[int, ...],
        model: Model,
    ) -> None:
        self._coeffs = coeffs
        self._vars = vars
        self._model = model

    def __repr__(self) -> str:
        expr_string = format_single_expression(
            np.array(self.coeffs), np.array(self.vars), 0, self.model
        )
        return f"ScalarLinearExpression: {expr_string}"

    @property
    def coeffs(
        self,
    ) -> tuple[int | float, ...]:
        return self._coeffs

    @property
    def vars(
        self,
    ) -> tuple[int, ...] | tuple[int, ...]:
        return self._vars

    @property
    def model(self) -> Model:
        return self._model

    def __add__(
        self, other: ScalarLinearExpression | ScalarVariable
    ) -> ScalarLinearExpression:
        if isinstance(other, variables.ScalarVariable):
            coeffs = self.coeffs + (1,)
            vars = self.vars + (other.label,)
            return ScalarLinearExpression(coeffs, vars, self.model)
        elif not isinstance(other, ScalarLinearExpression):
            raise TypeError(
                f"unsupported operand type(s) for +: {type(self)} and {type(other)}"
            )

        coeffs = self.coeffs + other.coeffs
        vars = self.vars + other.vars
        return ScalarLinearExpression(coeffs, vars, self.model)

    def __radd__(
        self, other: int | float
    ) -> ScalarLinearExpression | NotImplementedType:
        # This is needed for using python's sum function
        if other == 0:
            return self
        return NotImplemented

    @property
    def nterm(self) -> int:
        return len(self.vars)

    def __sub__(
        self, other: ScalarVariable | ScalarLinearExpression
    ) -> ScalarLinearExpression:
        if isinstance(other, variables.ScalarVariable):
            other = other.to_scalar_linexpr(1)
        elif not isinstance(other, ScalarLinearExpression):
            raise TypeError(
                f"unsupported operand type(s) for -: {type(self)} and {type(other)}"
            )

        return ScalarLinearExpression(
            self.coeffs + tuple(-c for c in other.coeffs),
            self.vars + other.vars,
            self.model,
        )

    def __neg__(self) -> ScalarLinearExpression:
        return ScalarLinearExpression(
            tuple(-c for c in self.coeffs), self.vars, self.model
        )

    def __mul__(self, other: float | int) -> ScalarLinearExpression:
        if not isinstance(other, int | float | np.number):
            raise TypeError(
                f"unsupported operand type(s) for *: {type(self)} and {type(other)}"
            )

        return ScalarLinearExpression(
            tuple(other * c for c in self.coeffs), self.vars, self.model
        )

    def __rmul__(self, other: int) -> ScalarLinearExpression:
        return self.__mul__(other)

    def __truediv__(self, other: float | int) -> ScalarLinearExpression:
        if not isinstance(other, int | float | np.number):
            raise TypeError(
                f"unsupported operand type(s) for /: {type(self)} and {type(other)}"
            )
        return self.__mul__(1 / other)

    def __le__(self, other: int | float) -> AnonymousScalarConstraint:
        if not isinstance(other, int | float | np.number):
            raise TypeError(
                f"unsupported operand type(s) for <=: {type(self)} and {type(other)}"
            )

        return constraints.AnonymousScalarConstraint(self, LESS_EQUAL, other)

    def __ge__(self, other: int | float) -> AnonymousScalarConstraint:
        if not isinstance(other, int | float | np.number):
            raise TypeError(
                f"unsupported operand type(s) for >=: {type(self)} and {type(other)}"
            )

        return constraints.AnonymousScalarConstraint(self, GREATER_EQUAL, other)

    def __eq__(  # type: ignore[override]
        self, other: int | float
    ) -> AnonymousScalarConstraint:
        if not isinstance(other, int | float | np.number):
            raise TypeError(
                f"unsupported operand type(s) for ==: {type(self)} and {type(other)}"
            )

        return constraints.AnonymousScalarConstraint(self, EQUAL, other)

    def __gt__(self, other: int | float) -> AnonymousScalarConstraint:
        raise NotImplementedError(
            "Inequalities only ever defined for >= rather than >."
        )

    def __lt__(self, other: int | float) -> AnonymousScalarConstraint:
        raise NotImplementedError(
            "Inequalities only ever defined for >= rather than >."
        )

    def to_linexpr(self) -> LinearExpression:
        coeffs = xr.DataArray(list(self.coeffs), dims=TERM_DIM)
        vars = xr.DataArray(list(self.vars), dims=TERM_DIM)
        ds = xr.Dataset({"coeffs": coeffs, "vars": vars})
        return LinearExpression(ds, self.model)


SUPPORTED_EXPRESSION_TYPES = (
    BaseExpression,
    ScalarLinearExpression,
    variables.Variable,
    variables.ScalarVariable,
)
