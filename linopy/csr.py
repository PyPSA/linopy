"""
The sparse backing of a LinearExpression: ``A @ x + c`` in CSR form.

In a sparse model (``Model(sparse=True)``),
``expr.groupby(g).sum()`` returns an ordinary
:class:`~linopy.expressions.LinearExpression` backed by a
:class:`CSRStore`: same public type, different backing, akin to
dask-backed xarray objects. The CSR form is ragged along ``_term``, with no
fixed term count per row, and canonicalized lazily: like a dense cell, a row
may hold its terms in any order and the same variable more than once, the
coefficients of a repeated variable adding up. Operations stack, interleave
and gather the stored terms as they are; :func:`canonical` (duplicate
variables summed, terms label-ordered) runs once where a consumer needs it,
when a constraint is built on it (:class:`linopy.constraints.Constraint`),
which also covers matrix assembly and export. ``nterm`` is the widest stored
row, as for the dense term layout of the same operation. The stored arrays
(``data``, ``indices``, ``indptr`` and ``const``) are read-only views, so
results share them with their operands, and an in-place write, e.g. scipy
sorting or summing a stored matrix, fails; a consumer needing canonical form
works on a copy, as :func:`canonical` does.
Grouping, ``sum``, ``merge``/``+``/``-``, scaling and
``@``/``dot`` are sparse linear algebra. Zero policy: the structural
operations (grouping via :meth:`aggregate`, :meth:`sum`, merge via
:meth:`add`, scaling, reindexing) keep explicit zero coefficients, moving
the stored terms through COO, row stacking, interleaving or row gathers; only
the product with a constant matrix, ``@``/``dot``, prunes them. Either way
cell activeness is carried by ``const`` alone, independent of term layout.
Any operation without a sparse branch expands the expression through
``.data`` to the mathematically identical dense rectangle in label-ordered term
layout; this is valid because the convention does not fix the term layout.

This module documents the CSR structure only, working on plain datasets. The
one bridge back to the dense store is :meth:`CSRStore.to_dense`, which wraps
the expanded dataset in a :class:`~linopy.store.DenseStore`. The reverse
bridge is :meth:`CSRStore.from_dense`.
"""

from __future__ import annotations

import functools
import math
import operator
import sys
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypeAlias, final

import numpy as np
import pandas as pd
import scipy.sparse
from numpy.typing import ArrayLike, DTypeLike
from xarray import DataArray, Dataset, IndexVariable, broadcast

from linopy.common import lookup_table
from linopy.config import options
from linopy.constants import HELPER_DIMS, TERM_DIM, PerformanceWarning
from linopy.semantics import (
    _LINOPY_ROOT,
    check_arithmetic_nan,
    warn_absorbed_terms,
    warn_outside_linopy,
)
from linopy.store import (
    CSR_COLUMNS_ATTR,
    STORE_KIND_ATTR,
    DenseStore,
    Reason,
    Store,
    merged_grid,
    on_cells,
)

if TYPE_CHECKING:
    from linopy.common import VariableLabelIndex
    from linopy.model import Model

CONTRACTION_CHUNK = 64
"""Kept-axis block size of the chunked Kronecker product in ``dot``."""

AuxCoords: TypeAlias = dict[str, tuple[str | tuple[()], np.ndarray]]
"""Auxiliary coordinates as ``name -> (grid dim, values)``, dim ``()`` for a scalar."""

_SCALAR_DIM = "_scalar"


@dataclass(frozen=True, eq=False)
class Grid:
    """
    The flat coordinate grid a CSR row layout is defined on.

    ``indexes`` maps each grid dimension to its labels, ordered as the
    dimensions are, so row ``i`` of a CSR matrix is cell ``i`` of the
    C-order flattening of that grid. ``aux`` holds the auxiliary
    coordinates as ``name -> (grid dim, values)``, e.g. the key levels of a
    grouped result kept stacked over the observed key combinations; a
    scalar coordinate, e.g. left by a scalar selection, has dim ``()``.
    """

    indexes: dict[str, pd.Index]
    aux: AuxCoords = field(default_factory=dict)
    _dataset: Dataset | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "aux", {n: (d, _readonly(v)) for n, (d, v) in self.aux.items()}
        )

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_dataset": None}

    @classmethod
    def from_dataset(cls, ds: Dataset | DataArray, dims: Iterable[str]) -> Grid:
        """Build from the indexes and auxiliary coordinates ``ds`` carries on ``dims``."""
        dims = tuple(dims)
        indexes = {d: ds.get_index(d).rename(d) for d in dims}
        return cls(indexes, _aux_coords(ds, set(dims)))

    @property
    def dims(self) -> tuple[str, ...]:
        return tuple(self.indexes)

    @property
    def coords(self) -> list[pd.Index]:
        return list(self.indexes.values())

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(i) for i in self.indexes.values())

    def to_dataset(self) -> Dataset:
        """
        The grid's indexes and auxiliary coordinates as a coordinate-only Dataset.

        It is built once per grid and handed out as a shallow copy: building
        one from the indexes costs several times the copy.
        """
        built = self._dataset
        if built is None:
            built = Dataset(coords=self.indexes | self.aux)
            object.__setattr__(self, "_dataset", built)
        return built.copy(deep=False)

    @property
    def size(self) -> int:
        """Number of flat cells; one for the zero-dimensional grid."""
        shape = self.shape
        return int(np.prod(shape, dtype=np.int64)) if shape else 1

    @property
    def strides(self) -> dict[str, int]:
        """C-order row stride per dimension."""
        shape = self.shape
        return {
            d: int(np.prod(shape[i + 1 :], dtype=np.int64))
            for i, d in enumerate(self.dims)
        }

    @property
    def is_unique(self) -> bool:
        """Whether every dimension's labels are unique."""
        return all(i.is_unique for i in self.indexes.values())

    def indexer(self, other: Grid) -> tuple[np.ndarray, np.ndarray]:
        """
        Map ``other``'s cells onto this grid, matched by dim name: the flat
        target row of each source cell, and a mask of the cells whose labels
        all survive. A dim this grid lacks is broadcast.
        """
        strides = self.strides
        positions = {
            d: _positions(self.indexes[d], i)
            if d in strides
            else np.zeros(len(i), dtype=np.int64)
            for d, i in other.indexes.items()
        }
        rows = _outer_sum([pos * strides.get(d, 0) for d, pos in positions.items()])
        valid = _outer_sum([pos == -1 for pos in positions.values()]) == 0
        return rows, valid

    def rename(self, names: Mapping[str, str]) -> Grid:
        """Relabel dimensions; the cell layout is unchanged."""
        indexes = {
            names.get(d, d): i.rename(names.get(d, d)) for d, i in self.indexes.items()
        }
        aux = {
            n: (names.get(d, d) if isinstance(d, str) else d, v)
            for n, (d, v) in self.aux.items()
        }
        return Grid(indexes, aux)

    def select(self, dims: Iterable[str]) -> Grid:
        """
        Select and order the given dimensions; labels unchanged, auxiliary
        coordinates on dropped dimensions dropped, scalar ones kept.
        """
        dims = tuple(dims)
        aux = {
            n: (d, v)
            for n, (d, v) in self.aux.items()
            if not isinstance(d, str) or d in dims
        }
        return Grid({d: self.indexes[d] for d in dims}, aux)

    def isel(
        self, indexers: Mapping[Any, int | slice], drop: bool = False
    ) -> tuple[Grid, np.ndarray]:
        """
        The grid at the positions ``indexers`` picks, as ``Dataset.isel``
        gives it, and the flat cell of this grid each of its cells comes from.
        """
        at = tuple(indexers.get(d, slice(None)) for d in self.dims)
        rows = np.arange(self.size).reshape(self.shape)[at].reshape(-1)
        picked = {d: i for d, i in indexers.items() if not isinstance(i, slice)}
        indexes = {
            d: index[position]
            for (d, index), position in zip(self.indexes.items(), at)
            if d not in picked
        }
        aux: AuxCoords = {}
        if not drop:
            aux = {
                d: ((), IndexVariable((d,), self.indexes[d])[i].to_numpy())
                for d, i in picked.items()
            }
        for name, (d, values) in self.aux.items():
            if not isinstance(d, str) or d not in indexers:
                aux[name] = (d, values)
            elif d not in picked:
                aux[name] = (d, values[indexers[d]])
            elif not drop:
                aux[name] = ((), values[indexers[d], ...])
        return Grid(indexes, aux), rows

    def with_indexes(self, indexers: Mapping[Any, Any]) -> Grid:
        """
        Replace the labels of the named dimensions; the rest, and the
        auxiliary coordinates, unchanged.
        """
        indexes = {
            d: pd.Index(indexers[d], name=d) if d in indexers else i
            for d, i in self.indexes.items()
        }
        return replace(self, indexes=indexes)

    def conform(self, target: Grid) -> Grid:
        """``target`` carrying this grid's auxiliary coordinates, reindexed onto its labels."""
        aux = {n: a for n, a in self.aux.items() if n not in target.indexes}
        for name, (d, values) in aux.items():
            if isinstance(d, str):
                series = pd.Series(values, index=self.indexes[d])
                aux[name] = (d, series.reindex(target.indexes[d]).to_numpy())
        return Grid(target.indexes, aux)

    def same_layout(self, other: Grid) -> bool:
        """Whether both grids have the same dims and labels, auxiliary coordinates aside."""
        return self.dims == other.dims and all(
            i.equals(other.indexes[d]) for d, i in self.indexes.items()
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        if not self.same_layout(other) or self.aux.keys() != other.aux.keys():
            return False
        for name, (d, values) in self.aux.items():
            other_d, other_values = other.aux[name]
            if d != other_d:
                return False
            if not pd.Index(np.atleast_1d(values)).equals(
                pd.Index(np.atleast_1d(other_values))
            ):
                return False
        return True

    def dataarray(self, values: np.ndarray, name: str | None = None) -> DataArray:
        """Wrap one value per flat cell as a DataArray on the grid's coordinates."""
        coords = self.to_dataset().coords
        return DataArray(
            values.reshape(self.shape), coords=coords, dims=self.dims, name=name
        )


@final
@dataclass(frozen=True)
class CSRStore(Store):
    """
    An expression as ``A @ x + c`` over a fixed coordinate grid.

    ``csr`` has one row per flat cell of ``grid`` and one column per raw
    variable label — label columns stay valid when variables are added to
    the model later; realization maps them to dense positions. ``const`` is
    the per-cell constant, NaN for an absent cell, which carries no terms.
    Auxiliary coordinates live on the ``grid``.
    """

    csr: scipy.sparse.csr_array
    const: np.ndarray
    grid: Grid
    model: Model
    _positional_cache: _PositionalCache | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _canonical: bool = field(default=False, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        csr = self.csr
        dtype = index_dtype(csr.nnz, csr.shape, self.model)
        indices = csr.indices.astype(dtype, copy=False)
        indptr = csr.indptr.astype(dtype, copy=False)
        arrays = tuple(_readonly(a, copy=False) for a in (csr.data, indices, indptr))
        csr = scipy.sparse.csr_array(arrays, shape=csr.shape)
        object.__setattr__(self, "csr", csr)
        object.__setattr__(self, "const", _readonly(self.const, copy=False))

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_positional_cache": None}

    @property
    def shape(self) -> tuple[int, ...]:
        return self.grid.shape

    @property
    def n_cells(self) -> int:
        return self.csr.shape[0]

    @property
    def nterm(self) -> int:
        return csr_nterm(self.csr)

    def cell(self, indices: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Coefficients, label-ordered variable labels and constant of the grid
        cell at ``indices``, a repeated variable listed per stored term as in
        a dense cell. An absent cell returns empty coefficient and label
        arrays.
        """
        row = int(np.ravel_multi_index(indices, self.grid.shape)) if indices else 0
        const = float(self.const[row])
        start, end = self.csr.indptr[row], self.csr.indptr[row + 1]
        if np.isnan(const):
            end = start
        vars_, coeffs = self.csr.indices[start:end], self.csr.data[start:end]
        order = np.argsort(vars_, kind="stable")
        return coeffs[order], vars_[order], const

    @classmethod
    def from_grouper(
        cls,
        source: Store,
        model: Model,
        grouper: pd.Series | pd.DataFrame,
        group_dim: str,
        stacked: bool,
        coord_dims: tuple[str, ...],
    ) -> CSRStore:
        """
        Build the grouped sum in CSR form.

        The grouper is conformed to the expression's member index by label
        (upstream alignment checks guarantee equal label sets) and group
        labels are sorted. A DataFrame grouper (one column per key) yields
        one grid dim per key -- the cartesian grid, absent combinations being
        empty cells -- or, ``stacked``, a single ``group_dim`` over the
        observed key combinations only, the key values attached as auxiliary
        coordinates. The new dims take the member dim's slot in
        ``coord_dims``. A dense ``source`` is scattered from its dataset, a
        CSR one regrouped through :meth:`aggregate`.
        """
        ds = (
            source.grid.to_dataset()
            if isinstance(source, CSRStore)
            else source.to_dataset()
        )
        member_dim = str(grouper.index.name)
        if member_dim in ds.indexes:
            grouper = grouper.reindex(ds.indexes[member_dim])
        elif len(grouper) != ds.sizes[member_dim]:
            raise ValueError(f"grouper length does not match dimension {member_dim!r}")
        if grouper.isna().to_numpy().any():
            raise ValueError(
                "Cannot group by a pandas object containing NaN values. "
                "Drop or fill the corresponding entries before grouping."
            )
        frame = grouper if isinstance(grouper, pd.DataFrame) else grouper.to_frame()
        keys = [str(k) for k in frame.columns]
        scatter_codes: dict[str, np.ndarray] = {}
        indexes: dict[str, pd.Index] = {}
        aux: AuxCoords = {}
        if isinstance(grouper, pd.Series):
            codes, uniques = pd.factorize(frame.iloc[:, 0], sort=True)
            scatter_codes[group_dim] = codes
            indexes[group_dim] = pd.Index(uniques, name=group_dim)
        elif stacked:
            codes, uniques = pd.factorize(pd.MultiIndex.from_frame(frame), sort=True)
            scatter_codes[group_dim] = codes
            indexes[group_dim] = pd.RangeIndex(len(uniques), name=group_dim)
            aux = {
                k: (group_dim, uniques.get_level_values(i).to_numpy())
                for i, k in enumerate(keys)
            }
        else:
            for col, k in zip(frame.columns, keys):
                codes, uniques = pd.factorize(frame[col], sort=True)
                scatter_codes[k] = codes
                indexes[k] = pd.Index(uniques, name=k)
        new_dims = tuple(scatter_codes)
        grid_dims = tuple(
            d for dim in coord_dims for d in (new_dims if dim == member_dim else (dim,))
        )
        for d in coord_dims:
            if d != member_dim:
                indexes[d] = ds.get_index(d).rename(d)
        aux |= _aux_coords(ds, set(coord_dims) - {member_dim})
        grid = Grid({d: indexes[d] for d in grid_dims}, aux)
        if not isinstance(source, CSRStore):
            return cls._from_scatter(ds, model, grid, member_dim, scatter_codes, True)
        member_rows = _member_rows(grid, scatter_codes, ds.sizes[member_dim])
        rows = _cell_rows(grid, member_rows, member_dim, source.grid.dims)
        return source.aggregate(grid, rows)

    @classmethod
    def from_dense(cls, ds: Dataset, model: Model) -> CSRStore:
        """Convert a dense expression to CSR form on its own coordinate grid."""
        grid_dims = tuple(str(d) for d in ds.coeffs.dims if d not in HELPER_DIMS)
        grid = Grid.from_dataset(ds, grid_dims)
        if not grid_dims:
            scalar = ds.expand_dims(_SCALAR_DIM)
            return cls._from_scatter(scalar, model, grid, _SCALAR_DIM, {}, False)
        first = grid_dims[0]
        codes = {first: np.arange(len(grid.indexes[first]))}
        return cls._from_scatter(ds, model, grid, first, codes, False)

    @classmethod
    def from_labels(cls, ds: Dataset, model: Model) -> CSRStore:
        """
        Build a one-term expression with constant zero from a dataset of
        variable labels ``vars`` and coefficients ``coeffs``, broadcast
        against each other, row ``i`` holding the term of cell ``i``. A
        masked label (``-1``) leaves its cell absent.
        """
        labels, coeff_da = broadcast(ds.vars, ds.coeffs)
        grid = Grid.from_dataset(ds, (str(d) for d in labels.dims))
        vars_ = labels.to_numpy().reshape(-1)
        coeffs = coeff_da.transpose(*labels.dims).to_numpy().reshape(-1)
        return cls._one_term(vars_, coeffs, grid, model)

    @classmethod
    def from_term(
        cls, labels: DataArray, coefficient: float | np.ndarray, model: Model
    ) -> CSRStore:
        """
        The one-term store ``coefficient * labels`` on the grid of
        ``labels``, ``coefficient`` a number or an array broadcasting to
        it, as :func:`~linopy.store.on_cells` gives. A masked label (``-1``)
        leaves its cell absent.
        """
        grid = Grid.from_dataset(labels, map(str, labels.dims))
        coeffs = np.broadcast_to(np.asarray(coefficient, dtype=float), labels.shape)
        vars_ = labels.to_numpy().reshape(-1)
        return cls._one_term(vars_, coeffs.reshape(-1), grid, model)

    @classmethod
    def _one_term(
        cls, vars_: np.ndarray, coeffs: np.ndarray, grid: Grid, model: Model
    ) -> CSRStore:
        """
        Row ``i`` holding the term ``coeffs[i] * vars_[i]`` with constant
        zero, absent where ``vars_[i]`` is ``-1``. Where no cell is absent,
        the zero constant is a broadcast view, as on the dense store.
        """
        shape = (vars_.size, model._xCounter)
        dtype = index_dtype(vars_.size, shape, model)
        present = vars_ != -1
        indptr = indptr_from_counts(present, dtype)
        if present.all():
            const = np.broadcast_to(0.0, vars_.size)
        else:
            vars_, coeffs = vars_[present], coeffs[present]
            const = np.where(present, 0.0, np.nan)
        indices = vars_.astype(dtype, copy=False)
        arrays = (np.ascontiguousarray(coeffs, dtype=float), indices, indptr)
        return cls(scipy.sparse.csr_array(arrays, shape=shape), const, grid, model)

    @classmethod
    def _from_scatter(
        cls,
        ds: Dataset,
        model: Model,
        grid: Grid,
        member_dim: str,
        scatter_codes: dict[str, np.ndarray],
        skipna: bool,
    ) -> CSRStore:
        """
        Scatter an expression's terms into grid rows (conceptually ``G @ A``):
        ``member_dim`` lands in the contiguous block of grid dims named by
        ``scatter_codes`` (one row-position array per dim), every other grid
        dim maps one-to-one, and the COO to CSR conversion stacks the terms of
        each cell, giving the group sum. Cells no member lands in stay absent
        (NaN const). With ``skipna``, NaN member constants count as 0 in the
        sum; without it, a NaN member constant propagates and leaves the cell
        absent (NaN const).
        """
        grid_dims = grid.dims
        slot = min((grid_dims.index(d) for d in scatter_codes), default=0)
        transposed = [d for d in grid_dims if d not in scatter_codes]
        transposed.insert(slot, member_dim)
        member_rows = _member_rows(grid, scatter_codes, ds.sizes[member_dim])
        cell_rows = _cell_rows(grid, member_rows, member_dim, transposed)

        coeffs = ds.coeffs.transpose(*transposed, TERM_DIM).to_numpy().reshape(-1)
        vars_ = ds.vars.transpose(*transposed, TERM_DIM).to_numpy().reshape(-1)
        rows = np.repeat(cell_rows, ds.sizes[TERM_DIM])
        keep = (vars_ != -1) & ~np.isnan(coeffs)

        full_size = grid.size
        csr = coo_to_csr(
            coeffs[keep], rows[keep], vars_[keep], (full_size, model._xCounter), model
        )

        const_vals = ds.const.transpose(*transposed).to_numpy().reshape(-1)
        if skipna:
            const_vals = np.where(np.isnan(const_vals), 0.0, const_vals)
        const = np.full(full_size, np.nan)
        const[cell_rows] = 0.0
        np.add.at(const, cell_rows, const_vals)

        return cls(csr, const, grid, model)

    def aggregate(self, grid: Grid, rows: np.ndarray) -> CSRStore:
        """
        Sum source rows into the cells of ``grid``, row ``i`` landing in cell
        ``rows[i]`` (conceptually ``G @ A``), their terms stacked in row order,
        explicit zeros kept, as by :meth:`add`. Rows already in cell order
        share the stored arrays, others are gathered into cell order first.
        The constant is the NaN-skipping sum of its rows' constants (NaN
        counts as 0); cells no row lands in are absent. Auxiliary coordinates
        are ``grid``'s.
        """
        shape = (grid.size, self.csr.shape[1])
        source = self.csr
        if (rows[1:] < rows[:-1]).any():
            order, bounds = _grouped(rows, grid.size)
            if (np.diff(source.indptr) == 1).all():
                entries = (source.data[order], source.indices[order], source.indptr)
                source = scipy.sparse.csr_array(entries, shape=source.shape)
            else:
                source = source[order]
        else:
            bounds = indptr_from_counts(
                np.bincount(rows, minlength=grid.size), np.int64
            )
        dtype = index_dtype(source.nnz, shape, self.model)
        indptr = source.indptr[bounds].astype(dtype, copy=False)
        indices = source.indices.astype(dtype, copy=False)
        csr = scipy.sparse.csr_array((source.data, indices, indptr), shape=shape)
        weights = np.where(np.isnan(self.const), 0.0, self.const)
        const = np.bincount(rows, weights=weights, minlength=grid.size).astype(float)
        const[np.diff(bounds) == 0] = np.nan
        return replace(self, csr=csr, const=const, grid=grid)

    def sum(self, dims: Iterable[str] | None = None) -> CSRStore:
        """
        Sum over grid dimensions, all if None. The kept dims stay in grid
        order with their auxiliary coordinates, and every kept cell is
        present, its constant the NaN-skipping sum of its members; summing
        no dim leaves the store as is.
        """
        source_dims = self.grid.dims
        dims = set(source_dims if dims is None else dims)
        if not dims:
            return self
        kept = [d for d in source_dims if d not in dims]
        grid = self.grid.select(kept)
        summed = tuple(source_dims.index(d) for d in source_dims if d in dims)
        axes = [source_dims.index(d) for d in kept] + list(summed)
        block = math.prod(self.grid.shape[i] for i in summed)
        const = np.nansum(self.const.reshape(self.grid.shape), axis=summed)
        source = self.csr
        if axes != sorted(axes):
            source = _transposed_rows(source, self.grid.shape, axes)
        shape = (grid.size, self.csr.shape[1])
        indptr = source.indptr[np.arange(grid.size + 1) * block]
        csr = scipy.sparse.csr_array((source.data, source.indices, indptr), shape=shape)
        return replace(self, csr=csr, const=const.reshape(-1), grid=grid)

    def to_sparse(self, reason: Reason | None = None) -> CSRStore:
        return self

    def to_dataset(self) -> Dataset:
        _quiet_densify_notice()
        return self.to_dense().ds

    def copy(self, model: Model, deep: bool = True) -> CSRStore:
        if not deep:
            return replace(self, model=model)
        return replace(self, csr=self.csr.copy(), const=self.const.copy(), model=model)

    def to_netcdf_vars(self) -> Dataset:
        csr = self.csr
        data_vars = {
            "data": DataArray(csr.data, dims=["_nnz"]),
            "indices": DataArray(csr.indices, dims=["_nnz"]),
            "indptr": DataArray(csr.indptr, dims=["_indptr"]),
            "const": self.grid.dataarray(self.const),
        }
        attrs = {STORE_KIND_ATTR: "csr", CSR_COLUMNS_ATTR: csr.shape[1]}
        return Dataset(data_vars, attrs=attrs)

    @classmethod
    def read_netcdf_vars(cls, ds: Dataset, model: Model) -> CSRStore:
        const = ds["const"]
        grid = Grid.from_dataset(const, map(str, const.dims))
        arrays = (ds["data"].values, ds["indices"].values, ds["indptr"].values)
        shape = (grid.size, int(ds.attrs[CSR_COLUMNS_ATTR]))
        csr = scipy.sparse.csr_array(arrays, shape=shape)
        return cls(csr, const.values.reshape(-1), grid, model)

    def dataarray(self, values: np.ndarray, name: str) -> DataArray:
        return self.grid.dataarray(values, name=name)

    @property
    def is_constant(self) -> bool:
        return self.n_cells > 0 and not self.csr.nnz

    def has_terms(self) -> np.ndarray:
        return np.diff(self.csr.indptr) > 0

    def terms(
        self, active: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        present = ~np.isnan(self.const)
        if active is not None:
            present &= active
        csr = self.csr
        live = self._live(present)
        data, indices, indptr = keep_entries(csr.data, csr.indices, csr.indptr, live)
        return np.diff(indptr), indices, data

    def variable_labels(self) -> np.ndarray:
        return self.csr.indices

    def solution(
        self, label_solution: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        sol = label_solution(self.csr.indices)[: self.csr.shape[1]]
        return self.csr @ np.nan_to_num(sol) + self.const

    def canonical(self) -> CSRStore:
        """
        See :meth:`Store.canonical`; returns this store if it is canonical.
        A store remembers being canonical, and so does one :meth:`with_grid`
        or :meth:`prune` derives from it; any other store checks again.
        """
        if self._canonical:
            return self
        csr = canonical(self.csr)
        store = self if csr is self.csr else replace(self, csr=csr)
        object.__setattr__(store, "_canonical", True)
        return store

    def nnz(self, active_rows: np.ndarray) -> int:
        return int(np.count_nonzero(self._live(active_rows)))

    def positional_csr(
        self, label_index: VariableLabelIndex, active_rows: np.ndarray, name: str
    ) -> scipy.sparse.csr_array:
        """
        The stored rows at ``active_rows`` with label columns replaced by
        dense positions and explicit zeros dropped, ``data`` and ``indptr``
        the stored arrays where all rows are active and no coefficient is
        zero. The result arrays are cached by weak reference,
        keyed on ``label_index.label_to_pos``, which is rebuilt whenever
        variables are added or removed, and on ``active_rows``: while a
        caller such as a ``ModelSnapshot`` holds them, repeated calls return
        the same arrays. The store is immutable, so a new store starts
        without a cache.
        """
        label_to_pos = label_index.label_to_pos
        n_cols = label_index.n_active_vars
        if self._positional_cache is not None:
            cached_label_to_pos, cached_rows, refs = self._positional_cache
            arrays = [ref() for ref in refs]
            data, cols, indptr = arrays
            if (
                cached_label_to_pos is label_to_pos
                and data is not None
                and cols is not None
                and indptr is not None
                and np.array_equal(cached_rows, active_rows)
            ):
                return _positional_csr(data, cols, indptr, len(indptr) - 1, n_cols)
        data, indices, indptr = self.csr.data, self.csr.indices, self.csr.indptr
        live = self._live(active_rows)
        if not live.all():
            data, indices, indptr = keep_entries(data, indices, indptr, live)
        if not active_rows.all():
            indptr = np.append(indptr[:-1][active_rows], indptr[-1])
        positional = _csr_from_label_columns(
            data, indices, indptr, len(indptr) - 1, label_index, name
        )
        refs = (
            weakref.ref(positional.data),
            weakref.ref(positional.indices),
            weakref.ref(positional.indptr),
        )
        cache = (label_to_pos, active_rows.copy(), refs)
        object.__setattr__(self, "_positional_cache", cache)
        return positional

    def with_grid(self, grid: Grid) -> CSRStore:
        store = replace(self, grid=grid)
        object.__setattr__(store, "_canonical", self._canonical)
        return store

    def live_terms(self) -> np.ndarray:
        """
        Mask over the stored terms: the cell is present and the coefficient
        is nonzero.
        """
        return self._live(~np.isnan(self.const))

    def _live(self, rows: np.ndarray) -> np.ndarray:
        """Mask over the stored terms: the coefficient is nonzero and the row in ``rows``."""
        live = self.csr.data != 0
        if not rows.all():
            live &= repeat_per_row(rows, self.csr.indptr)
        return live

    def prune(self, tol: float = 0.0) -> CSRStore:
        """
        Drop the coefficients of at most ``tol`` in magnitude; cell activeness
        stays with ``const``. Returns this store if none is that small.
        """
        keep = ~(np.abs(self.csr.data) <= tol)
        if keep.all():
            return self
        arrays = keep_entries(self.csr.data, self.csr.indices, self.csr.indptr, keep)
        store = replace(self, csr=scipy.sparse.csr_array(arrays, shape=self.csr.shape))
        object.__setattr__(store, "_canonical", self._canonical)
        return store

    def scale(
        self,
        factor: float | np.ndarray,
        op: Callable[[Any, Any], Any] = operator.mul,
    ) -> CSRStore:
        """
        Apply ``op`` with ``factor`` -- a scalar or one value per cell -- to
        every coefficient and to the constant. Explicit zeros are kept, as by
        :meth:`add`; a NaN it produces in a live cell raises.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            const = op(self.const, factor)
        check_arithmetic_nan(const, op, factor, self.const)
        return self._scaled_terms(factor, op).assign_const(const)

    def _scaled_terms(
        self, factor: float | np.ndarray, op: Callable[[Any, Any], Any]
    ) -> CSRStore:
        """Apply ``op`` with a scalar or per-cell ``factor`` to every coefficient."""
        per_term = factor
        if np.ndim(factor):
            per_term = repeat_per_row(factor, self.csr.indptr)
        with np.errstate(divide="ignore", invalid="ignore"):
            data = op(self.csr.data, per_term)
        check_arithmetic_nan(data, op, per_term)
        csr = scipy.sparse.csr_array(
            (data, self.csr.indices, self.csr.indptr), shape=self.csr.shape
        )
        return replace(self, csr=csr)

    def assign_const(self, const: np.ndarray) -> CSRStore:
        """
        Replace the per-cell constant; a cell made absent (NaN) drops its
        terms.
        """
        return replace(self, const=const).absorbed()

    def combine(
        self,
        const: DataArray,
        op: Callable[[Any, Any], Any],
        factor: DataArray | None = None,
        reindex: bool = False,
    ) -> CSRStore | Reason:
        """
        See :meth:`Store.combine`; the cells are spread over the dims
        ``const`` adds to the grid, the auxiliary coordinates are those
        ``const`` carries.
        """
        new = [str(d) for d in const.dims if d not in self.grid.dims]
        dims = (*self.grid.dims, *new)
        const = const.transpose(*dims)
        grid = Grid.from_dataset(const, dims)
        if new:
            store = self.broadcast(grid)
        else:
            store = self.reindex(grid) if reindex else self
        if factor is not None:
            factor = factor.broadcast_like(const).transpose(*dims)
            store = store._scaled_terms(factor.to_numpy().reshape(-1), op)
        return store.assign_const(const.to_numpy().reshape(-1)).with_grid(grid)

    def on_cells(self, value: Any) -> float | np.ndarray | None:
        return on_cells(value, self.grid.dims, self.grid.to_dataset())

    def moved(self, rhs: float | np.ndarray) -> tuple[CSRStore, DataArray]:
        store = self.absorbed()
        const = store.const.reshape(self.grid.shape)
        with np.errstate(all="ignore"):
            moved = rhs - const
        check_arithmetic_nan(moved, operator.sub, rhs, const)
        zero = np.broadcast_to(0.0, store.n_cells)
        return store.assign_const(zero), self.grid.dataarray(moved)

    def absorbed(self, report: bool = False) -> CSRStore:
        """
        Drop the terms of the absent cells; with ``report`` and
        ``options["warn_on_absorbed_terms"]`` set, the cells that held terms
        go to :func:`~linopy.semantics.warn_absorbed_terms`.
        """
        cells = np.isnan(self.const)
        if report and options["warn_on_absorbed_terms"]:
            held = cells & (np.diff(self.csr.indptr) > 0)
            warn_absorbed_terms(held.reshape(self.grid.shape), self.grid.indexes)
        return self._without_terms(cells)

    def _without_terms(self, cells: np.ndarray) -> CSRStore:
        """Drop the terms of the cells in the mask ``cells``."""
        counts = np.diff(self.csr.indptr)
        if not counts[cells].any():
            return self
        keep = np.repeat(~cells, counts)
        kept = np.where(cells, 0, counts)
        indptr = indptr_from_counts(kept, self.csr.indptr.dtype)
        csr = scipy.sparse.csr_array(
            (self.csr.data[keep], self.csr.indices[keep], indptr),
            shape=self.csr.shape,
        )
        return replace(self, csr=csr)

    def take(self, rows: np.ndarray, grid: Grid) -> CSRStore:
        """
        Gather rows into the cells of ``grid``, cell ``i`` taking row
        ``rows[i]`` with its terms, explicit zeros included, and its constant;
        ``-1`` leaves the cell absent without terms. Auxiliary coordinates
        are ``grid``'s. Where every row stays in place, only the grid
        changes, and an equal grid returns this store.
        """
        n = self.n_cells
        if rows.shape == (n,) and np.array_equal(rows, np.arange(n)):
            return self if grid == self.grid else self.with_grid(grid)
        present = rows >= 0
        const = np.where(present, self.const[rows], np.nan)
        csr = self.csr[np.where(present, rows, 0)]
        return replace(self, csr=csr, const=const, grid=grid)._without_terms(~present)

    def concat(self, others: Iterable[CSRStore], dim: str, grid: Grid) -> CSRStore:
        """
        Stack this and ``others``, in that order, along ``dim`` into the
        cells of ``grid``, all operands sharing the labels of the other dims
        in this grid's dim order. Rows are gathered with their terms,
        explicit zeros included, and their constants. Auxiliary coordinates
        are ``grid``'s.
        """
        parts = (self, *others)
        n_cols = max(p.csr.shape[1] for p in parts)
        blocks = [
            scipy.sparse.csr_array(
                (p.csr.data, p.csr.indices, p.csr.indptr), shape=(p.n_cells, n_cols)
            )
            for p in parts
        ]
        csr = scipy.sparse.vstack(blocks, format="csr")
        if csr.shape[0] != grid.size:
            raise ValueError(
                f"Stacked {csr.shape[0]} rows into a grid of {grid.size} cells."
            )
        const = np.concatenate([p.const for p in parts])
        stacked = replace(self, csr=csr, const=const, grid=grid)
        axis = self.grid.dims.index(dim)
        if not axis:
            return stacked
        offsets = np.cumsum([0, *(p.n_cells for p in parts[:-1])])
        order = np.concatenate(
            [
                (o + np.arange(p.n_cells)).reshape(p.shape)
                for o, p in zip(offsets, parts)
            ],
            axis=axis,
        ).reshape(-1)
        return stacked.take(order, grid)

    def reindex(self, grid: Grid, fill: float = np.nan) -> CSRStore:
        """
        Remap rows onto a new grid, possibly in a new dim order: dropped
        labels vanish, new labels get ``fill`` as their constant (NaN: absent
        cells). A target that only permutes the cells gathers the rows
        directly, otherwise the remap goes through COO. Auxiliary coordinates
        follow the rows; those of ``grid`` are ignored.
        """
        row_map, valid = grid.indexer(self.grid)
        if valid.all() and grid.size == self.n_cells:
            source = lookup_table(row_map, grid.size, dtype=row_map.dtype)
            if (source >= 0).all():
                return self.take(source, self.grid.conform(grid))

        coo = self.csr.tocoo()
        keep = valid[coo.coords[0]]
        rows = row_map[coo.coords[0][keep]]
        cols = coo.coords[1][keep]
        n_cells = grid.size
        shape = (n_cells, self.csr.shape[1])
        csr = coo_to_csr(coo.data[keep], rows, cols, shape, self.model)
        const = np.full(n_cells, fill)
        const[row_map[valid]] = self.const[valid]
        return replace(
            self,
            csr=csr,
            const=const,
            grid=self.grid.conform(grid),
        )

    def rename(self, names: Mapping[str, str]) -> CSRStore:
        """Relabel grid dims; the CSR row layout is unchanged."""
        return self.with_grid(self.grid.rename(names))

    def same_grid(self, other: CSRStore) -> bool:
        """Whether both live on the same cells, auxiliary coordinates aside."""
        return self.grid.same_layout(other.grid)

    def add(self, *others: CSRStore, report: bool = False) -> CSRStore:
        """
        Sparse matrix addition == merge along the term dimension, over any
        number of operands on the same grid in one pass that interleaves each
        cell's terms, so explicit zero coefficients survive (scipy's ``+``
        drops them), keeping a cell with only zero-coefficient terms
        distinguishable from an empty cell. A cell absent in any operand is
        absent in the sum and carries no terms. Auxiliary coordinates
        propagate, earlier operands taking precedence, and conflicting ones
        raise (§11). With ``report``, the absent cells that held terms go to
        :func:`~linopy.semantics.warn_absorbed_terms`.
        """
        parts = (self, *others)
        const = functools.reduce(np.add, (p.const for p in parts))
        shape = (self.n_cells, max(p.csr.shape[1] for p in parts))
        csr = _interleaved([p.csr for p in parts], shape, self.model)
        res = replace(self, csr=csr, const=const, grid=merged_grid(parts))
        return res.absorbed(report)

    @classmethod
    def from_matmul(
        cls,
        source: CSRStore,
        matrix: scipy.sparse.csr_array,
        contracted_dims: Iterable[str],
        new_indexes: Iterable[pd.Index],
    ) -> CSRStore:
        return source.dot(matrix, contracted_dims, new_indexes)

    def dot(
        self,
        matrix: scipy.sparse.csr_array,
        contracted_dims: Iterable[str],
        new_indexes: Iterable[pd.Index],
    ) -> CSRStore:
        """
        Contract grid dimensions against a sparse constant (``expr @ C``).

        ``matrix`` is the constant flattened to
        ``(prod(contracted shape), prod(new shape))`` in C order over
        ``contracted_dims``, which are given in grid order. Each entry of
        ``new_indexes`` must be named after the dim it creates, which is read
        off its ``name``. The result lives on the kept grid dims followed by
        ``new_indexes`` and is
        ``kron(I_kept, matrix.T) @ csr``, evaluated in chunks of the kept axis
        so the operator never grows with the kept size.

        The result is in compact canonical form: duplicate variables summed,
        terms label-ordered and explicit zeros pruned -- unlike :meth:`add`,
        the sparse product drops them, so cell activeness is carried by
        ``const`` alone. Auxiliary coordinates on kept dims propagate, those
        on contracted dims drop.
        """
        contracted_dims = tuple(contracted_dims)
        kept = tuple(d for d in self.grid.dims if d not in contracted_dims)
        target = kept + contracted_dims
        source = (
            self if self.grid.dims == target else self.reindex(self.grid.select(target))
        )

        n_contracted = matrix.shape[0]
        kept_grid = source.grid.select(kept)
        n_kept = kept_grid.size
        const = np.nan_to_num(source.const)
        chunk = min(CONTRACTION_CHUNK, n_kept)
        operator = scipy.sparse.kron(
            scipy.sparse.eye_array(chunk), matrix.T, format="csr"
        )

        blocks = []
        const_blocks = []
        for start in range(0, n_kept, chunk):
            size = min(chunk, n_kept - start)
            block = (
                operator
                if size == chunk
                else scipy.sparse.kron(
                    scipy.sparse.eye_array(size), matrix.T, format="csr"
                )
            )
            rows = slice(start * n_contracted, (start + size) * n_contracted)
            blocks.append(column_compacted_matmul(block, source.csr[rows]))
            const_blocks.append(block @ const[rows])

        indexes = kept_grid.indexes | {str(i.name): i for i in new_indexes}
        return replace(
            source,
            csr=scipy.sparse.csr_array(scipy.sparse.vstack(blocks, format="csr")),
            const=np.concatenate(const_blocks),
            grid=Grid(indexes, kept_grid.aux),
        )

    def to_dense(self, reason: Reason | None = None) -> DenseStore:
        """
        Expand to the dense equivalent: terms label-ordered, a repeated
        variable kept per stored term as on the dense path, padded to the
        widest cell with the usual fill. Absent cells (NaN const) carry no
        terms. With a ``reason``, emits the densify notice naming it.
        """
        if reason is not None:
            _densify_notice(reason, self.model)
        label_dtype = self.model._dtypes["labels"]
        vars_, coeffs = csr_to_term_arrays(
            _label_ordered(self.csr), self.nterm, label_dtype
        )
        return DenseStore.from_arrays(self.grid, coeffs, vars_, self.const, self.model)


_PositionalCache: TypeAlias = tuple[
    np.ndarray, np.ndarray, tuple["weakref.ref[np.ndarray]", ...]
]


def _csr_from_label_columns(
    data: np.ndarray,
    vlabel_cols: np.ndarray,
    indptr: np.ndarray,
    n_rows: int,
    label_index: VariableLabelIndex,
    name: str,
) -> scipy.sparse.csr_array:
    """
    Build a CSR matrix from raw variable labels as column indices.

    Labels are mapped to dense positions in the active variable array, so the
    result is ``(n_rows, label_index.n_active_vars)`` wide regardless of when
    the label columns were assembled. ``data`` and, where its dtype is wide
    enough, ``indptr`` are the very arrays passed in, so callers can compare
    buffers by identity.
    """
    n_cols = label_index.n_active_vars
    cols = label_index.label_to_pos[vlabel_cols]
    if cols.size and min(cols.min(), vlabel_cols.min()) < 0:
        missing = vlabel_cols[(cols < 0) | (vlabel_cols < 0)]
        raise ValueError(
            f"Constraint '{name}' references variable labels that are no longer "
            f"part of the model, e.g. {missing[:5].tolist()}."
        )
    dtype = indptr.dtype if n_cols <= np.iinfo(indptr.dtype).max else np.int64
    return _positional_csr(data, cols.astype(dtype, copy=False), indptr, n_rows, n_cols)


def _positional_csr(
    data: np.ndarray, cols: np.ndarray, indptr: np.ndarray, n_rows: int, n_cols: int
) -> scipy.sparse.csr_array:
    """Wrap positional CSR components without copying ``data`` or ``cols``."""
    csr = scipy.sparse.csr_array(
        (data, cols, indptr.astype(cols.dtype, copy=False)), shape=(n_rows, n_cols)
    )
    csr.data = data
    csr.indices = cols
    return csr


def index_dtype(nnz: int, shape: tuple[int, ...], model: Model) -> np.dtype:
    """
    Index dtype of a CSR store: the model's label dtype, widened to int64
    only when the nonzeros or the shape outgrow it.
    """
    dtype = np.dtype(model._dtypes["labels"])
    return dtype if max(nnz, *shape) <= np.iinfo(dtype).max else np.dtype(np.int64)


def indptr_from_counts(counts: np.ndarray, dtype: DTypeLike) -> np.ndarray:
    """Row pointers of rows holding ``counts`` entries, in ``dtype``."""
    indptr = np.zeros(counts.size + 1, dtype=dtype)
    np.cumsum(counts, out=indptr[1:])
    return indptr


def repeat_per_row(values: ArrayLike, indptr: np.ndarray) -> np.ndarray:
    """``values``, one per row, repeated for every entry of its row."""
    return np.repeat(values, np.diff(indptr))


def keep_entries(
    data: np.ndarray, indices: np.ndarray, indptr: np.ndarray, keep: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CSR arrays holding only the entries in the mask ``keep``, rows unchanged."""
    positions = np.flatnonzero(keep)
    kept = np.searchsorted(positions, indptr).astype(indptr.dtype)
    return data[positions], indices[positions], kept


def column_compacted_matmul(
    left: scipy.sparse.csr_array, right: scipy.sparse.csr_array
) -> scipy.sparse.csr_array:
    """
    ``left @ right`` on the columns ``right`` uses only, label-ordered.

    scipy sizes its product scratch to the column count, which for a model
    CSR is every variable label; compacting keeps it to the used columns.
    """
    used, compact = np.unique(right.indices, return_inverse=True)
    product = left @ scipy.sparse.csr_array(
        (right.data, compact, right.indptr), shape=(right.shape[0], used.size)
    )
    product.sort_indices()
    return scipy.sparse.csr_array(
        (product.data, used[product.indices], product.indptr),
        shape=(left.shape[0], right.shape[1]),
    )


def _transposed_rows(
    csr: scipy.sparse.csr_array, shape: tuple[int, ...], axes: list[int]
) -> scipy.sparse.csr_array:
    """
    ``csr`` with its rows, the C-order cells of a grid of ``shape``,
    reordered as the cells of that grid transposed to ``axes``. Rows all
    holding the same number of terms move as one transposed block.
    """
    width = _row_width(csr.indptr)
    if width is None:
        cells = np.arange(csr.shape[0], dtype=csr.indptr.dtype).reshape(shape)
        return csr[cells.transpose(axes).reshape(-1)]
    term_axes = (*axes, len(shape))
    data, indices = (
        a.reshape(*shape, width).transpose(term_axes).reshape(-1)
        for a in (csr.data, csr.indices)
    )
    indptr = np.arange(csr.shape[0] + 1, dtype=csr.indptr.dtype)
    indptr *= width
    return scipy.sparse.csr_array((data, indices, indptr), shape=csr.shape)


def _row_width(indptr: np.ndarray) -> int | None:
    """The number of terms every row holds, None if the rows differ."""
    counts = np.diff(indptr)
    width = int(counts[0]) if counts.size else 0
    return None if (counts != width).any() else width


def coo_to_csr(
    data: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    shape: tuple[int, int],
    model: Model,
) -> scipy.sparse.csr_array:
    """
    Build a CSR store from COO triplets in the model's index dtype, grouping
    the triplets by row in their given order, duplicates kept.
    """
    dtype = index_dtype(len(data), shape, model)
    indices = cols.astype(dtype, copy=False)
    if (rows[1:] < rows[:-1]).any():
        order, indptr = _grouped(rows, shape[0])
        data, indices = data[order], indices[order]
    else:
        indptr = indptr_from_counts(np.bincount(rows, minlength=shape[0]), dtype)
    csr_arrays = (data, indices, indptr.astype(dtype, copy=False))
    return scipy.sparse.csr_array(csr_arrays, shape=shape)


def _grouped(keys: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """
    The stable order grouping ``keys``, each in ``range(n_groups)``, and the
    group offsets into it. Runs scipy's linear COO to CSR conversion on the
    key positions as columns, which are unique and so come out in their
    given order.
    """
    positions = np.arange(len(keys))
    coo = scipy.sparse.coo_array(
        (positions, (keys, positions)), shape=(n_groups, len(keys))
    )
    by_key = coo.tocsr()
    return by_key.indices, by_key.indptr


def _interleaved(
    csrs: list[scipy.sparse.csr_array], shape: tuple[int, int], model: Model
) -> scipy.sparse.csr_array:
    """Concatenate the terms of each row across ``csrs``, in order."""
    counts = [np.diff(c.indptr) for c in csrs]
    n_rows = shape[0]
    nnz = sum(c.nnz for c in csrs)
    dtype = index_dtype(nnz, shape, model)
    if n_rows and all((k == k[0]).all() for k in counts):
        data = np.hstack([c.data.reshape(n_rows, -1) for c in csrs]).reshape(-1)
        blocks = [c.indices.reshape(n_rows, -1) for c in csrs]
        indices = np.hstack(blocks).astype(dtype, copy=False).reshape(-1)
        indptr = np.arange(n_rows + 1, dtype=dtype) * (nnz // n_rows)
        return scipy.sparse.csr_array((data, indices, indptr), shape=shape)
    indptr = functools.reduce(np.add, (c.indptr.astype(np.int64) for c in csrs))
    data = np.empty(nnz)
    indices = np.empty(nnz, dtype=dtype)
    filled = indptr[:-1]
    for c, k in zip(csrs, counts):
        positions = np.repeat(filled - c.indptr[:-1], k) + np.arange(c.nnz)
        data[positions] = c.data
        indices[positions] = c.indices
        filled = filled + k
    return scipy.sparse.csr_array((data, indices, indptr.astype(dtype)), shape=shape)


def canonical(
    csr: scipy.sparse.csr_array, owned: bool = False
) -> scipy.sparse.csr_array:
    """
    ``csr`` with duplicate variables summed and terms label-ordered, explicit
    zeros kept. Returns ``csr`` itself if it is canonical already. Otherwise
    a store ``owned`` by the caller, i.e. not shared and writable, is
    canonicalized in place, any other is left untouched for a new store.
    Where a per-row sort would cost more, the terms are ordered by a linear
    double transpose.
    """
    if _is_sorted(csr, strict=True):
        return csr
    widest = int(np.diff(csr.indptr).max(initial=0))
    if csr.nnz * np.log2(max(widest, 2)) > 16 * csr.nnz + 2 * csr.shape[1]:
        csr = csr.tocsc().tocsr()
    elif not owned:
        csr = csr.copy()
    csr.sum_duplicates()
    return csr


def _label_ordered(csr: scipy.sparse.csr_array) -> scipy.sparse.csr_array:
    """
    ``csr`` with each row's terms stably sorted by label, a repeated variable
    kept per stored term in stored order, as :meth:`CSRStore.cell`
    lists them. Returns ``csr`` itself if it is label-ordered already.
    """
    if _is_sorted(csr, strict=False):
        return csr
    rows = repeat_per_row(np.arange(csr.shape[0], dtype=np.int64), csr.indptr)
    order = np.argsort(rows * csr.shape[1] + csr.indices, kind="stable")
    arrays = (csr.data[order], csr.indices[order], csr.indptr)
    return scipy.sparse.csr_array(arrays, shape=csr.shape)


def _is_sorted(csr: scipy.sparse.csr_array, strict: bool) -> bool:
    """Whether every row holds increasing (``strict``) or non-decreasing labels."""
    if csr.nnz < 2:
        return True
    compare = np.greater if strict else np.greater_equal
    increasing = compare(csr.indices[1:], csr.indices[:-1])
    starts = csr.indptr[1:-1]
    increasing[starts[(starts > 0) & (starts < csr.nnz)] - 1] = True
    return bool(increasing.all())


def csr_nterm(csr: scipy.sparse.csr_array) -> int:
    """Widest CSR row, floored at one term."""
    return max(int(np.diff(csr.indptr).max(initial=0)), 1)


def csr_to_term_arrays(
    csr: scipy.sparse.csr_array,
    nterm: int,
    label_dtype: Any,
    n_rows: int | None = None,
    row_positions: np.ndarray | None = None,
    coeff_dtype: Any = float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expand CSR rows into padded ``(n_rows, nterm)`` term arrays.

    Returns variable labels (absent terms filled with ``-1``) and coefficients
    (absent terms filled with NaN). ``row_positions`` places CSR row ``i`` at
    output row ``row_positions[i]`` of an ``n_rows``-row output, for a CSR that
    holds only the active rows of a larger grid.
    """
    n_rows = csr.shape[0] if n_rows is None else n_rows
    vars_ = np.full((n_rows, nterm), -1, dtype=label_dtype)
    coeffs = np.full((n_rows, nterm), np.nan, dtype=coeff_dtype)
    if csr.nnz:
        positions = np.arange(csr.shape[0]) if row_positions is None else row_positions
        rows = repeat_per_row(positions, csr.indptr)
        cols = np.arange(csr.nnz) - repeat_per_row(csr.indptr[:-1], csr.indptr)
        vars_[rows, cols] = csr.indices
        coeffs[rows, cols] = csr.data
    return vars_, coeffs


def _conversion_notice(message: str, model: Model) -> None:
    """
    Emit ``message`` as a :class:`~linopy.constants.PerformanceWarning` if
    ``options["warn_on_densify"]`` is set, or left at its default ``None``
    and ``model`` is sparse. Only implicit fallbacks emit it; an explicit
    conversion, e.g. :meth:`linopy.constraints.Constraint.to_dense`, does not.
    """
    enabled = options["warn_on_densify"]
    if model.sparse if enabled is None else enabled:
        warn_outside_linopy(message, PerformanceWarning)


def _densify_notice(reason: str, model: Model) -> None:
    """The conversion notice naming why a sparse (CSR) backing is dropped."""
    _conversion_notice(f"Sparse (CSR) backing densified: {reason}.", model)


_QUIET_ACCESSORS = frozenset(
    {"_dense_store", "_fallback", "_dataset", "_to_dataset", "to_dataset"}
    | {"data", "coeffs", "vars"}
    | {"<listcomp>", "<dictcomp>", "<setcomp>", "<genexpr>"}
)


def _quiet_densify_notice() -> None:
    """
    The densify notice for a conversion linopy makes without one, e.g.
    reading ``.data``, if ``options["warn_on_quiet_densify"]`` is set. It
    names the linopy function that densifies, or ``outside linopy`` for a
    read from user code.
    """
    if not options["warn_on_quiet_densify"]:
        return
    frame = sys._getframe(1)
    inside = frame.f_code.co_filename.startswith(_LINOPY_ROOT)
    while inside and frame.f_code.co_name in _QUIET_ACCESSORS and frame.f_back:
        frame = frame.f_back
        inside = frame.f_code.co_filename.startswith(_LINOPY_ROOT)
    site = (
        f"{frame.f_globals['__name__']}.{frame.f_code.co_qualname}"
        if inside
        else "outside linopy"
    )
    warn_outside_linopy(
        f"Sparse (CSR) backing densified quietly: {site}.", PerformanceWarning
    )


def _sparsify_notice(reason: str, model: Model) -> None:
    """The conversion notice naming why a dense backing is converted to sparse."""
    _conversion_notice(f"Dense backing sparsified: {reason}.", model)


def _readonly(values: np.ndarray, copy: bool = True) -> np.ndarray:
    """
    ``values`` as a read-only array; if it is writable, a read-only copy, or
    without ``copy`` a read-only view sharing its memory.
    """
    if not values.flags.writeable:
        return values
    values = values.copy() if copy else values.view()
    values.setflags(write=False)
    return values


def _aux_coords(ds: Dataset | DataArray, dims: set[str]) -> AuxCoords:
    """Scalar and one-dimensional auxiliary coordinates of ``ds`` lying on ``dims``."""
    aux: AuxCoords = {}
    for n, c in ds.coords.items():
        if n in ds.xindexes:
            continue
        if c.ndim == 0:
            aux[str(n)] = ((), c.to_numpy())
        elif c.ndim == 1 and str(c.dims[0]) in dims:
            aux[str(n)] = (str(c.dims[0]), c.to_numpy())
    return aux


def _member_rows(
    grid: Grid, scatter_codes: dict[str, np.ndarray], n_members: int
) -> np.ndarray:
    """Row offset in ``grid`` of each member, from its per-dim group codes."""
    stride = grid.strides
    member_rows = np.zeros(n_members, dtype=np.int64)
    for d, codes in scatter_codes.items():
        member_rows += codes * stride[d]
    return member_rows


def _cell_rows(
    grid: Grid, member_rows: np.ndarray, member_dim: str, dims: Iterable[str]
) -> np.ndarray:
    """
    Grid row of every cell over ``dims`` in C order, ``member_dim`` landing on
    ``member_rows`` and every other dim mapping one-to-one onto ``grid``.
    """
    stride = grid.strides
    return _outer_sum(
        [
            member_rows
            if d == member_dim
            else np.arange(len(grid.indexes[d])) * stride[d]
            for d in dims
        ]
    )


def _positions(index: pd.Index, labels: pd.Index) -> np.ndarray:
    """The position of each of ``labels`` in ``index``, by position where both are equal."""
    if index.equals(labels):
        return np.arange(len(labels))
    return index.get_indexer(labels)


def _outer_sum(axis_positions: list[np.ndarray]) -> np.ndarray:
    """Outer sum of per-axis offsets, flattened in C order."""
    cells = np.zeros((), dtype=np.int64)
    for pos in axis_positions:
        cells = cells[..., None] + pos
    return cells.reshape(-1)
