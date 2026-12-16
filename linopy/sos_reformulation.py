"""
SOS constraint reformulation using Big-M method.

Converts SOS1/SOS2 constraints to binary + linear constraints for solvers
that don't support them natively.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import xarray as xr

from linopy.constants import SOS_BIG_M_ATTR, SOS_DIM_ATTR, SOS_TYPE_ATTR

if TYPE_CHECKING:
    from xarray import DataArray

    from linopy.model import Model
    from linopy.variables import Variable

logger = logging.getLogger(__name__)


@dataclass
class SOSReformulationResult:
    """Tracks what was added/changed during SOS reformulation for undo."""

    reformulated: list[str] = field(default_factory=list)
    added_variables: list[str] = field(default_factory=list)
    added_constraints: list[str] = field(default_factory=list)
    saved_attrs: dict[str, dict] = field(default_factory=dict)


def compute_big_m_values(var: Variable) -> DataArray:
    """
    Compute Big-M values from variable bounds and custom big_m attribute.

    Uses the tighter of variable upper bound and custom big_m to ensure
    the best possible LP relaxation.

    Parameters
    ----------
    var : Variable
        Variable with bounds (and optionally big_m_upper attr).

    Returns
    -------
    DataArray
        M_upper for reformulation constraints: x <= M_upper * y

    Raises
    ------
    ValueError
        If variable has negative lower bounds or infinite upper bounds.
    """
    # SOS reformulation requires non-negative variables
    if (var.lower < 0).any():
        raise ValueError(
            f"Variable '{var.name}' has negative lower bounds. "
            "SOS reformulation requires non-negative variables (lower >= 0)."
        )

    big_m_upper = var.attrs.get(SOS_BIG_M_ATTR)
    M_upper = var.upper

    if big_m_upper is not None:
        M_upper = M_upper.clip(max=big_m_upper)  # type: ignore[arg-type]

    # Validate finiteness
    if np.isinf(M_upper).any():
        raise ValueError(
            f"Variable '{var.name}' has infinite upper bounds. "
            "Set finite bounds or specify big_m in add_sos_constraints()."
        )

    return M_upper


def reformulate_sos1(
    model: Model, var: Variable, prefix: str, M: DataArray | None = None
) -> tuple[list[str], list[str]]:
    """
    Reformulate SOS1 constraint as binary + linear constraints.

    For each x[i] with upper bound M[i]:
    - Add binary indicator y[i]
    - x[i] <= M[i] * y[i]
    - sum(y) <= 1

    Parameters
    ----------
    model : Model
        Model to add reformulation constraints to.
    var : Variable
        Variable with SOS1 constraint (must have non-negative lower bounds).
    prefix : str
        Prefix for naming auxiliary variables and constraints.
    M : DataArray, optional
        Precomputed Big-M values. Computed from variable bounds if not provided.

    Returns
    -------
    tuple[list[str], list[str]]
        Names of added variables and constraints.
    """
    if M is None:
        M = compute_big_m_values(var)
    sos_dim = str(var.attrs[SOS_DIM_ATTR])
    name = var.name

    y_name = f"{prefix}{name}_y"
    upper_name = f"{prefix}{name}_upper"
    card_name = f"{prefix}{name}_card"

    coords = [var.indexes[d] for d in var.dims]
    y = model.add_variables(coords=coords, name=y_name, binary=True)

    model.add_constraints(var <= M * y, name=upper_name)
    model.add_constraints(y.sum(dim=sos_dim) <= 1, name=card_name)

    return [y_name], [upper_name, card_name]


def _previous_member(active: DataArray, sos_dim: str) -> DataArray:
    """
    Position along ``sos_dim`` of the nearest active slot before each slot.

    ``-1`` where no active slot comes before. A masked slot is not a member of
    its set, so the active slots on either side of it are neighbours, as in
    the solvers' native ``addSOS``.
    """
    axis = active.get_axis_num(sos_dim)
    shape = [1] * active.ndim
    shape[axis] = -1
    position = np.arange(active.sizes[sos_dim]).reshape(shape)
    seen = np.maximum.accumulate(np.where(active.values, position, -1), axis=axis)
    before = np.concatenate(
        [np.full_like(seen.take([0], axis=axis), -1), np.delete(seen, -1, axis=axis)],
        axis=axis,
    )
    return active.copy(data=before)


def reformulate_sos2(
    model: Model, var: Variable, prefix: str, M: DataArray | None = None
) -> tuple[list[str], list[str]]:
    """
    Reformulate SOS2 constraint as binary + linear constraints.

    For the active (unmasked) members x[0..m-1] of each set, in order, with
    upper bounds M[i]:
    - Add m-1 binary segment indicators z[i], one per pair of neighbours
    - x[i] <= M[i] * (z[i-1] + z[i]), without the missing z at either end
    - sum(z) <= 1

    A masked slot is not a member, so its two neighbours are adjacent, as in
    the solvers' native SOS2. A set with one active member is unconstrained.

    Parameters
    ----------
    model : Model
        Model to add reformulation constraints to.
    var : Variable
        Variable with SOS2 constraint (must have non-negative lower bounds).
    prefix : str
        Prefix for naming auxiliary variables and constraints.
    M : DataArray, optional
        Precomputed Big-M values. Computed from variable bounds if not provided.

    Returns
    -------
    tuple[list[str], list[str]]
        Names of added variables and constraints.

    Notes
    -----
    ``z`` is indexed by the first ``n-1`` labels of ``sos_dim``: ``z`` at a
    label is the segment from the member there to the next active member.
    """
    sos_dim = str(var.attrs[SOS_DIM_ATTR])
    name = var.name
    n = var.sizes[sos_dim]

    if n <= 1:
        return [], []

    if M is None:
        M = compute_big_m_values(var)

    z_name = f"{prefix}{name}_z"
    upper_name = f"{prefix}{name}_upper"
    card_name = f"{prefix}{name}_card"

    active = var.labels != -1
    position = xr.DataArray(np.arange(n), coords={sos_dim: var.indexes[sos_dim]})
    last = position.where(active).max(sos_dim)
    has_next = active & (position < last)

    z_coords = [
        pd.Index(var.indexes[sos_dim][:-1], name=sos_dim)
        if d == sos_dim
        else var.indexes[d]
        for d in var.dims
    ]
    z = model.add_variables(
        coords=z_coords,
        name=z_name,
        binary=True,
        mask=has_next.isel({sos_dim: slice(None, -1)}),
    )
    z_after = z.reindex({sos_dim: var.indexes[sos_dim]})

    before = _previous_member(active, sos_dim)
    picks = {d: xr.Variable((d,), np.arange(var.sizes[d])) for d in var.dims}
    picks[sos_dim] = before.clip(min=0).variable
    z_before = z_after.isel(picks).assign_coords(var.labels.coords).where(before >= 0)

    model.add_constraints(
        var <= M * (z_before.fillna(0) + z_after.fillna(0)),
        name=upper_name,
        mask=active & (active.sum(sos_dim) >= 2),
    )
    card = z.sum(dim=sos_dim)
    model.add_constraints(card <= 1, name=card_name, mask=card.has_terms)

    return [z_name], [upper_name, card_name]


def reformulate_sos_constraints(
    model: Model, prefix: str = "_sos_reform_"
) -> SOSReformulationResult:
    """
    Reformulate SOS constraints as binary + linear constraints.

    This converts SOS1 and SOS2 constraints into equivalent binary variable
    formulations using the Big-M method. This allows solving models with SOS
    constraints using solvers that don't support them natively (e.g., HiGHS, GLPK).

    Big-M values are determined as follows:
    1. If custom big_m was specified in add_sos_constraints(), use that
    2. Otherwise, use the variable bounds (tightest valid Big-M)

    Note: This permanently mutates the model and returns a token the caller
    owns. For a stateful, reversible API use ``model.apply_sos_reformulation()``
    / ``model.undo_sos_reformulation()``; for automatic undo around a single
    solve use ``model.solve(reformulate_sos=True)``.

    Parameters
    ----------
    model : Model
        Model containing SOS constraints to reformulate.
    prefix : str, optional
        Prefix for auxiliary variables and constraints. Default: "_sos_reform_"

    Returns
    -------
    SOSReformulationResult
        Tracks what was changed, enabling undo via ``undo_sos_reformulation``.
    """
    result = SOSReformulationResult()

    try:
        for var_name in list(model.variables.sos):
            var = model.variables[var_name]
            sos_type = var.attrs[SOS_TYPE_ATTR]
            sos_dim = var.attrs[SOS_DIM_ATTR]

            result.saved_attrs[var_name] = dict(var.attrs)
            M = compute_big_m_values(var) if var.sizes[sos_dim] > 1 else None

            if M is not None and not (M == 0).all():
                if sos_type == 1:
                    added_vars, added_cons = reformulate_sos1(model, var, prefix, M)
                elif sos_type == 2:
                    added_vars, added_cons = reformulate_sos2(model, var, prefix, M)
                else:
                    raise ValueError(
                        f"Unknown sos_type={sos_type} on variable '{var_name}'"
                    )
                result.added_variables.extend(added_vars)
                result.added_constraints.extend(added_cons)

            model.remove_sos_constraints(var)
            result.reformulated.append(var_name)
    except Exception:
        undo_sos_reformulation(model, result)
        raise

    logger.info(f"Reformulated {len(result.reformulated)} SOS constraint(s)")
    return result


def undo_sos_reformulation(model: Model, result: SOSReformulationResult) -> None:
    """
    Undo a previous SOS reformulation, restoring the model to its original state.

    Parameters
    ----------
    model : Model
        Model that was reformulated.
    result : SOSReformulationResult
        Result from ``reformulate_all_sos`` tracking what was added.
    """
    objective_value = model.objective._value

    for con_name in result.added_constraints:
        if con_name in model.constraints:
            model.remove_constraints(con_name)

    for var_name in result.added_variables:
        if var_name in model.variables:
            model.remove_variables(var_name)

    for var_name, attrs in result.saved_attrs.items():
        if var_name in model.variables:
            model.variables[var_name].attrs.update(attrs)

    model.objective._value = objective_value


@contextmanager
def sos_reformulation_context(
    model: Model,
    solver_name: str | None,
    reformulate_sos: bool | Literal["auto"],
) -> Iterator[bool]:
    """
    Apply SOS reformulation for the duration of the block, then undo.

    Yields whether the reformulation was actually applied, so callers can
    branch on it (e.g. to scope a warning suppression).
    """
    applied = model._resolve_sos_reformulation(solver_name, reformulate_sos)
    if applied:
        logger.info(f"Reformulating SOS constraints for solver {solver_name}")
        model.apply_sos_reformulation()
    try:
        yield applied
    finally:
        if applied:
            model.undo_sos_reformulation()


@contextmanager
def suppress_serialization_warning(active: bool) -> Iterator[None]:
    """Silence the SOS-active-on-serialize UserWarning when ``active`` is True."""
    if not active:
        yield
        return
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Serializing a model with an active SOS reformulation",
            category=UserWarning,
        )
        yield
