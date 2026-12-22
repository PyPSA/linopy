# Upgrading to linopy 1.0

!!! note

    linopy 1.0 removes the legacy arithmetic semantics. The strict "v1" convention is the only behaviour and there is no opt-out. This guide tells you *what* changes and how to fix it.

## Why the convention changed

Legacy linopy silently guessed in three situations where a guess can quietly
change a model:

- a `NaN` in user-supplied data was filled — with a value that differed by
    operator (`0` for `+`/`*`, `1` for `/`);
- a coordinate mismatch on a shared dimension was resolved by position or an
    inner join, which can drop terms and constraints without notice;
- an absent (masked, reindexed, or shifted-in) variable was treated as a
    variable fixed to zero.

The convention now replaces every silent guess with an explicit rule: it aligns
strictly by label and *raises* where legacy would have guessed, so a wrong model
surfaces as an error at build time instead of a wrong number at solve time. The
per-case bug catalogue is in [issue \#714](https://github.com/PyPSA/linopy/issues/714).

linopy 1.0 removed legacy directly, without a release that made v1 the default.
Setting `linopy.options["semantics"]` is a deprecated no-op: `"v1"` emits a
`FutureWarning`, any other value raises, and setting it is removed in 1.1.
Reading it returns `"v1"` without a warning, so a library that checks it to
support both 0.10 and 1.x keeps working.
[`linopy.LinopySemanticsWarning`][linopy.config.LinopySemanticsWarning] is no longer emitted.

## Who this affects

- **Downstream library maintainers** (PyPSA, PyPSA-Eur, Calliope, …) carry most
    of the work: fix the raises and release.
- **Direct linopy users** do the same for their own call sites.
- **End users of a downstream library** never touch linopy directly; an error
    from linopy after the upgrade is an upstream item for your maintainer.

## How to upgrade

1.  **Run your test suite** on linopy 1.0. Every difference from legacy either
    raises or changes a result as described in the table below. To list every
    affected line in one pass before you upgrade, see
    [Listing affected lines on linopy 0.10](#listing-affected-lines-on-linopy-010).
2.  **Find silently dropped terms.** Absence that propagates changes a result
    without raising. Set `linopy.options["warn_on_absorbed_terms"] = True`
    while you build your model: every operation where an absent operand drops
    the present terms of another emits a `linopy.AbsorbedTermsWarning` that
    names the line and the slots. To stop at the first one, turn it into an
    error with
    `warnings.filterwarnings("error", category=linopy.AbsorbedTermsWarning)`.
3.  **Fix each site** using the table.
4.  **Drop** any `linopy.options["semantics"] = "v1"` line.

## Listing affected lines on linopy 0.10

On linopy 1.0 a build stops at the first raise. linopy 0.10 still runs the
legacy semantics by default and emits a `LinopySemanticsWarning` wherever
legacy and v1 differ. The warning points at the first line outside linopy, so
one build on 0.10 lists every line to fix. Run your model build inside this
snippet:

```python
import os
import warnings
from collections import Counter

import linopy

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", linopy.LinopySemanticsWarning)
    m = build_model()  # your model-building code

sites = Counter()
for w in caught:
    if issubclass(w.category, linopy.LinopySemanticsWarning):
        lines = str(w.message).splitlines()
        dim = next((s.strip() for s in lines if s.strip().startswith("Dim:")), "")
        sites[os.path.relpath(w.filename), w.lineno, lines[0], dim] += 1

for (filename, lineno, message, dim), n in sites.most_common():
    print(f"{n:>4}x {filename}:{lineno}  {message}")
    if dim:
        print(f"        {dim}")
```

For a `build_model` that adds `x + y <= 10` three times in a loop, with
`x` on `time` 0, 1, 2 and `y` on `time` 1, 2, 3, it prints:

```text
   3x model.py:11  Coordinate mismatch in merge along dim '_term' silently aligned by legacy (positional when sizes match, otherwise outer join by label). Under v1 this raises ValueError.
        Dim:       'time': left=[0, 1, 2], right=[1, 2, 3]
```

Fix each listed line with the table below and run the snippet again until it
prints nothing. Here, `x.add(y, join="inner")` keeps the shared labels 1 and
2, and `x + y.assign_coords(time=x.indexes["time"])` keeps the legacy
positional pairing. A line inside a downstream library is an item for its
maintainer.

## What changes, and how to fix it

Every row is a legacy guess that is now an explicit rule.

| Situation                                                                                                                                                                                                                                                                    | Now                                                                                                                                                                                                                                                                                                                                                                                                                          | Fix                                                                                                                                                                                                                                                 |
|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `NaN` in a user-supplied constant                                                                                                                                                                                                                                            | Raises (linopy will not guess a fill); NaN in a variable bound raises too.                                                                                                                                                                                                                                                                                                                                                   | `.fillna(value)` for a data error; `mask=` / `.where(cond)` / `.reindex(...)` on the *variable* for intended absence.                                                                                                                               |
| Shared dimension with a **different label set**                                                                                                                                                                                                                              | Raises instead of an inner/positional join.                                                                                                                                                                                                                                                                                                                                                                                  | `.sel` / `.reindex` to a common index, `.assign_coords` to relabel, or an explicit `join=` on `.add` / `.sub` / `.mul` / `.div` / `.le` / `.ge` / `.eq`.                                                                                            |
| Shared dimension with the **same labels in a different order**                                                                                                                                                                                                               | Raises (`join="exact"` — no silent reindex).                                                                                                                                                                                                                                                                                                                                                                                 | `.sortby(dim)` / `.reindex` one side to match, or a reindexing `join=` (`"outer"` / `"inner"` / `"left"` / `"right"`).                                                                                                                              |
| A reindexing `join=` that **creates labels** neither operand had                                                                                                                                                                                                             | The join still returns the union of the coordinates; the created rows are filled per side — the linopy operand contributes the zero expression, the constant operand `fill_value=` (0 by default). A missing divisor now zeroes that row instead of leaving the term unscaled, and a missing numerator no longer comes out as `1 / divisor`.                                                                                 | Pass `fill_value=` on `.add` / `.sub` / `.mul` / `.div` to choose the value, e.g. `.div(other, join="outer", fill_value=1)` to keep the term unscaled, or `fill_value=linopy.ABSENT` to keep the created rows absent so the constraint drops there. |
| An **unlabeled** operand (numpy array, list, polars `Series`)                                                                                                                                                                                                                | Pairs with the linopy operand's dimensions by *size*; an ambiguous match (a square array, or two dimensions of equal length) or no size match raises rather than guessing.                                                                                                                                                                                                                                                   | Wrap it in a `DataArray` / `Series` / `DataFrame` with named dimensions so it aligns by label.                                                                                                                                                      |
| A **masked / absent** variable in arithmetic                                                                                                                                                                                                                                 | Absence propagates (the slot stays absent) instead of counting as `0`.                                                                                                                                                                                                                                                                                                                                                       | Decide the intent: `.fillna(0)` to keep the old "treat as zero", or leave it to propagate and drop the term.                                                                                                                                        |
| A constraint row **without a nonzero term**, e.g. a `sum` over terms that are all absent                                                                                                                                                                                     | Stays in the model as `0 >= rhs` and reaches the solver, where 0.x dropped it. A row that cannot hold makes the model infeasible.                                                                                                                                                                                                                                                                                            | Mask the row, e.g. `add_constraints(lhs >= rhs, mask=lhs.has_terms)`, or fix the data.                                                                                                                                                              |
| **Conflicting auxiliary coordinates** on a shared dim — including a leftover *scalar* coord from positional indexing (`x.isel(time=0)` keeps `time` as a scalar coord, so a cyclic/boundary constraint like `x.isel(time=0) == x.isel(time=-1)` sees `time` = first vs last) | Raises instead of silently dropping one.                                                                                                                                                                                                                                                                                                                                                                                     | `.drop_vars(name)` / `.assign_coords(name=...)`; for a leftover index coord, drop it at the source with `.isel(..., drop=True)` / `.sel(..., drop=True)`.                                                                                           |
| A **dimension** of one operand named like an **auxiliary coordinate** of the other (e.g. a per-`week` `peak` against a `day`-indexed `x` carrying `week` on `day`)                                                                                                           | Raises instead of broadcasting over both and replacing the coordinate (no implicit projection). A scalar coordinate, e.g. left by `isel`, still broadcasts; an auxiliary coordinate on a dimension that `@` contracts is no clash.                                                                                                                                                                                           | Map through the coordinate, `x <= peak.sel(week=x.coords["week"])`, or drop it to broadcast, `x.drop_vars("week") <= peak`.                                                                                                                         |
| A first-class `pd.MultiIndex` **dimension** — and a per-*level* input onto it (e.g. per-`period` bounds onto a `(period, timestep)` `snapshot`)                                                                                                                              | Rejected; linopy uses a flat dimension with the levels as aux coords, and a per-level input must be mapped onto the flat dimension explicitly (no implicit projection). Affects PyPSA multi-investment models. Netcdf files written with such a dimension by linopy \< 1.0 are refused by [`read_netcdf()`][linopy.io.read_netcdf]; rebuild the model and save it again (see [Saved models (netcdf)](#saved-models-netcdf)). | `.reset_index(dim)` to flatten, then map the per-level input through its level aux coord: `w.sel(period=x.coords["period"])`.                                                                                                                       |
| A multi-key `groupby(...).sum()` result                                                                                                                                                                                                                                      | A flat `group` dimension with the keys as aux coords (not a stacked `group` MultiIndex).                                                                                                                                                                                                                                                                                                                                     | Select on the key aux coords; convert an existing result with `.reset_index("group")`.                                                                                                                                                              |
| A `groupby` grouper (`Series` / `DataArray` / `DataFrame` / coord name) with a differing label set or order                                                                                                                                                                  | Raises — the grouper aligns to the grouped dimension by label, never by position.                                                                                                                                                                                                                                                                                                                                            | `.sortby` / `.reindex` the grouper to the dimension's labels.                                                                                                                                                                                       |
| `Model()` without `sparse=`                                                                                                                                                                                                                                                  | Builds a sparse model. `.data` / `.coeffs` / `.vars` return dense copies, so writing into them changes nothing; `nterm` is at least 1; coefficients are float64; `chunk=` raises.                                                                                                                                                                                                                                            | Change an expression with its methods or setters, e.g. `expr.coeffs = ...`; test for terms with `has_terms`; pass `Model(sparse=False)` for `chunk=` or the dense layout.                                                                           |

The full, normative rule list lives in the
[arithmetic convention](design/convention.md).

## Saved models (netcdf)

The netcdf file layout changed: dense and sparse stores now share one layout.
[`read_netcdf()`][linopy.io.read_netcdf] refuses files written by linopy \< 1.0 and raises a
`ValueError`. Rebuild the model with linopy 1.0 and save it again with
[`to_netcdf()`][linopy.model.Model.to_netcdf].
