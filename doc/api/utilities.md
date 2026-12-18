# Utilities

`options` holds these keys:

- `display_max_rows`, `display_max_terms`: size of the printed repr.
- `warn_on_densify`: the conversion notice, a `PerformanceWarning` when
    a sparse (CSR) backing is converted to dense or a dense operand is
    converted to sparse for a merge with a sparse one. `None` (default)
    warns in a sparse model, `True` always warns, `False` never warns.
    Only implicit conversions warn; `Constraint.to_dense()`,
    `Constraint.to_sparse()` and reading `.data`, `.coeffs` or `.vars`
    never do. A pydata/sparse `@` operand that
    has to be densified warns under `None` in a dense model too; only
    `False` silences it. See [Dense and sparse models](../user-guide/sparse-models.ipynb).
- `warn_on_quiet_densify`: `True` emits the `PerformanceWarning`
    `Sparse (CSR) backing densified quietly: <site>` wherever linopy
    densifies a sparse backing without the conversion notice, e.g. in
    `coefficientrange` or a read of `.data`, `.coeffs` or `.vars`. `<site>`
    names the linopy function, or `outside linopy` for a read from your code.
    `False` (default) never warns. Meant for finding densify paths when
    working on performance.
- `warn_on_absorbed_terms`: `True` emits an `AbsorbedTermsWarning` wherever
    an absent operand drops the present terms of another, naming the
    slots. `False` (default) never warns. A merge with
    `fill_value=linopy.ABSENT` is not checked. Meant for
    [upgrading to linopy 1.0](../user-guide/migrating-to-v1.md).

::: linopy.align
    options:
      heading_level: 2

::: linopy.options
    options:
      heading_level: 2

::: linopy.ABSENT
    options:
      heading_level: 2

::: linopy.from_long
    options:
      heading_level: 2

::: linopy.Relation
    options:
      heading_level: 2
      members: false

::: linopy.Relation.group_of
    options:
      heading_level: 2

::: linopy.Relation.members
    options:
      heading_level: 2

::: linopy.Relation.groups
    options:
      heading_level: 2
