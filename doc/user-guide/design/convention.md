# The arithmetic convention

The strict arithmetic convention for linopy. Goals: [The arithmetic convention — design goals](goals.md). The bugs it fixes are catalogued in [\#714](https://github.com/PyPSA/linopy/issues/714).

An object-scope statement, then thirteen sections in three groups: absence
(§1–§7), coordinate alignment (§8–§11), then constraints and reductions
(§12–§13).

## Object scope

The convention governs every operation a linopy object takes part in,
whatever the other operand is — a DataArray, a pandas Series or DataFrame, a
numpy array, a list, or a scalar. A non-linopy operand is converted to a
labelled array (`as_dataarray` in `linopy.alignment`) and from there behaves
exactly like the constant-only expression holding the same values and
coordinates: `x + arr` builds what `x + arr_expr` builds, for every operator
and in either operand position. No rule below depends on what type an
operand arrived as. How an operand *gets* its labels — its own coordinates,
or pairing by size when it has none — is the alignment group's first rule.

(The lone exception is type-decided: an expression is never a valid divisor,
so `x / arr` works where `x / arr_expr` raises `TypeError`.)

## Absence

Absence — a labelled slot the model does not cover — is the richer half of the
convention. The sections below say what it is (§1–§3), how it arises (§4–§5),
and how it flows through arithmetic and is resolved (§6–§7).

### §1. Absence is a first-class state

A *slot* — one labelled position — is either present or *absent*. An absent
slot is one the model does not cover. Absence is a state in its own right,
never a stand-in for a number: an absent variable is not a variable fixed to
zero ([\#712](https://github.com/PyPSA/linopy/issues/712)).

### §2. Encoding absence

The *marker* is how an absent slot is stored: `NaN` in floating-point fields
(`coeffs`, `const`, numeric constants), and `-1` in integer label fields (a
variable's `labels`, an expression's `vars`, which cannot hold a NaN). The two
encodings are one concept — an absent slot, whatever the dtype.

Within a single slot, the markers move together: `const.isnull()` at a slot
implies *every* term at that slot has `coeffs = NaN` and `vars = -1`. Operators
that introduce absence at a slot also absorb any live terms there, so the
storage never carries a half-absent row. A term at a *present* slot may still
carry `vars = -1` after `fillna(value)` revives the slot — that's a *dead
term*, inert at the solver layer, and only meaningful as storage book-keeping.

This describes the dense view. A sparse (CSR) store has no per-slot term
padding: it holds an absent cell as a `NaN` `const` with no terms, and the
dense view materialises `coeffs = NaN` and `vars = -1` for it.

### §3. Testing absence

`isnull()` is the one predicate for absence. It reads the marker — `NaN` or
`-1`, whichever the field uses — and reports absence slot by slot. Every rule
that speaks of an "absent slot" means exactly what `isnull()` reports; the
caller never inspects the raw marker.

### §4. Creating absence

Absence enters a model only through named operations: `mask=` at construction
marks slots absent up front; `.where(cond)` masks slots in place, keeping
shape; `.reindex()`, `.reindex_like()`, `.shift()`, and `.unstack()`
restructure a coordinate and leave the new positions absent. Operations that
merely move or select existing data — `.roll()`, `.sel()`, `.isel()` — never
introduce it.

### §5. User-supplied NaN raises

A NaN in a user-supplied constant, or in a variable bound, raises `ValueError`. linopy trusts NaN only
from its own structural operations (§4), which genuinely mark absence. A NaN in
user data is ambiguous — a deliberate "absent", or a data error — so linopy
refuses to guess and asks the caller to resolve it with `fillna()`. This
replaces today's silent per-operator fills, which guessed a different value for
every operator ([\#713](https://github.com/PyPSA/linopy/issues/713)). To mark slots absent, use the mechanisms of §4 — a
bare NaN in a constant is not one of them.

The alternative — reading user NaN as "absent" instead of raising — was
discussed in [\#627](https://github.com/PyPSA/linopy/issues/627) and closed: ambiguous overload of a numeric value
defeats goal \#1, since a data-error NaN is silently re-labelled as
intentional absence.

### §6. Absence propagates through every operator

Every operator carries absence through unchanged: a slot absent in any operand
is absent in the result. `shifted * 3` is absent; `shifted + 5` is absent;
`x + shifted` is absent wherever `shifted` is — even though `x` itself is fine
there.

linopy never fills an absent slot on the user's behalf, because the right fill
depends on intent it cannot see: 0 for a sum, 1 for a product, or "leave this
out" entirely. Because every operator propagates the same way, the algebraic
laws of §10 carry over to absent slots untouched — absence absorbs, so every
grouping of an expression agrees. And `shifted * 3` staying absent, rather than
collapsing to `0`, is what preserves the absent-vs-zero distinction of §1.

### §7. Resolving absence

Because §6 never fills, turning an absent slot into a value is the caller's
explicit act, never linopy's. `fillna(value)` fills an expression's absent
slots; `.fillna(...)` fills a constant before it enters the arithmetic;
`fill_value=` on a named method fills the positions that method's join
creates (§10). Filling at the call site documents the intent:
`x + y.shift(time=1).fillna(0)` says "treat the missing earlier step as zero"
exactly where it matters.

## Coordinate alignment

linopy's operands are xarray objects, so the convention starts from xarray's
alignment model (goal 4): coordinates align by *label*, never by position;
non-shared dimensions broadcast; a mismatch on a shared dimension is resolved
by an explicit *join*.

Operands that carry coordinates — a DataArray, a pandas Series or DataFrame —
align by them, under the rules below. *Unlabeled* operands — numpy arrays,
lists, polars Series — carry no labels to align by, so they pair with the
linopy operand's dimensions by size: each axis adopts the dimension (and the
coordinates) whose length matches, and the rules below apply from there. The
pairing must be determined by the sizes alone. A length-4 array meeting a
variable with dims `(a: 4, time: 5)` pairs with `a`; meeting a variable with
dims `(a: 4, b: 4)` it could pair with either, so the operation raises — as
it does when no dimension matches. The same goes for a 4×4 array against
`(a: 4, b: 4)`: sizes cannot tell `(a, b)` from `(b, a)`. To name the
dimensions, wrap the array in a DataArray.

A scalar broadcasts over every dimension and so needs no pairing. A 0-d
array is treated as a scalar; a Python `list` is read as a numpy array
(it carries values, not labels). Implemented in `linopy.alignment`
([\#736](https://github.com/PyPSA/linopy/issues/736)).

### §8. Shared dimensions must carry identical labels

If two operands share a dimension, their coordinate labels must be *identical* —
the same labels in the same order — or the operator raises `ValueError`. This is
xarray's `arithmetic_join="exact"`. Both a difference in the label *set* and a
pure *reorder* (the same labels in a different order) raise; linopy never
silently reindexes one operand to the other. Either is resolved explicitly (§10).

The rule is identical for every operator, so the operator-alignment split
([\#708](https://github.com/PyPSA/linopy/issues/708)) — `*` aligning by label while `+`, `-`, `/` go by position —
disappears.

§8 governs *arithmetic between operands*. Conforming a single input to a target
the caller has already fixed — a variable's bounds or `mask=` against its
declared `coords`, `.reindex()` against an index — is not an operator and still
reindexes a reordered-but-matching input by label.

### §9. Non-shared dimensions broadcast freely

A dimension present in only one operand broadcasts over the other, with no
restriction — for both expressions and constants. Only *shared* dimensions are
subject to §8.

### §10. Mismatches resolve via an explicit join

When coordinates genuinely differ, §8 raises — and the caller says how to
resolve it. Several primitives bring operands into agreement:

- `.sel()` / `.isel()` cut operands down to a shared subset — often the
    clearest fix.
- The named methods — `.add` `.sub` `.mul` `.div` `.le` `.ge` `.eq` — take a
    `join=` argument: `exact`, `inner`, `outer`, `left`, `right`, or `override`.
    The default (calling the operator, or `join=None`) is `exact`, so passing
    `join="exact"` is the explicit spelling of the default, not a stricter
    mode. `override` is the old positional behavior — still available, but now
    opt-in and named rather than triggered by a size coincidence. It still
    requires the shared dimensions to match in size: a genuine size mismatch raises rather
    than relabelling mismatched data, so reach for a label join (`inner` /
    `outer` / `left` / `right`) when the sizes really differ.
- `.reindex()` / `.reindex_like()` conform an operand to a target index
    (extending past the original creates absent positions — §4).
- `.assign_coords()` relabels an operand outright. Unlike `join="override"`,
    which checks the shared dims match in size, this is an *unguarded* relabel:
    it renames positions whether or not they correspond, so the "made explicit"
    here is the caller's responsibility, not a safety check.
- `linopy.align()` pre-aligns several operands at once.

A pure reorder (§8) is resolved the same way: a reindexing join
(`.add(other, join="outer")` / `inner` / `left` / `right`) realigns both sides by
label, or bring one side into the other's order first — `other.sel(dim=…)`,
`other.reindex_like(self)`, or `other.sortby(dim)` on a plain-array operand.

A reindexing join (`outer`, `left`, `right`) creates positions that
neither operand held a value at. The join decides the *coordinates* — `outer`
returns the union, and every label it creates stays in the result whatever the
values work out to. What the created positions are *worth* is decided
separately. They were created by the caller's join rather than carried in by an
operand, so §6 does not govern them and they are filled, each side with its own
value.

The linopy operand contributes the zero expression there: no terms, constant 0.
The constant operand contributes `fill_value=`, which defaults to "this
operand does not apply here" — 0 for `+` and `-`, 0 for `*` (a factor that
was never given zeroes the term rather than scaling it by one), and the same
zero row for `/`. Pass the keyword to say otherwise:
`expr.div(cost, join="outer", fill_value=1)` keeps the term unscaled,
`expr.add(price, join="outer", fill_value=10)` treats an unpriced label as 10.
A numeric `fill_value=` applies to constant operands only — an *expression*
missing at a label always contributes the zero expression — and it requires an
explicit `join=`, since without one there are no created positions to fill.

The one value that is not a number is `linopy.ABSENT`: create the labels, but
leave what they create absent. It is the way to say "combine these where both
sides are defined, and still return the result on the joint index" without the
zero-fill silently rewriting the model at the labels only one side had:

    gen.add(imp, join="outer", fill_value=linopy.ABSENT)

Every position the join creates then comes out absent, whichever side was
missing there, so §6 absorbs it and §12 drops the row from a constraint. Unlike
a numeric fill it is accepted for expression operands too — including
`linopy.merge(..., join=…, fill_value=linopy.ABSENT)` — because absence is
something both kinds of operand can carry. It cannot be spelled `np.nan`
(§5 raises on a user NaN) or `None` (already "the operator's default").

Absence an operand carries in — from `mask=`, `.where()`, `.shift()`,
`.reindex()` — is untouched by the join and keeps propagating under §6. So
`x.add(y.shift(time=1), join="outer")` is absent at the shifted-in step and
filled at the labels only `y` had.

Because no operator silently drops coordinates, the associativity break
([\#711](https://github.com/PyPSA/linopy/issues/711)) cannot occur: the operation that used to drop coordinates now raises.
Every standard algebraic law — commutativity, associativity, distributivity,
the identities — holds for same-coordinate operands.

### §11. Auxiliary-coordinate conflicts raise

Auxiliary (non-dimension) coordinates are user-attached metadata: a coord
defined on some dimension but not itself a dimension, like a `B(A)` group
label on dimension `A`. linopy *validates* them (the conflict-raise rule
below) and *propagates* them through arithmetic unchanged, but never
*computes* with them — they describe the data, they don't enter the math.

When two operands carry an aux coord with the same name and values agree,
the coord propagates to the result. When only one operand carries the
coord, it propagates from that operand unchanged — asymmetric presence is
not a conflict. When the values *do* disagree (same name on both sides,
different values), the operator raises — `xarray` silently drops the
conflict, which is the [\#295](https://github.com/PyPSA/linopy/issues/295) bug. The caller resolves it explicitly with
`.drop_vars(name)` (remove the coord) or `.assign_coords(name=...)`
(relabel one side).

A common source is a *scalar* coordinate left behind by positional indexing:
`x.isel(time=0)` drops `time` as a dimension but keeps it as a scalar coord
(the first label), so a cyclic/boundary constraint like
`x.isel(time=0) == x.isel(time=-1)` conflicts on `time` (first vs last). Drop
it at the source with `.isel(..., drop=True)` / `.sel(..., drop=True)`.

**A dimension meeting an aux coord of the same name raises.** When one
operand has a *dimension* named like an aux coord of the other — a per-`week`
`peak` meeting a `day`-indexed `x` carrying `week` as an aux coord on `day` —
the coordinate could be read as a mapping from `day` to `week`, so `x <= peak`
could mean one row per day against its own week's peak. linopy does not make
that reading: aux coords never enter the math, so alignment never depends on
metadata the caller may not know is there. Nor does it broadcast, as xarray
would, over `day` × `week` while replacing `x`'s `week` labels. The operation
raises, and the caller says which one is meant:

    x <= peak.sel(week=x.coords["week"])   # map through the coord: one row per day
    (1 * x).drop_vars("week") <= peak      # broadcast: one row per (day, week)

The rule holds for every binary operation (arithmetic, comparisons,
`add_constraints`, `linopy.merge`, `@`) with variables, expressions and
constants on either side, including when the other operand also has the
coord's dimension, where both a broadcast and a projection would be guesses.
Two cases are exempt:

- `@` sums over the dimensions it contracts, and an aux coord lying solely
    on them vanishes with them, so it clashes with nothing:
    `x @ incidence`, with `incidence` on `day` × `week`, aggregates days into
    weeks.
- A *scalar* coord meeting a dimension of the same name broadcasts (§9), so
    `x.isel(time=0) <= x` bounds every step by the first. This includes a
    scalar *aux* coord: `x.isel(day=4) <= peak` bounds day 4 by the peak of
    every week, not only its own. Select the week explicitly to mean the
    latter.

**Concatenation exempts the coords it concatenates.** In a merge along a
dimension (`linopy.merge(exprs, dim=...)`), an aux coord that lies solely
along that dimension is concatenated with it, one segment per operand, so
differing values are no conflict — they are different positions, not
disagreeing labels for the same position. This is the shape `groupby` emits
(a flat `group` dim carrying the grouping keys as aux coords on it), which
makes concatenating grouped expressions the natural next step. Every other
aux coord — on a shared non-concat dimension, or scalar — is checked as
above.

**Stacked dimensions.** A stacked dim (e.g. PyPSA's `(period, timestep)`
`snapshot`) stores its *levels* as auxiliary coordinates — `period` and
`timestep` are non-dimension coords on `snapshot` — and its elements are
*level combinations* (one per position). An operand whose *dimension* names
one of those levels — a per-`period` weighting meeting a
`snapshot`-indexed expression — is a same-name conflict between a dimension
and an auxiliary coordinate, and it raises like any other conflict of this
section. There is no implicit projection. `snapshot` is a flat dimension
carrying `period` and `timestep` as auxiliary coordinates (a first-class
`pd.MultiIndex` dimension is rejected, so `expr.indexes["snapshot"]` is a
flat index, not a `MultiIndex`). Map the per-`period` input onto
`snapshot` through that coordinate, then use it in the operation:

    # w: DataArray indexed by `period`; expr: indexed by `snapshot`
    weighted = w.sel(period=expr.coords["period"]) * expr
    # one term per snapshot, weighted by its period

A `pd.Series` indexed by `period` maps the same way after
`xr.DataArray(series)`. Indexing the series itself,
`series.loc[expr.coords["period"].values]`, keeps an index named `period`,
which meets the `period` coord as a dimension and raises.

An input on a first-class `pd.MultiIndex` dimension, a constant operand or
`Model.parameters` included, is rejected with the same `reset_index` hint.

## Constraints and reductions

Two kinds of operation build on the rules above without being binary operators:
the comparisons that form constraints, and the reductions that collapse a
dimension.

### §12. Constraints follow the same rules

A constraint is built by comparing two sides with `<=`, `>=`, or `==` — and a
comparison is an operator like any other. It aligns its sides by §8 and carries
absence by §6, exactly as `+`, `-`, `*`, and `/` do. So algebraically equal
forms build the same constraint: `x - a <= 0` and `x <= a` agree, where today
they do not ([\#707](https://github.com/PyPSA/linopy/issues/707)).

Each slot becomes one constraint row. An absent slot yields no row — absence
propagated into a comparison drops the constraint there, the same outcome as
masking it.

A present slot always yields a row, also one without a nonzero term, e.g. a sum
over absent terms (§13) or `0 * x`. `0 * x >= 5` reaches the solver as `0 >= 5`,
so the solver reports the model infeasible.
Only explicit steps drop a present row: `sanitize_missings()`,
`sanitize_infinities()` (run by `solve`; it drops `<= inf` and `>= -inf`
rows) and [`restrict()`][linopy.model.Model.restrict], which drops a row that keeps no term
in the window if it holds within `tol`.

### §13. Reductions skip absent slots

Reductions collapse a dimension rather than combining two operands, so the
NaN propagation of §6 does not apply: they *skip* absent slots instead. `sum`
(including `groupby.sum`) adds only the present terms, and the sum of none is
the zero expression. The objective totals its terms the way `sum` does.

Further reductions (`mean`, `resample`, `coarsen`) are not in linopy yet; they
are added as new operations ([\#703](https://github.com/PyPSA/linopy/issues/703)) and follow this same skip-absent rule.

**Groupers.** A `groupby` grouper — a Series, DataArray, DataFrame, or the name
of an attached coordinate — labels each position of the grouped dimension. It
aligns to that dimension by §8: the grouper's index must carry the grouped
dimension's labels, and a differing label *set* or the same labels in a
different *order* raises. The grouper is never matched by position and never
silently reindexed ([\#827](https://github.com/PyPSA/linopy/issues/827)). Validation and the raise apply whichever grouper type is used.

A multi-key grouper (a list of coordinate names, or a DataFrame) groups by the
tuple of keys. The result is a flat `group` dimension carrying the keys as
auxiliary coordinates.
