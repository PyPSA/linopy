# Spec data and results

[Building models from mathspec programs](building-models-from-specs.ipynb) walks through a spec from YAML to a solved
model. This page is the reference for the parts around it: how linopy reads the
spec and its data, what a missing row means, how to store the data on the
model, and how to read results, rebuild, typeset and vary a model.

A spec-built model is a plain linopy model. Everything the spec adds beyond
the variables, constraints and objective is read as a function of the spec,
the model and the data:

```python
from pathlib import Path

from linopy import Model
from linopy.spec import evaluate

spec = Path("dispatch.yaml")
m = Model.from_spec(spec, sources)
m.solve()

evaluate(spec, m, sources=sources)  # every named expression, folded over the solution
evaluate(spec, m, "spend", sources=sources)["spend"]  # one of them
```

Both need `pip install "linopy[spec]"` (Python \>= 3.12).

## Passing the spec

`Model.from_spec`, [`linopy.spec.evaluate()`][linopy.spec.evaluate] and
`linopy.testing.synthetic_sources` take the spec in any of four forms:

- a `pathlib.Path` to a YAML file,
- a `str` holding the YAML text itself,
- a mapping, the spec as a `dict`,
- a `mathspec.Spec`, such as the result of `mathspec.to_spec`,
    `mathspec.override` or `mathspec.merge`.

A `str` is always YAML text, never a file name. A one-line `str` ending in
`.yaml` or `.yml` reads like a file name, and is refused with a
`ValueError` pointing to `pathlib.Path`:

```python
Model.from_spec("dispatch.yaml", sources)  # ValueError
Model.from_spec(Path("dispatch.yaml"), sources)  # reads the file
```

## The source contract

`sources` is any `collections.abc.Mapping` keyed by the names the spec
declares, or an `xarray.Dataset` laid out the way `store=True` writes
`m.parameters`: its indexes are dimension sources, its data variables
parameters, and the coordinate `<dimension>.<column>` along a dimension holds
a member or a mapping of that dimension. linopy reads each mapping off its
coordinate into a source of its own, a `NaN` a row left out.

Each kind of data takes exactly one shape for tables and one for grids, and
anything else is refused with `SpecDataError` naming the shape to pass,
rather than guessed at. A **table** is a `pandas.DataFrame` or a
`polars.DataFrame` that carries its labels in columns, never in its index,
and has no column beyond those it is read for. Any other table exporting the
Arrow stream interface, such as a pyarrow `Table` or a DuckDB relation, is
read into polars once, on its first lookup, and is then a polars table. A
**grid** is an `xarray.DataArray` over the declared dimensions.

linopy reads the keys once, off `keys()`, and never iterates the mapping
beyond that. Each declared name is then read with one `__getitem__`. A mapping
can therefore compute its values on access, from a database or a file, as in
the [SQLite example](#a-mapping-over-a-database) below.

**Dimensions.** A dimension's members come only from the source keyed by its
name, in the order the source gives them; linopy never sorts them. A dimension
source is a `pandas.Index`, a list, a tuple, a 1-D numpy or pandas array
(including extension arrays such as a `Categorical` or `Int64`), or a
`pandas.Series` or `polars.Series`. A `set` has no order and is refused.
Each label appears once: a repeated label is refused, never deduplicated. To
take a dimension's labels from a table column, pass its unique values, which
keeps the order of first appearance:

```python
sources["bus"] = generators["bus"].unique()  # pandas
sources["bus"] = generators["bus"].unique(maintain_order=True)  # polars
```

A dimension is never derived from a mapping or a parameter: without a source
under its name, it is refused. Declaring a mapping on a dimension leaves the
shape of its source as it is.

**Parameters.** A parameter source is read for values, aligned onto the
dimension members. A parameter over dimensions is

- a table with exactly one column per dimension and the values in a column
    named after the parameter, or
- a `DataArray` over the declared dimensions, in any order.

A parameter over no dimension is one number (or a 0-d `DataArray`).

```python
# cap: {dims: [generator]}
sources["cap"] = generators[["generator", "cap"]]
# cost: {dims: [snapshot, generator]}
sources["cost"] = pl.DataFrame(
    {"snapshot": [0, 0], "generator": ["g1", "g2"], "cost": [10.0, 20.0]}
)
```

A `Series`, a `dict`, a frame with its labels in the index or with a
further column is refused; pass `frame.reset_index()` or select the
columns.

**Mappings.** A mapping gives each label of a dimension one label of another
dimension. It takes a source of its own, as a parameter does, keyed by the
dimension and the mapping joined by a dot: `<dimension>.<mapping>`. The source is a table with a
column under the dimension's name and the label each row maps to in a column
named after the mapping. The dimension's own source stays its labels:

```python
# mappings: {line: {bus0: {dim: bus}, bus1: {dim: bus}}}
sources["line"] = ["l0", "l1"]
sources["line.bus0"] = pd.DataFrame({"line": ["l0", "l1"], "bus0": ["b0", "b1"]})
sources["line.bus1"] = pd.DataFrame({"line": ["l0", "l1"], "bus1": ["b1", "b2"]})
```

| Source key       | Shape                                                                    | Refused                                                                                     |
| ---------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| `line`           | the labels, as for any dimension                                         | a table carrying a mapping column beside the labels, with the key to pass it under instead |
| `line.bus0`      | a table with exactly the columns `line` and `bus0`, one row per label    | a missing source; a label twice; a label `line` lacks; a value `bus` lacks; a null          |

As in a parameter table, the absence of a value is the absence of the row: a
label without a row maps to nothing. Under `missing: refused` (the default of
a mapping) such a label is refused; declare `missing: absent` on the mapping
to leave labels out. A mapping without a source is refused under either:

```python
# mappings: {generator: {carrier: {dim: carrier, missing: absent}}}
sources["generator"] = ["g1", "g2"]
sources["generator.carrier"] = pd.DataFrame({"generator": ["g1"], "carrier": ["gas"]})
```

linopy holds a mapping as one position per label and never lays it out as a
grid. A `sum(..., by=...)` through it joins and groups
row by row, with mathspec's semantics: `by=` may name a list of columns.
`within=` partitions by one mapping of the stepped dimension.

**Multi-dimensions.** A dimension declared `over: [unit, bus]` lists the
tuples of member labels that exist. Its source is a table with exactly one
column per member and one row per tuple, or a `pandas.MultiIndex` whose level
names are the members. Every label must be a label of its member, and each
tuple appears once; under `missing: refused` every combination of member labels
needs a row. linopy labels the dimension with the positions `0..n-1` of the
tuples, in the order of the table's rows, and carries each member's labels
beside them as an auxiliary coordinate named `<dimension>.<member>`. `rename=`
may not give a variable or constraint such a name. So `connection` below has
the labels `0, 1` and the coordinates `connection.unit` and `connection.bus`
along it:

```python
# connection: {over: [unit, bus]}
sources["connection"] = pd.DataFrame({"unit": ["u1", "u1"], "bus": ["b1", "b2"]})
# efficiency: {dims: [connection, snapshot]}
sources["efficiency"] = pd.DataFrame(
    {"unit": ["u1"], "bus": ["b2"], "snapshot": [0], "efficiency": [0.9]}
)
```

The source of a mapping of a multi-dimension carries the member columns in
place of the dimension's own, one row per tuple:

```python
# mappings: {connection: {zone: {dim: zone}}}
sources["connection.zone"] = pd.DataFrame(
    {"unit": ["u1", "u1"], "bus": ["b1", "b2"], "zone": ["z1", "z1"]}
)
```

A parameter table over a multi-dimension carries the member columns in its
place too, and a row at a tuple the dimension does not list is refused. The
source of a mapping into a multi-dimension carries the target's member
columns in place of the mapping's own, so a member of the target may not
share a name with a member, or the label column, of the dimension that maps. A grid is a `DataArray` stacked over the members with
`DataArray.stack(connection=["unit", "bus"])`, or one over `connection` that
carries the coordinates `connection.unit` and `connection.bus`, as every
result of a built model does. linopy reads such a grid by its member labels,
in any row order. It refuses a grid over `connection` without them: a
position alone may stand for another tuple.

Select tuples by their member labels with a mask over `connection`. It works
the same on a variable, constraint, expression or solution, and keeps
`connection` with the tuples that match:

```python
flow = m.variables["flow"]
pick = (flow.coords["connection.unit"] == "u1") & (
    flow.coords["connection.bus"] == "b2"
)
flow.isel(connection=pick)
m.constraints["cap"].isel(connection=pick)
m.solution["flow"].isel(connection=pick)
```

Group a result by a member through its coordinate:

```python
m.solution["flow"].groupby("connection.unit").sum()
```

The table of the dimension holds one column per member beside its mappings.
A spec reads a member or a mapping through it, as the language reference of
[mathspec](https://mathspec.readthedocs.io) describes:

| Written                                          | Result                                                     |
| ------------------------------------------------ | ---------------------------------------------------------- |
| `at(capacity, by=connection[unit])`              | the capacity of the unit of each connection                |
| `sum(flow, over=connection, by=connection[bus])` | the flows of each bus, added over its connections          |
| `at(flow, by=connection[unit, bus])`             | `flow` spread onto `unit` and `bus`, absent off the tuples |
| `at(at(price, by=connection[zone]), by=connection[unit, bus])` | the price of each tuple's zone, gathered, then spread onto the members |
| `at(fee, by=connection[zone])`, `fee` over `[bus, zone]` | the fee of each tuple's bus and zone, over `unit` and `bus`, absent off the tuples |

A spread builds a grid over every combination of the members. A sum of a
spread over a member, `sum(at(flow, by=connection[unit, bus]), over=unit)`, is
built as the sum through the table that it equals and takes no such grid.

The members also read the dimension flat, over `unit` and `bus` with
`where: "connection[unit, bus]"`, and one model may use both readings:
`sum(flow, over=[unit, bus], by=connection[zone])` over a flat `flow` and
`sum(flow, over=connection, by=connection[zone])` over a keyed one build the
same rows.

An `at` that names only mappings, on an operand that carries a member it
does not name, reads the flat view: it joins on that member and the mapping,
and lands on the members, as the `fee` row shows. A tuple the dimension does
not list, or a mapping under `missing: absent` gives no label, reads nothing,
and the row goes with it. An operand that carries no member, as `price`
above, needs the gather and the spread.

**Aliases.** A dimension declared `from_region: {alias: region}` has the
labels of `region` and takes no source; labels given under its key must equal
those of `region`. Its table has the one column `region`, which sends each
label to itself and reads no source. An alias has no mappings.

!!! note

    A parameter, unlike a mapping, is laid out on the full grid of its dimensions once a declaration reads it, so its memory follows the grid, not the rows of its table; `store=True` stores that grid. Reduce sparse data on a large grid before attaching it, e.g. pass `sum(c, over=t)` as its own parameter, summed with pandas.

### Missing rows

A missing row is a member with no value. How it is spelt depends on the shape:

- In a **table**, a missing row is a row that is not there. A `NaN` in a
    table is refused: the row says the coordinate exists and denies it in the
    same breath. Drop the row instead.
- In a **grid** (a `DataArray` or a `Dataset` data variable), every
    coordinate has a cell, so a `NaN` (`NaT` for a datetime, `NaN` in an
    object array for a string) is a missing row.

A grid cannot hold a hole in an integer or boolean array, so an `int` or
`bool` parameter with holes arrives as floats with `NaN`: an `int` passes
when every present value is whole, a `bool` when every present value is 0 or

1. Without a hole, floats for an `int` or `bool` parameter are refused.

An infinite value is refused in either shape, as mathspec has no infinite
value. A coordinate without a limit has no row: drop the row from a table, or
set the cell of a grid to `NaN`, and declare the parameter `missing: absent`.
A bound then stays open there and a constraint row reading it is dropped, as
with an infinite value in core linopy.

```python
cap = cap[np.isfinite(cap["cap"])]  # a table
cap = cap.where(np.isfinite(cap))  # a DataArray
```

A condition reads a missing row as false, so `cap > 100` no longer holds where
there is no cap. Write `NOT cap OR cap > 100` if it should.

The parameter's `missing:` decides what a missing row means:

- `refused` (the default): every row a declaration reads must be there, or
    `SpecDataError` names the declaration, the parameter and the coordinate.
    A row is read by a variable's bounds and a constraint's sides on the rows
    their `where:` keeps, and by the objective and a named expression
    everywhere; a `shift`, a lookup or a window reads the row it moves, and
    a `cases:` value only inside its region. A hole is not read where the
    term reading it is absent: a variable its `where:` masks, or an
    `absent` row of another parameter, takes the term with it, so
    `w * x` reads no `w` where `x` does not exist. A hole no
    declaration reads is left alone. A condition never demands a row: a
    missing row compares as false there.
- `absent`: the row is absent, and the absence propagates through the
    arithmetic that reads it. A condition reads the row as false.
- a value, such as `0`, `1` or `false`: the row takes that value
    wherever the parameter is read, a condition included.
- a reading per label, `{by, fill, otherwise}`: the row takes the reading
    that `fill:` gives the label a mapping holds at its coordinate, and
    `otherwise:` (by default `refused`) where `fill:` names no such label or
    the mapping gives none. Each reading is one of the three above:

    ```yaml
    sign:
      dims: [entity]
      missing:
        by: entity[component]
        fill: { Load: -1, Store: absent }
        otherwise: 1
    ```

A parameter with a `where:` is absent wherever its condition is false: the
rows of data there are dropped, and `missing:` applies only where the
condition holds. A label of a dimension that declares `one_of:` must be one
that the list names, or `SpecDataError` names it.

### Label types

The labels of a table must have the dtype family of the dimension they
belong to: numeric, datetime, tz-aware datetime, date, duration, string or
boolean, the rule `linopy.from_long` follows. Within a family they match by
value, so `int32` labels fit an `int64` dimension and microsecond timestamps
a nanosecond one. Tz-aware labels match a tz-aware dimension by instant,
whatever their time zone: a UTC table fits a `Europe/Berlin` dimension.
Naive and tz-aware datetimes never match each other. An `int` dimension
given the text `"0"`, `"1"` is refused with a message saying the labels
differ in type. For a datetime dimension the message points to
`pd.to_datetime` or `parse_dates=`, since dates read from text files and
databases often arrive as strings.

## A mapping over a database

Any `Mapping` works as a source, so a few lines turn a database into one,
each key read with one query when the build asks for it:

```python
import sqlite3
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from linopy import Model


class Tables(Mapping[str, Any]):
    QUERIES = {
        "generator": "select name from generator",
        "snapshot": "select snapshot from load",
        "p_max": "select name as generator, p_max from generator",
        "cost": "select name as generator, cost from generator",
        "load": "select snapshot, load from load",
    }

    def __init__(self, con: sqlite3.Connection) -> None:
        self.con = con

    def __getitem__(self, key: str) -> Any:
        frame = pd.read_sql(self.QUERIES[key], self.con)
        return frame.iloc[:, 0] if frame.shape[1] == 1 else frame

    def __iter__(self) -> Iterator[str]:
        return iter(self.QUERIES)

    def __len__(self) -> int:
        return len(self.QUERIES)


m = Model.from_spec(Path("dispatch.yaml"), Tables(sqlite3.connect("fleet.db")))
```

Dimensions come back as one column, parameters as tables with the values in a
column named after the parameter. Declare a `snapshot` read from a date
column as a datetime dimension and parse it with `parse_dates=` in
`read_sql`.

## What absence removes

Absence alone never removes a whole variable or constraint, only individual
rows. To switch a feature off, say so with `where:`, over a
`missing: absent` parameter or a named condition:

```yaml
parameters:
  e_max: { dims: [unit], missing: absent }
variables:
  soc:
    dims: [snapshot, unit]
    where: e_max
    bounds: { lower: 0, upper: e_max }
```

- A variable exists exactly where its `where:` holds. A missing `absent` row
    in one of its bounds leaves that side open; a missing `refused` row is
    refused only where the variable exists. Wherever it does not, a parameter
    multiplying it reads no row, in a constraint, the objective or a named
    expression: a cost may be missing where the asset is off.
- A constraint row exists where its `where:` holds and absence does not
    propagate to the whole row. An `absent` row read outside a sum takes the
    row with it, so `x <= c` has no row where `c` is absent; write
    `where: c` on the constraint to make that visible in the spec.
- Inside a sum, an absent term is left out. A row the data leaves without any
    variable term, such as a sum over variables a `where:` masked away
    entirely, is the constant row it reads. linopy keeps it, as it keeps any
    such row, so one that holds, such as `0 <= 5`, restricts nothing, and one
    that does not, such as `0 >= 5`, beyond a rounding error of 1e-9, is
    refused rather than built into an infeasible model. Mask it with a `where:` on the constraint ([\#993](https://github.com/PyPSA/linopy/issues/993)).
- linopy carries a product of two variables in the objective only. A
    constraint whose spec multiplies two variables builds wherever the data
    leaves no such product on a row its `where:` keeps: its coefficient is
    zero, or it is an absent term left out of a sum. The row then holds its
    linear terms only. A product the data keeps raises `NotImplementedError` naming
    the constraint and its first such rows.

## Holes that operators create

Data the sources hold in full can still leave a hole in an expression: an
operator that reads along a dimension, or through a mapping, finds nothing at
some rows. Such a hole is absence, and it behaves as above: outside a sum it
takes the row with it, also beside other terms, and inside a sum it is a term
left out. The model builds without an error or a warning, so a spec states
what each edge means. Take a ramp over an ordered dimension `s`:

```yaml
constraints:
  ramp:
    dims: [s]
    expression: p <= shift(p, along=s, offset=1)
```

`shift(p, along=s, offset=1)` reads nothing at the first `s`, so `ramp`
has no row there; `offset=2` vacates the first two rows, `offset=-1` the
last one. `p + q <= shift(p, along=s, offset=1)` loses the same row: the
present `p + q` does not keep it. Pick what the edge means:

- `edge=0`, or any number, reads that number at the vacated rows, so the row
    stays: `shift(p, along=s, offset=1, edge=0)` gives `p[0] <= 0` at the
    first `s`.
- `edge='wrap'` reads from the other end, as on a cyclic horizon. With
    `within=s[period]` each group of a mapping closes on itself.
- `where: position(s) > 0` on the constraint keeps the drop and says so in
    the spec. The rows built are the same as without it. For `offset=2` write
    `position(s) >= 2`, for `offset=-1` `position(s) != -1`.

The other operators read past an edge in their own way:

- `sum_back(p, along=s, window=3)` is a sum, so it shortens its window at the
    start rather than dropping the row: the first `s` reads `p[0]` alone.
    A window that holds only absent terms is 0, as a `sum` of them is.
    A member that `within=` places in no group, or one with no width, has
    no window, and the row goes with it.
    `edge='wrap'` reaches back into the end, `within=s[period]` stops at each
    group's edge.
- `at(p, by=s[period])` reads nothing for a label an `absent` mapping maps
    nowhere, and the row goes with it.
- Inside a sum a hole is a term left out, so
    `sum(shift(q, along=s, offset=1), over=s)` builds every row.

A row the data leaves present but without a variable term is the other case,
refused as described above. To see which rows a built constraint lacks, read
`m.constraints["ramp"].labels == -1`: a row absence dropped or a `where:`
masked has no label.

## Storing the data in `m.parameters`

`Model.from_spec` reads the data straight from `sources` and, by default,
leaves `m.parameters` untouched. With `store=True` it writes the spec's
parameters into `m.parameters` under their declared names, on the dimension
members it attached, and each member and mapping as the coordinate
`<dimension>.<column>` along its dimension. Nothing else of the spec is kept
on the model.

The stored parameters are raw: a missing row is a `NaN` hole, and an `int`
or `bool` parameter with a hole is `float64`. A mapping holds the label it
gives each row, `NaN` where an `absent` mapping gives none. A mapping into a
multi-dimension holds the position of the target tuple. Every dimension
stores, so a rebuild from `m.parameters` needs no other source.

Editing `m.parameters` does not change the model: bounds, coefficients and
right-hand sides were fixed when the model was built. `evaluate(spec, m)`
reads the edit at once, over the solution of the unedited model; the model
itself takes it only when rebuilt from the stored parameters:

```python
m = Model.from_spec(spec, sources, store=True)
m.parameters["cost"].loc["wind"] = 10.0
m = Model.from_spec(spec, m.parameters, store=True)
```

A key in `m.parameters` that the spec does not declare, such as data added by
hand, is ignored on a rebuild and by `evaluate`.

`Model.copy()` carries `m.parameters`; the copy is unsolved, so solve it
before evaluating an expression that reads a variable.

## Reading results

[`linopy.spec.evaluate()`][linopy.spec.evaluate] folds named expressions over `m.solution` and
the duals. It reads the data from `sources=` or, when none is given, from
`m.parameters` as `store=True` wrote it; with neither, it raises
`KeyError`. The data goes through the same checks and `missing:` rules as
in the build. A body over data alone needs no solve; one that reads a variable
before a solve raises `AttributeError`, one that reads a `refused` hole
`SpecDataError`. An unknown name raises `KeyError`.

## Saving and rebuilding

`m.parameters` is ordinary model data, so `to_netcdf` and `read_netcdf`
carry the data a model was built with `store=True` like any other
parameter. Object parameters, such as a `str`
parameter with a hole, keep their `NaN` holes on both the `netcdf4` and the
`scipy` engine; an object parameter mixing types is refused on write.

The restored model is a plain linopy model with its solution and parameters,
so `evaluate(spec, restored)` works on it directly if it was built with
`store=True`; otherwise pass the data as `evaluate(spec, restored, sources=...)`. The file holds the data,
not the spec: keep the YAML next to it. To rebuild the model, pass the YAML and
the restored parameters, a `Dataset` whose holes are missing rows, and store
them again:

```python
from linopy import read_netcdf

m.to_netcdf("dispatch.nc")
rebuilt = Model.from_spec(
    Path("dispatch.yaml"), read_netcdf("dispatch.nc").parameters, store=True
)
```

## Typesetting

Typesetting is mathspec's own. `mathspec.typeset` renders a whole spec in
`"latex"`, `"markdown"` or `"typst"`, and `mathspec.typeset_line`
renders one declaration (a named expression, a constraint, a variable's
domain) as a bare line of math without delimiters:

```python
import mathspec

spec = mathspec.to_spec(Path("dispatch.yaml"))
latex = mathspec.typeset(spec, "latex")
line = mathspec.typeset_line(spec, "balance", "latex")
```

`mathspec.typeset_symbols(spec, "latex")` returns the symbol `typeset` prints
for each declared name, to label a plot or a results table with the same math.

In Jupyter, render a line with `IPython.display.Math(line)`. The markdown
format uses the math delimiters GitHub renders, which Jupyter does not.

## Variants

A variant of a model is a variant of its spec. `mathspec.override` lays
patches over a base spec, and `mathspec.merge` composes fragments as peers;
both return a `mathspec.Spec`, which `Model.from_spec` takes as it is:

```python
CO2_CAP = """
parameters:
  emission: { dims: [generator] }
  co2_limit: { dims: [] }
constraints:
  co2_cap:
    dims: []
    expression: sum(p * emission) <= co2_limit
"""
capped = mathspec.override(Path("dispatch.yaml"), [CO2_CAP])
m = Model.from_spec(capped, {**sources, "emission": emission, "co2_limit": 100.0})
```

Pass the same `capped` spec to `evaluate` for that model.
