# Did our design decisions pay off?

*linopy 1.0 changes how expressions align and how they are stored. We measured whether
that was worth it, and where linopy now stands among other modelling tools.*

**In short.** linopy 1.0 rests on two decisions. Arithmetic follows a strict convention
with no guessing about coordinates, and expressions can live in sparse matrices under
linopy's labelled coordinate grid. Both pay off. Compared with linopy 0.10, the time
spent outside the solver drops by a third to a half on large models. The sparse layout
keeps that time almost flat when a few constraints become very long, where the dense
layout gets 9× slower. From 100,000 variables on, linopy 1.0 now has the lowest overhead
of eight modelling tools on the same solver.

## Why we benchmark

A benchmark across tools looks like a race. That is not why we built this one. We use
it as a compass: does a design decision make linopy faster or leaner, and where do we
still pay? The other tools make different trade-offs, and many of them are strong
where a stopwatch cannot look. For day-to-day work, CodSpeed tracks linopy on every
pull request. This benchmark is the wide-angle view.

Every tool solves the same linear programs with the same HiGHS build (1.15.1) on one
machine. We measure two things:

- **Modelling overhead**: wall time from the first modelling call until the solution is
  back in your objects, minus the solver's own run time. This is the part a modelling
  tool controls.
- **Peak memory** of the whole process, solver included.

We use three problems: the dense grid LP from our
[2022 benchmark](https://github.com/PyPSA/linopy/tree/v0.10.1/benchmark), an LP with one
constraint of millions of terms, and an energy dispatch model with 50 buses over up to
one year of hourly snapshots. The largest instances have 3–4 million variables.

## Decision 1: from dense arrays to sparse matrices

linopy is built on xarray. Variables and constraints carry labelled dimensions such as
`bus` or `snapshot`, so you write a model the way you think about it. For most of its
life, each expression underneath was a dense array with one slot for every term of every row, and
every row had as many slots as the widest one.

This works while rows are about equally long. In an energy network they are not: most
buses connect to a few generators, but a hub can connect to thousands. The dense layout
then pads every row to the width of the hub.

linopy 1.0 keeps the labelled coordinate grid on top and stores the terms underneath
as SciPy CSR matrices, the standard format for sparse rows. Each row holds only the
terms it has. In 1.0 this is the default, and your model code stays the same.

To test this, we built a nodal balance with 500 buses over 24 hours, in which one hub
bus holds more and more generators:

![Sparse and dense layout on uneven rows](benchmark-sparse-vs-dense.svg)

With about 40 terms in every row, both layouts need 0.12–0.15 s and 0.56 GB. With 8,000
terms at the hub, the dense layout needs 1.3 s and 1.8 GB. The sparse layout needs 0.19 s
and 0.68 GB: 7× faster and 2.7× leaner.

When all rows are equally long, the sparse layout has nothing to save. On our three
main problems, the two layouts use the same memory and about the same time: sparse is
between 10% slower and 25% faster. The price is an index for every stored term. On
small operations, and when you multiply by a mostly-zero matrix, the sparse layout
needs more working memory. So sparse costs little on regular models and protects you
on irregular ones. That is why we
[made it the default](https://github.com/PyPSA/linopy/issues/1245), and we use it for
every number below.

## Decision 2: strict arithmetic, no guessing

linopy 0.x tried to be helpful. Depending on the operator, it matched coordinates by
position or by label, and it filled gaps with zeros. The result was usually right, and
sometimes silently wrong: a model with a misaligned index still solved.

linopy 1.0 follows a strict
[arithmetic convention](design/convention.md).
Operands that share a dimension must carry the same labels. If they do not, linopy
raises an error, and you state what you mean with `.sel`, `.reindex` or an explicit
`join=`. We made this change for correctness, and it was also a precondition for the
first decision. xarray's automatic reindexing and joins are costly on sparse matrices,
and rebuilding all of its join rules for them would make the code complex. Simpler rules
allow a simpler sparse container. They also help the dense layout: once linopy has
checked that two operands share their coordinates, it can safely combine their raw
arrays and skip xarray's general merge machinery and its copies.

A third change sits at the end of the pipeline: linopy 1.0 passes the whole model to
the solver in one call. Together, these ideas cut linopy's overhead by a third to a
half compared with 0.10, at the same memory.

One thing has not changed yet: linopy still writes an LP file by default. That path is
20–30× slower than the direct one and needs about twice the memory. Ask for the direct
path explicitly:

```python
m.solve("highs", io_api="direct")
```

## Where linopy stands

We grew each problem from about 10,000 to 4 million variables and recorded the time
every tool spends outside the solver:

[![Modelling overhead against model size](benchmark-overhead.svg)](benchmark-overhead.svg)

Most lines run in parallel: overhead grows in step with model size, so the gaps
between tools stay about the same at every size. linopy's line is flatter. It starts
with a fixed cost for its labelled arrays, so on the smallest dispatch model CVXPY,
JuMP and PyOptInterface are faster. From about 100,000 variables on, linopy has the
lowest overhead on all three problems, and at 2–3 million variables it spends less than
one second outside the solver. The order of the other tools follows from how each one hands the model to the
solver:

- **Whole matrices at once.** linopy and CVXPY build NumPy and SciPy arrays and pass
  them in a few calls: 0.7–4 s.
- **One constraint per call.** PyOptInterface and JuMP, and Pyoframe through
  PyOptInterface, add constraints one by one. Each call goes straight into compiled code,
  but millions of calls add up: 7–16 s.
- **One object per term.** PuLP, OR-Tools and Pyomo keep their own object for every
  variable and term and translate it for the solver: from 23 s to 10 minutes.

Memory is closer than time:

[![Speed and memory at the largest size every tool finished](benchmark-speed-vs-memory.svg)](benchmark-speed-vs-memory.svg)

PyOptInterface, CVXPY and Pyoframe stay within 25% of linopy. JuMP needs 1.5–2.1× as
much as linopy, OR-Tools 1.8–2.3× and Pyomo 2.2–3.4×.

## When none of this matters

- **Small models.** On the smallest dispatch model (11,000 variables), thinner layers
  such as CVXPY, JuMP and PyOptInterface are faster. linopy's labelled arrays have a
  fixed cost of a few hundredths of a second. If you solve thousands of tiny models in a
  loop, that adds up.
- **Long solves.** On the dispatch model with 4,380 snapshots, HiGHS runs for two and a
  half minutes. linopy's overhead is under 1% of that, and for most tools it stays
  below 10%. Overhead matters when you build many models, when memory is tight, or when
  it exceeds the solve itself, as for Pyomo here (344 s against 147 s).
- **Row order.** The same LP from JuMP took HiGHS ten times longer (1,518 s against
  152 s) with the same number of iterations. The only difference we know of is the order
  of rows and columns. If your solve times look strange, try a different order before
  you try a different tool.

## Caveats

We ran on one shared 4-core cloud machine with one open-source solver and generated
problems. Expect about 10% noise between runs. linopy 1.0 ran as a pre-release
([`db162864`](https://github.com/PyPSA/linopy/commit/db1628643ecb30313c45fe00cc6300206fc04d82)).
Absolute times will differ on your hardware; the ratios are more stable. Commercial
solvers have other hand-off paths, so gurobipy and friends are missing. And we maintain
linopy. The code is open at
[`benchmarks/comparison`](https://github.com/PyPSA/linopy/tree/master/benchmarks/comparison):
if we used your tool badly, [open an issue](https://github.com/PyPSA/linopy/issues) and we
will fix the numbers.

```bash
git clone https://github.com/PyPSA/linopy && cd linopy/benchmarks/comparison
make setup                                # Python environments with uv, JuMP with Julia
make run ARGS="--out results/mine.csv"    # about six hours on 4 cores
make plot ARGS="results/mine.csv"
```
