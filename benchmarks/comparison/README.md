# Comparison with other modelling tools

How much time and memory does a modelling tool need **around** the solver:
building the model, handing it to HiGHS and reading the solution back? This
suite compares linopy with CVXPY, JuMP, OR-Tools, PuLP, Pyoframe, Pyomo and
PyOptInterface. Read the results in the
[documentation](../../doc/user-guide/benchmark.md).

It replaces the [2022 benchmark](https://github.com/PyPSA/linopy/tree/v0.10.1/benchmark). To track
linopy's own performance between commits, use the [internal suite](../README.md).

## Quick start

You need [uv](https://docs.astral.sh/uv/), [Julia](https://julialang.org/downloads/)
and, for the figures, the [Inter](https://rsms.me/inter/) font.

```bash
cd benchmarks/comparison
make setup                                # Python environments with uv, JuMP environment with Julia
make run ARGS="--out results/mine.csv"    # all cases, about six hours on 4 cores; resumable
make plot ARGS="results/mine.csv"         # doc/user-guide/benchmark-*.svg and results/summary.csv
```

This is a uv project of its own: the other tools stay out of linopy's
dependencies. It measures the linopy of your checkout.

Without `--out`, the runner continues `results/results.csv`, which holds the
published run, and skips every case in it. Pick problems and tools with more
options, for example the linopy-only `hub` problem:

```bash
make run ARGS="--problems hub --tools linopy linopy-dense --out results/mine.csv"
```

When you update the published numbers, update `results/environment.txt` with
them: it records the commit and the versions. Set `JULIA` if `julia` is not on
your `PATH`.

## Layout

```
bench/                 benchmark code, run as python -m bench.<module>
  problems.py          problem data and sizes, shared by all Python tools
  tools/               one module per tool; jump.jl for Julia
  run.py               runs every case in a fresh process, writes results/results.csv
  run_one.py           builds and solves one case (called by run.py)
  plot.py              figures and summary table
envs/
  linopy-0.10/         uv project for linopy 0.10.1
  jump/                Julia project for JuMP and HiGHS.jl
results/
  results.csv          raw measurements, one row per run
  drift-cvxpy.csv      CVXPY rerun alongside the linopy 1.0 rerun, to check machine drift
  summary.csv          largest common size per problem, relative to linopy
  environment.txt      machine and versions of the published run
pyproject.toml, uv.lock     main Python environment (all tools pinned)
```

## Problems

Every tool solves the same three LPs with the same solver (HiGHS 1.15.1).

| Problem | Shape | Size parameter |
|---|---|---|
| `basic` | dense 2-D grid LP from the 2022 benchmark, `2n²` variables and constraints | grid side `n` |
| `knapsack` | LP relaxation of a knapsack: one row with `n` terms | items `n` |
| `dispatch` | energy dispatch LP: 50 buses, 200 generators, 100 lines, 50 storage units, cyclic storage balance | hourly snapshots `n` |

A fourth problem, `hub`, runs for linopy only and compares its dense and sparse
layouts: a nodal balance over 500 buses and 24 hours in which one bus holds `n`
generators and the others about 40 each.

## Metrics

- **Total**: wall time from the first modelling call until the primal solution is
  available in the tool's own objects.
- **HiGHS**: the solver's own run time from its log (`HiGHS run time`). OR-Tools
  does not forward the log, so its value is MathOpt's `solve_time`, which also
  holds MathOpt's own model translation and so flatters OR-Tools slightly.
- **Overhead** = total − HiGHS. Tools order rows and columns differently, so HiGHS
  can take different paths on the same LP; overhead removes that noise.
- **Peak memory**: maximum resident set size of the process (`wait4`), solver
  included.

Each case runs in a fresh process: a small warm-up solve first (imports, JIT
compilation), then the measured build and solve. Timings are medians of three
runs (one run where a case takes over two minutes); memory is the maximum. A case
that exceeds 30 minutes or 12 GB stops that tool's sweep.

linopy runs with its default sparse layout and `io_api="direct"`. The variants
`linopy-dense`, `linopy-lp` and `linopy-0.10` show the other paths; on `dispatch`
the dense and LP-file variants stop at 2190 snapshots. Each other tool uses its
documented fast path: JuMP `direct_model`, Pyomo APPSI, PuLP's `highspy`
interface, PyOptInterface's modelling API (not its matrix API, which needs
hand-built scipy matrices).
