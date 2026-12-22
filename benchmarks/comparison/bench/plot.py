"""Turn ``results/results.csv`` into the docs figures and ``results/summary.csv``."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from bench import FIGURES, RESULTS

TOOLS = {
    "linopy": ("linopy 1.0", "#257de0"),
    "pyoptinterface": ("PyOptInterface", "#f47230"),
    "pyoframe": ("Pyoframe", "#00b894"),
    "jump": ("JuMP", "#f2a600"),
    "cvxpy": ("CVXPY", "#ee7fac"),
    "ortools": ("OR-Tools", "#008a17"),
    "pyomo": ("Pyomo", "#6a4ce2"),
    "pulp": ("PuLP", "#ec4647"),
}
LINOPY_VARIANTS = {
    "linopy-0.10": ("0.10.1, direct", "#84b9f3"),
    "linopy-dense": ("1.0 dense, direct", "#338ced"),
    "linopy-lp": ("1.0 sparse, LP file", "#9c9c9c"),
    "linopy": ("1.0 sparse, direct", "#0e3d7e"),
}
PROBLEMS = {
    "basic": "Dense grid LP",
    "knapsack": "One long row",
    "dispatch": "Energy dispatch LP",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = {
    "overhead": "Modelling overhead (s)",
    "memory_gb": "Peak memory (GB)",
}


def load(path: Path = RESULTS / "results.csv") -> pd.DataFrame:
    df = pd.read_csv(path).query("status == 'ok'")
    df["overhead"] = (df["total"] - df["highs"]).clip(lower=1e-3)
    df["memory_gb"] = df["memory"] / 1e9
    stats = {
        "total": "median",
        "highs": "median",
        "overhead": "median",
        "build": "median",
        "memory_gb": "max",
    }
    return df.groupby(["problem", "tool", "n", "nvars"], as_index=False).agg(stats)


def style(ax: plt.Axes) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=9, which="both", length=0)
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(human))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def human(value: float, _: int = 0) -> str:
    for unit, scale in (("M", 1e6), ("k", 1e3)):
        if value >= scale:
            return f"{value / scale:.3g}{unit}"
    return f"{value:g}"


def short(value: float) -> str:
    return f"{value:.0f}" if value >= 10 else f"{value:.2g}"


def spread(wanted: list[float], gap: float, low: float, high: float) -> list[float]:
    pos = list(wanted)
    for _ in range(200):
        for i in range(1, len(pos)):
            overlap = gap - (pos[i] - pos[i - 1])
            if overlap > 0:
                pos[i] += overlap / 2
                pos[i - 1] -= overlap / 2
    shift = max(low - pos[0], 0) - max(pos[-1] - high, 0)
    return [p + shift for p in pos]


def label_ends(ax: plt.Axes, ends: list[tuple[float, float, str, str]]) -> None:
    """Direct labels in one column right of the lines, spread apart in log space."""
    ends = sorted(ends, key=lambda e: e[1])
    log = ax.get_yscale() == "log"
    to_axis, from_axis = (np.log10, lambda v: 10**v) if log else (float, float)
    low, high = map(to_axis, ax.get_ylim())
    wanted = [to_axis(y) for _, y, _, _ in ends]
    placed = spread(wanted, (high - low) * 0.06, low, high)
    column = max(x for x, _, _, _ in ends) * 1.6
    for (x, y, text, color), pos in zip(ends, placed):
        ax.annotate(
            text,
            (x, y),
            xytext=(column, from_axis(pos)),
            fontsize=8.5,
            color=TEXT,
            va="center",
            ha="left",
            annotation_clip=False,
            arrowprops={
                "arrowstyle": "-",
                "color": color,
                "lw": 0.8,
                "alpha": 0.6,
                "shrinkA": 2,
                "shrinkB": 4,
            },
        )
        ax.plot([x], [y], "o", ms=6, color=color, mec="white", mew=1.2, zorder=4)


def lines(
    df: pd.DataFrame,
    metric: str,
    tools: dict,
    name: str,
    title: str,
    problems: dict[str, str] = PROBLEMS,
    size: tuple[float, float] = (13, 4.2),
) -> None:
    fig, axes = plt.subplots(1, len(problems), figsize=size, squeeze=False)
    axes = axes[0]
    for ax, (problem, problem_title) in zip(axes, problems.items()):
        sub = df[df.problem == problem]
        ends = []
        for tool, (label, color) in tools.items():
            t = sub[sub.tool == tool].sort_values("nvars")
            if t.empty:
                continue
            width = 2.6 if tool == "linopy" else 1.6
            ax.plot(
                t.nvars,
                t[metric],
                color=color,
                lw=width,
                marker="o",
                ms=4.5,
                mec="white",
                mew=1,
                zorder=3 if tool == "linopy" else 2,
                label=label,
            )
            ends.append((t.nvars.iloc[-1], t[metric].iloc[-1], label, color))
        style(ax)
        ax.set_title(
            problem_title, loc="left", fontsize=11, color=TEXT, fontweight="bold"
        )
        ax.set_xlabel("Variables", fontsize=9, color=MUTED)
        ax.set_xlim(right=sub.nvars.max() * 1.4)
        label_ends(ax, ends)
    axes[0].set_ylabel(METRICS[metric], fontsize=9, color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    if len(problems) > 1:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            frameon=False,
            fontsize=9,
            bbox_to_anchor=(0.5, -0.06),
        )
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


HIGHLIGHT, OTHER = "#257de0", "#b4b4b4"
UNITS = {"overhead": "s", "memory_gb": "GB"}


def common_size(sub: pd.DataFrame) -> int:
    """Largest size that every main tool finished."""
    counts = sub[sub.tool.isin(TOOLS)].groupby("n").tool.nunique()
    return int(counts[counts == counts.max()].index.max())


def at_common_size(df: pd.DataFrame, problem: str) -> pd.DataFrame:
    sub = df[df.problem == problem].dropna(subset=["overhead", "memory_gb"])
    return sub[(sub.n == common_size(sub)) & sub.tool.isin(TOOLS)].set_index("tool")


def scatter(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (problem, problem_title) in zip(axes, PROBLEMS.items()):
        at = at_common_size(df, problem)
        for tool, row in at.iterrows():
            is_linopy = tool == "linopy"
            ax.scatter(
                row.overhead,
                row.memory_gb,
                s=110 if is_linopy else 60,
                zorder=3,
                color=HIGHLIGHT if is_linopy else OTHER,
                edgecolor="white",
                linewidth=1.5,
            )
        style(ax)
        x0, x1 = at.overhead.min() / 2, at.overhead.max() * 3
        y0, y1 = at.memory_gb.min() / 1.5, at.memory_gb.max() * 1.6
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        repel_labels(ax, at)
        ax.set_title(
            f"{problem_title}, {human(at.nvars.iloc[0])} variables",
            loc="left",
            fontsize=10.5,
            color=TEXT,
            fontweight="bold",
        )
        ax.set_xlabel(METRICS["overhead"], fontsize=9, color=MUTED)
    axes[0].set_ylabel(METRICS["memory_gb"], fontsize=9, color=MUTED)
    fig.suptitle(
        "Speed and memory at the largest size every tool finished",
        x=0.01,
        ha="left",
        fontsize=13,
        color=TEXT,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "speed-vs-memory")


def repel_labels(ax: plt.Axes, at: pd.DataFrame) -> None:
    """Place each point label at the first nearby spot that overlaps no other label or point."""
    from matplotlib.transforms import Bbox

    renderer = ax.figure.canvas.get_renderer()
    points = {
        tool: ax.transData.transform((row.overhead, row.memory_gb))
        for tool, row in at.iterrows()
    }
    radius = 7
    marks = {
        tool: Bbox.from_extents(x - radius, y - radius, x + radius, y + radius)
        for tool, (x, y) in points.items()
    }
    spots = [(8, 0, "left"), (-8, 0, "right"), (0, 11, "center"), (0, -11, "center")]
    spots += [(8, dy, "left") for dy in (12, -12, 22, -22)] + [
        (-8, dy, "right") for dy in (12, -12, 22, -22)
    ]
    placed: list = []
    for tool in at.sort_values("overhead").index:
        obstacles = placed + [box for other, box in marks.items() if other != tool]
        for dx, dy, ha in spots:
            label = ax.annotate(
                TOOLS[tool][0],
                tuple(at.loc[tool, ["overhead", "memory_gb"]]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.5,
                color=TEXT,
                ha=ha,
                va="center",
                fontweight="bold" if tool == "linopy" else "normal",
            )
            box = label.get_window_extent(renderer).expanded(1.04, 1.1)
            if (
                not any(box.overlaps(other) for other in obstacles)
                or (dx, dy, ha) == spots[-1]
            ):
                placed.append(box)
                break
            label.remove()


def sparse_dense(df: pd.DataFrame) -> None:
    sub = df[df.problem == "hub"]
    if sub.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for ax, metric in zip(axes, METRICS):
        ends = []
        for tool in ("linopy-dense", "linopy"):
            label, color = LINOPY_VARIANTS[tool]
            t = sub[sub.tool == tool].sort_values("n")
            ax.plot(
                t.n,
                t[metric],
                color=color,
                lw=2.2,
                marker="o",
                ms=5,
                mec="white",
                mew=1,
            )
            ends.append((t.n.iloc[-1], t[metric].iloc[-1], label, color))
        style(ax)
        ax.set_yscale("linear")
        ax.set_ylim(0, sub[metric].max() * 1.15)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.set_xlim(right=ax.get_xlim()[1] * 5)
        label_ends(ax, ends)
        ax.set_title(
            METRICS[metric], loc="left", fontsize=11, color=TEXT, fontweight="bold"
        )
        ax.set_xlabel("Terms in the widest constraint row", fontsize=9, color=MUTED)
    fig.suptitle(
        "Uneven rows: the dense layout pads every row to the widest one",
        x=0.01,
        ha="left",
        fontsize=13,
        color=TEXT,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "sparse-vs-dense")


def save(fig: plt.Figure, name: str) -> None:
    path = FIGURES / f"benchmark-{name}.svg"
    fig.savefig(path, bbox_inches="tight", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    svg = path.read_text().splitlines()
    path.write_text("".join(f"{line.rstrip()}\n" for line in svg))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for problem in PROBLEMS:
        sub = df[(df.problem == problem) & df.tool.isin([*TOOLS, *LINOPY_VARIANTS])]
        n = sub[sub.tool.isin(TOOLS)].groupby("n").tool.nunique()
        n = n[n == n.max()].index.max()
        at = sub[sub.n == n].set_index("tool")
        base = at.loc["linopy"]
        for tool, row in at.iterrows():
            rows.append(
                {
                    "problem": problem,
                    "n": n,
                    "variables": row.nvars,
                    "tool": tool,
                    "overhead_s": round(row.overhead, 2),
                    "overhead_vs_linopy": round(row.overhead / base.overhead, 2),
                    "memory_gb": round(row.memory_gb, 2),
                    "memory_vs_linopy": round(row.memory_gb / base.memory_gb, 2),
                    "highs_s": round(row.highs, 2),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "summary.csv", index=False)
    return table


if __name__ == "__main__":
    plt.rcParams.update(
        {"font.family": "Inter", "svg.fonttype": "path", "svg.hashsalt": "linopy"}
    )

    data = load(Path(sys.argv[1])) if len(sys.argv) > 1 else load()
    lines(
        data,
        "overhead",
        TOOLS,
        "overhead",
        "Time spent outside the solver: building, handing over, reading back",
    )
    scatter(data)
    lines(
        data,
        "overhead",
        TOOLS,
        "overhead-teaser",
        "Time spent outside the solver",
        problems={"dispatch": "Energy dispatch LP, the same HiGHS for every tool"},
        size=(7.5, 4.8),
    )
    sparse_dense(data)
    print(summary(data).to_string(index=False))
