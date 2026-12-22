"""
Run every (tool, problem, size) case in a fresh process and record wall time,
HiGHS time and peak memory in ``results/results.csv``.

Usage: python -m bench.run [--problems ...] [--tools ...] [--max-size N] [--reps R] [--out FILE]
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from bench import RESULTS, ROOT
from bench.problems import SIZES, WARMUP, size_of

JULIA = os.environ.get("JULIA", "julia")
PYTHON = {
    "main": Path(sys.executable),
    "linopy010": ROOT / "envs/linopy-0.10/.venv/bin/python",
}
TOOLS = [
    "linopy",
    "linopy-dense",
    "linopy-lp",
    "linopy-0.10",
    "pyoptinterface",
    "pyoframe",
    "jump",
    "cvxpy",
    "ortools",
    "pyomo",
    "pulp",
]
TIMEOUT = 1800
VARIANT_MAX = {"dispatch": 2190}
VARIANTS = {"linopy-dense", "linopy-lp"}
MEMORY_LIMIT = 12 * 1024**3
SLOW = 120
FIELDS = [
    "problem",
    "tool",
    "n",
    "nvars",
    "ncons",
    "rep",
    "status",
    "build",
    "total",
    "highs",
    "memory",
    "objective",
]


def command(tool: str, problem: str, n: int, log_file: str) -> list[str]:
    if tool == "jump":
        script = ROOT / "bench/tools/jump.jl"
        project = ROOT / "envs/jump"
        return [
            JULIA,
            f"--project={project}",
            str(script),
            problem,
            str(n),
            str(WARMUP[problem]),
            log_file,
        ]
    python = PYTHON["linopy010" if tool == "linopy-0.10" else "main"]
    return [str(python), "-m", "bench.run_one", tool, problem, str(n), log_file]


def highs_time(log_file: str) -> float:
    times = re.findall(r"HiGHS run time\s*:\s*([\d.]+)", Path(log_file).read_text())
    return float(times[-1]) if times else float("nan")


def watch_memory(pid: int, stop: threading.Event) -> None:
    status = Path(f"/proc/{pid}/status")
    while not stop.wait(0.2):
        try:
            rss = int(re.search(r"VmRSS:\s+(\d+)", status.read_text()).group(1)) * 1024
        except (FileNotFoundError, AttributeError):
            return
        if rss > MEMORY_LIMIT:
            os.kill(pid, 9)
            return


def run_case(tool: str, problem: str, n: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        log_file = str(Path(tmp) / "highs.log")
        proc = subprocess.Popen(
            command(tool, problem, n, log_file),
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stop = threading.Event()
        threading.Thread(
            target=watch_memory, args=(proc.pid, stop), daemon=True
        ).start()
        timer = threading.Timer(TIMEOUT, proc.kill)
        timer.start()
        stderr: list[str] = []
        reader = threading.Thread(
            target=lambda: stderr.append(proc.stderr.read()), daemon=True
        )
        reader.start()
        stdout = proc.stdout.read()
        reader.join()
        _, wait_status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(wait_status)
        timer.cancel()
        stop.set()
        memory = usage.ru_maxrss * 1024
        result = re.search(r"^RESULT (.*)$", stdout, re.MULTILINE)
        if proc.returncode != 0 or result is None:
            print(stderr[0][-3000:])
            return {
                "status": "killed" if proc.returncode == -9 else "error",
                "memory": memory,
            }
        values = json.loads(result.group(1))
        solver_time = values.pop("solver_time", None)
        highs = highs_time(log_file) if solver_time is None else solver_time
        return {"status": "ok", **values, "highs": highs, "memory": memory}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--problems", nargs="*", default=["basic", "knapsack", "dispatch"]
    )
    parser.add_argument("--tools", nargs="*", default=TOOLS)
    parser.add_argument("--max-size", type=int, default=None)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--out", type=Path, default=RESULTS / "results.csv")
    args = parser.parse_args()

    results = args.out
    results.parent.mkdir(exist_ok=True)
    rows = list(csv.DictReader(results.open())) if results.exists() else []
    done = {(r["problem"], r["tool"], int(r["n"]), int(r["rep"])) for r in rows}
    failed_before = {
        (r["problem"], r["tool"], int(r["n"])) for r in rows if r["status"] != "ok"
    }
    slow_before = {
        (r["problem"], r["tool"], int(r["n"]))
        for r in rows
        if r["status"] == "ok" and float(r["total"]) > SLOW
    }
    new_file = not results.exists()
    with results.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        if new_file:
            writer.writeheader()
        for problem in args.problems:
            for tool in args.tools:
                for n in SIZES[problem]:
                    if args.max_size and n > args.max_size:
                        break
                    if tool in VARIANTS and n > VARIANT_MAX.get(problem, n):
                        break
                    if (problem, tool, n) in failed_before:
                        break
                    if (problem, tool, n) in slow_before:
                        continue
                    failed = False
                    for rep in range(args.reps):
                        if (problem, tool, n, rep) in done:
                            continue
                        row = run_case(tool, problem, n)
                        nvars, ncons = size_of(problem, n)
                        writer.writerow(
                            {
                                "problem": problem,
                                "tool": tool,
                                "n": n,
                                "nvars": nvars,
                                "ncons": ncons,
                                "rep": rep,
                                **row,
                            }
                        )
                        fh.flush()
                        print(
                            f"{problem:9s} {tool:15s} n={n:<9d} rep={rep} {row['status']:6s} "
                            f"total={row.get('total', float('nan')):8.2f}s mem={row.get('memory', 0) / 1e9:6.2f}GB",
                            flush=True,
                        )
                        if row["status"] != "ok":
                            failed = True
                            break
                        if row["total"] > SLOW:
                            break
                    if failed:
                        break


if __name__ == "__main__":
    main()
