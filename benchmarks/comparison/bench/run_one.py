"""Build and solve one problem instance with one tool, after a warm-up run."""

import gc
import importlib
import json
import sys
from time import perf_counter

from bench.problems import DATA, WARMUP

VARIANTS: dict[str, tuple[str, dict]] = {
    "linopy": ("linopy_", {"model": {"sparse": True}, "io_api": "direct"}),
    "linopy-dense": ("linopy_", {"model": {"sparse": False}, "io_api": "direct"}),
    "linopy-lp": ("linopy_", {"model": {"sparse": True}, "io_api": "lp"}),
    "linopy-0.10": ("linopy_", {"model": {}, "io_api": "direct"}),
}


def main(tool: str, problem: str, n: int, log_file: str) -> None:
    module_name, options = VARIANTS.get(tool, (f"{tool}_", {}))
    tool_module = importlib.import_module(f"bench.tools.{module_name}")
    if options:
        tool_module.OPTIONS.update(options)
    build = getattr(tool_module, f"build_{problem}")

    tool_module.solve(build(DATA[problem](WARMUP[problem])), log_file + ".warmup")
    gc.collect()

    data = DATA[problem](n)
    t0 = perf_counter()
    model = build(data)
    t1 = perf_counter()
    objective = tool_module.solve(model, log_file)
    t2 = perf_counter()
    result = {"build": t1 - t0, "total": t2 - t0, "objective": objective}
    if solver_time := getattr(tool_module, "SOLVER_TIME", None):
        result["solver_time"] = solver_time[-1]
    print("RESULT " + json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
