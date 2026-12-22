JULIA ?= julia
export JULIA

.PHONY: setup run plot

setup:
	uv sync
	uv sync --project envs/linopy-0.10
	$(JULIA) --project=envs/jump -e 'using Pkg; Pkg.instantiate()'

run:
	uv run python -m bench.run $(ARGS)

plot:
	uv run python -m bench.plot $(ARGS)
