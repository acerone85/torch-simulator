WORKERS ?= 8
RESULTS ?= results
FIGURES ?= figures
SMOKE_DIR ?= results/smoke
SMOKE_SEEDS ?= 2

.PHONY: diem test e1 e2 e3a e5 e3b e4 e7 e8 experiments stretch figures smoke all

test:
	uv run pytest
	uv run mypy

e1:
	uv run python -m torchsim.sim.sweep experiments/e1_happy.toml --out $(RESULTS)/e1_happy --workers $(WORKERS)

e2:
	uv run python -m torchsim.sim.sweep experiments/e2_epoch_length.toml --out $(RESULTS)/e2_epoch_length --workers $(WORKERS)

e3a:
	uv run python -m torchsim.sim.sweep experiments/e3a_failures.toml --out $(RESULTS)/e3a_failures --workers $(WORKERS)

e5:
	uv run python -m torchsim.sim.sweep experiments/e5_overhead.toml --out $(RESULTS)/e5_overhead --workers $(WORKERS)

e3b:
	uv run python experiments/run_e3b.py --out $(RESULTS)/e3b_burst

e4:
	uv run python experiments/run_e4.py --out $(RESULTS)/e4_byzantine

e7:
	uv run python experiments/run_e7_b3.py --out $(RESULTS)/e7_lookahead --fig-out $(FIGURES)

e8:
	uv run python experiments/run_e8_load.py --out $(RESULTS)/e8_load --fig-out $(FIGURES)

experiments: e1 e2 e3a e5

stretch: e3b e4 e7 e8

figures:
	uv run python experiments/build_figures.py --results $(RESULTS) --out $(FIGURES)
	uv run python experiments/build_extended_figures.py --results $(RESULTS) --out $(FIGURES)

smoke:
	uv run python -m torchsim.sim.sweep experiments/e1_happy.toml --out $(SMOKE_DIR)/e1_happy --workers $(WORKERS) --seeds $(SMOKE_SEEDS)
	uv run python -m torchsim.sim.sweep experiments/e2_epoch_length.toml --out $(SMOKE_DIR)/e2_epoch_length --workers $(WORKERS) --seeds $(SMOKE_SEEDS)
	uv run python -m torchsim.sim.sweep experiments/e3a_failures.toml --out $(SMOKE_DIR)/e3a_failures --workers $(WORKERS) --seeds $(SMOKE_SEEDS)
	uv run python -m torchsim.sim.sweep experiments/e5_overhead.toml --out $(SMOKE_DIR)/e5_overhead --workers $(WORKERS) --seeds 1
	uv run python experiments/build_figures.py --results $(SMOKE_DIR) --out $(SMOKE_DIR)/figures

all: test experiments stretch figures

diem:
	uv run --frozen python experiments/run_diem_comparison.py --config experiments/diem_comparison.toml --out $(RESULTS)/diem_comparison --workers $(WORKERS)
