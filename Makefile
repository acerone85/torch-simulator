WORKERS ?= 8
RESULTS ?= results
FIGURES ?= figures
SMOKE_DIR ?= results/smoke
SMOKE_SEEDS ?= 2

.PHONY: finality-gated test e1 e2 e3a e5 e3b e4 e7 e8 experiments stretch figures smoke all

test:
	uv run --frozen pytest
	uv run --frozen mypy

e1:
	uv run --frozen python -m torchsim.sim.sweep experiments/e1_happy.toml --out $(RESULTS)/e1_happy --workers $(WORKERS)

e2:
	uv run --frozen python -m torchsim.sim.sweep experiments/e2_epoch_length.toml --out $(RESULTS)/e2_epoch_length --workers $(WORKERS)

e3a:
	uv run --frozen python -m torchsim.sim.sweep experiments/e3a_failures.toml --out $(RESULTS)/e3a_failures --workers $(WORKERS)

e5:
	uv run --frozen python -m torchsim.sim.sweep experiments/e5_overhead.toml --out $(RESULTS)/e5_overhead --workers $(WORKERS)

e3b:
	uv run --frozen python experiments/run_e3b.py --out $(RESULTS)/e3b_burst

e4:
	uv run --frozen python experiments/run_e4.py --out $(RESULTS)/e4_byzantine

e7:
	uv run --frozen python experiments/run_e7_b3.py --out $(RESULTS)/e7_lookahead --fig-out $(FIGURES)

e8:
	uv run --frozen python experiments/run_e8_load.py --out $(RESULTS)/e8_load --fig-out $(FIGURES)

experiments: e1 e2 e3a e5

stretch: e3b e4 e7 e8

figures:
	uv run --frozen python experiments/build_figures.py --results $(RESULTS) --out $(FIGURES)
	uv run --frozen python experiments/build_extended_figures.py --results $(RESULTS) --out $(FIGURES)

smoke:
	uv run --frozen python -m torchsim.sim.sweep experiments/e1_happy.toml --out $(SMOKE_DIR)/e1_happy --workers $(WORKERS) --seeds $(SMOKE_SEEDS)
	uv run --frozen python -m torchsim.sim.sweep experiments/e2_epoch_length.toml --out $(SMOKE_DIR)/e2_epoch_length --workers $(WORKERS) --seeds $(SMOKE_SEEDS)
	uv run --frozen python -m torchsim.sim.sweep experiments/e3a_failures.toml --out $(SMOKE_DIR)/e3a_failures --workers $(WORKERS) --seeds $(SMOKE_SEEDS)
	uv run --frozen python -m torchsim.sim.sweep experiments/e5_overhead.toml --out $(SMOKE_DIR)/e5_overhead --workers $(WORKERS) --seeds 1
	uv run --frozen python experiments/build_figures.py --results $(SMOKE_DIR) --out $(SMOKE_DIR)/figures

all: test experiments stretch figures

finality-gated:
	uv run --frozen python experiments/run_finality_gated_comparison.py --config experiments/finality_gated_comparison.toml --out $(RESULTS)/finality_gated_comparison --workers $(WORKERS)

.PHONY: matched matched-figures
matched:
	uv run --frozen python experiments/run_matched_handoff.py

matched-figures:
	uv run --frozen python experiments/build_matched_figures.py --compile

.PHONY: throughput
throughput:
	uv run --frozen python experiments/run_throughput.py

.PHONY: prolonged-throughput
prolonged-throughput:
	uv run --frozen python experiments/run_prolonged_throughput.py

.PHONY: large-epoch-capacity
large-epoch-capacity:
	uv run --frozen python experiments/run_large_epoch_capacity.py

.PHONY: reference-check
reference-check:
	uv run --frozen python experiments/check_reference_results.py
