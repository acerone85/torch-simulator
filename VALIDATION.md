# Standalone validation

Validated on 30 November 2026 with CPython 3.12.16 and the frozen `uv.lock`.
The simulator has its own `.venv`; no manuscript environment or PYTHONPATH is used.
The committed files are also checked from an exported source tree without `.git`,
local caches, a project environment or manuscript files.

- Full suite: **361 passed, 2 skipped**. The skips are optional round-trip checks
  requiring historical E1/E3/E4 sweep summaries that were not supplied in the
  source checkout. Unit, replay, timed and property tests otherwise passed.
- Strict mypy: **no issues in 95 source files**.
- `torch`, `diem` and `b0` CLIs: each ran 100 views with 16-validator committees
  (32 total nodes for the rotating protocols) and produced finalised payloads.
- `experiments/check_reference_results.py`: **all 12 cases match** the saved
  reference measurements within tight numerical tolerance. It checks healthy
  and 10-second-stall finality at 1000 ms pacing, 120-second-stall finality at
  200 ms pacing, and unpaced healthy saturated throughput at epoch parameter 5,
  for each of the three protocols. Prolonged-stall certification/finalisation
  counts and inclusion backlogs also match. These are selected reruns, not a
  rerun of every full sweep.
- Python-only plot/table regeneration: passed using bundled results and matrix.
- Optional `--compile`: plot-only PDF compiled with standard LaTeX/PGFPlots,
  without manuscript sources, classes or bibliography builds.
- All imported protocol-core and test files match the source worktree byte for
  byte. Standalone changes remove paper-section generation and update commands,
  documentation, provenance mapping and the reference-check helper. The legacy
  comparison runner now tolerates missing Git metadata in source archives.

Reproduce the checks from the repository root:

```sh
uv sync --frozen --dev
uv run --frozen pytest
uv run --frozen mypy
uv run --frozen python experiments/check_reference_results.py
uv run --frozen python experiments/build_matched_figures.py
# Optional, with pdflatex and PGFPlots installed:
uv run --frozen python experiments/build_matched_figures.py --compile
```

Reference results and their original metadata are preserved; new validation
outputs go under ignored `results/smoke/` or `figures/matched/`.
