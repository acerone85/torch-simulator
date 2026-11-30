# Standalone validation

Validated on 30 November 2026 with CPython 3.12.16 and the frozen `uv.lock`.
The simulator has its own `.venv`; no manuscript environment or PYTHONPATH is used.
A source-only export is also checked without `.git`,
local caches, a project environment or manuscript files.

- Full suite: **368 passed, 2 skipped**. The skips are optional round-trip checks
  requiring historical E1/E3/E4 sweep summaries that were not supplied in the
  source checkout. Unit, replay, timed and property tests otherwise passed.
- Strict mypy: **no issues in 97 source files**.
- `torch`, `finality-gated` and `b0` CLIs: each ran 100 views with 16-validator committees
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
- The accepted-block trace has 13,552,647 uncompressed bytes and is stored in
  2,447,204 gzip bytes (121,346 data rows). Compression is lossless.
  The baseline rename changes only protocol labels and column names: all numeric
  values and row ordering match the previous artifact. Frozen hash namespaces
  preserve block identities and seeded failure schedules across the rename.
  Compressed CSV round-trip, quoting, empty-file and deterministic-header tests pass.
  A fresh three-protocol prolonged-stall smoke run also writes a readable gzip trace.
  All publication files are below the mirror's 8 MB limit.
- Consensus rules and metric definitions are unchanged by these packaging changes.
  Release tooling supports compressed CSVs and source archives without Git metadata.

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

Reference numerical results and collection-time fingerprints are preserved; new validation
outputs go under ignored `results/smoke/` or `figures/matched/`.
