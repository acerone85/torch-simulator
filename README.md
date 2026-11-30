# Torch simulator

A deterministic Python simulator for committee handoff over Fast-HotStuff (FHS).
This repository is independent of the manuscript: no manuscript checkout,
LaTeX installation, or network service is needed to run the simulations or tests.

## Protocols and model

- `torch`: the Torch protocol, including epoch stretching and boundary vote fanout.
- `finality-gated`: the **Finality-gated** baseline, using empty draining,
  outgoing-committee proof broadcast and synthetic epoch-start QCs over FHS.
- `b0`: static FHS with one committee and no handoff.

The protocol core uses symbolic signatures. The timed simulator models network
message delays, payload pacing and selected message-holding/failure schedules;
it does not model execution, signature-verification costs or bandwidth contention.
`DESIGN.md` describes the original core and ablations; `FINALITY-GATED.md` describes the
Finality-gated baseline and finality evidence. The primary metric is submission
to first collected QC evidence finalising the transaction's block, including
finality by inheritance. It excludes later client notification.

## Terminology

The public protocol names follow the paper: **Torch**, **Finality-gated** and
**static FHS**. Protocol identifiers are `torch`, `finality-gated` and `b0`
throughout commands, configurations and saved results. Python module and function
names use `finality_gated`; class names use `FinalityGated`.

- **Boundary-finalisation proof** (`EpochChange`): the outgoing committee's
  evidence that its last payload block is finalised.
- **Synthetic epoch-start QC**: the certificate constructed locally after
  verifying that proof, as described in Appendix E. Its subject is represented
  internally by an **epoch-start block** (`FinalityGatedTree.epoch_start_block`), with no
  payload or additional execution height. It is not a network proposal.
- `EpochInstalled`: a local event recording acceptance of the proof and
  initialisation of the next epoch; it adds no communication phase.
- `domain`: an internal hash input binding the epoch-start block's identity to
  the chain, epoch and committee; it is not a separate protocol object.
- `Anchor`: a replay-harness starting block, generalising genesis so a test can
  begin at the paper's illustrated schedule. It is not an additional Torch rule.
- `b3` and `t-1c`: diagnostic variants, not alternative names for the
  Finality-gated baseline used in the paper. `Watchdog` is a test progress monitor.

We use **outgoing committee** and **incoming committee**, following the
submitted paper. The **Intent synchroniser**, **execution height**, **minimum
payload interval** and **measurement marker** follow Appendix E's terminology.

## Install and test

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).
Runtime code uses only the Python standard library; the lockfile pins the test
and development dependencies (`pytest`, `hypothesis`, `mypy`).

```sh
uv sync --frozen --dev
uv run --frozen pytest
uv run --frozen mypy
# Equivalent test + type-check target:
make test
```

No sibling repository or PYTHONPATH pointing at another checkout is required.
Source archives work without Git metadata; unavailable provenance is recorded
as `source_commit: "unknown"` and `source_dirty: null`.

## Quick simulations

```sh
uv run --frozen python -m torchsim.run --protocol torch --n 16 --minlen 20 --views 100 --seed 0 --digest
uv run --frozen python -m torchsim.run --protocol finality-gated --n 16 --minlen 20 --views 100 --seed 0 --digest
uv run --frozen python -m torchsim.run --protocol b0 --n 16 --minlen 20 --views 100 --seed 0 --digest
# Compare 12 representative cases with the saved numerical results:
uv run --frozen python experiments/check_reference_results.py
# Small versions of the original experiment sweeps, in results/smoke/:
make smoke WORKERS=2 SMOKE_SEEDS=1
```

Use `uv run --frozen python -m torchsim.run --help` for parameters.
In the rotating comparison the committees are disjoint; static FHS retains one.

## Reproduce the evaluated experiments

Run the following in order from the repository root. The checked-in TOML files
specify parameters, seeds, windows and worker counts. Full sweeps take longer
than smoke checks and overwrite the corresponding reference outputs; use a
separate clone if you want to retain those files unchanged.

```sh
uv run --frozen python experiments/run_matched_handoff.py
uv run --frozen python experiments/run_throughput.py
uv run --frozen python experiments/run_prolonged_throughput.py
uv run --frozen python experiments/run_large_epoch_capacity.py
uv run --frozen python experiments/run_matched_handoff.py --config experiments/healthy_finality_100.toml --out results/healthy_finality_100
uv run --frozen python experiments/run_matched_handoff.py --config experiments/healthy_finality_1000.toml --out results/healthy_finality_1000
uv run --frozen python experiments/run_prolonged_throughput.py --config experiments/prolonged_epoch_100.toml --out results/prolonged_epoch_100
uv run --frozen python experiments/build_matched_figures.py
```

The matched grid uses Torch, Finality-gated and static FHS; payload intervals
0/200/500/1000 ms; finality-loss intervals 0/2/5/10 s; loads 10/30/50/100% of
healthy static-FHS capacity; and three seeds (576 runs). Every selected
transaction must finalise, including after the submission window. A timeout fails
the run rather than silently dropping unfinished transactions. The fixed leader
schedule and observed seed ranges do not establish a general short-stall ranking.

Direct throughput uses the same matched arrivals plus 144 saturated healthy runs
with epoch parameters 5/10/20/50. The prolonged experiment adds 324 runs with
30/60/120 s stalls, 10/50/100% load and common 150 s submission windows, recording
certified/finalised counts, inclusion backlog and latency cohorts. The large-epoch
healthy sweep adds 108 runs at epoch parameters 100/1000/10000. At 10000 it uses
one warmup and two measured epochs; other sizes use three and twenty.

Additional healthy finality measurements at minimum epoch lengths 100 and 1000
are documented in [results/HEALTHY_FINALITY.md](results/HEALTHY_FINALITY.md),
including reproduction commands, all percentile comparisons and cohort scope.

The 100-block-epoch stall illustration uses
`experiments/prolonged_epoch_100.toml` and `results/prolonged_epoch_100/`.
Reproduce it with `uv run --frozen python experiments/run_prolonged_throughput.py
--config experiments/prolonged_epoch_100.toml --out results/prolonged_epoch_100`.
It retains 200 ms pacing, a 120 s stall, 50% reference load and three seeds.

The figure builder also produces `fig_main_overview.tex` (the 100-block stall
comparison, including signed mean finality-latency differences from static FHS)
and `table_healthy_long_epochs.tex` (all 100/1000-block healthy percentile cells).
Both are included in the standalone plot collection. `figure_manifest.json`
records input hashes for all three additional datasets and configurations,
the generator sources, and output hashes for the generated TeX figures/tables.

Useful certification/inclusion counts only transactions on the eventual finalised
chain. Certification during a finality stall is distinct from finalised throughput.
Payload intervals constrain payload construction; empty drains remain unpaced.

`results/` contains the reference CSVs, metadata and validation records, excluding
resumable caches and local logs. Imported-result metadata records the corresponding
code revision in this repository as `simulator_commit`; it does not identify the
historical run commit. Collection-time source fingerprints, network checksums and
configurations are retained. Future runs record their actual checkout as
`source_commit`.
`data/reviewed_accepted_blocks.csv` and its provenance record the accepted block
classifications used to explain example traces; they are not simulator inputs.

The accepted-block event trace is stored as
`results/prolonged_throughput/block_events.csv.gz` to fit the anonymous mirror's
per-file size limit. Gzip compression preserves every CSV byte; its header omits
the filename and timestamp. The prolonged-stall runner writes this format and the
figure generator records the compressed file's checksum. Read it directly with
`torchsim.sim.traces.read_csv`, or stream it with Python's standard library:

```python
import csv
import gzip

with gzip.open("results/prolonged_throughput/block_events.csv.gz", "rt", newline="", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        pass  # Inspect one accepted transaction range at a time.
```

## Network data and optional plots

The evaluated network reads the bundled `data/cloudping_v1_matrix.json`; it does
not contact AWS or CloudPing. The matrix is derived from version 1 of the Zenodo
AWS All-Regions Ping dataset (DOI 10.5281/zenodo.11457020). Its JSON records
archive checksum, filtering, aggregation and conversion assumptions. To rebuild
it independently (optional download):

```sh
uv run --frozen python experiments/derive_cloudping_matrix.py --archive /tmp/cloudping.tgz --download
```

The derivation retains 8997 complete snapshots and excludes 1145 invalid or
incomplete ones. It aggregates directed snapshot averages, symmetrises their
medians, then models one-way delays using half RTT and 10% jitter. Those last
steps are modelling assumptions. The historical `aws8` constants remain
available for older experiments; the primary evaluation uses `cloudping_archive`.

Figure generation reads the bundled results without running simulations. Optional
PDF compilation needs `pdflatex` with PGFPlots and standard LaTeX table packages:

```sh
uv run --frozen python experiments/build_matched_figures.py --compile
# Produces figures/matched/simulation_figures.pdf; no manuscript is needed.
```

Python-only generation produces CSVs, plot/table snippets and an input-hash
manifest. It does not generate manuscript sections or a paper appendix.
`evaluation_sources.bib` records background sources for the model and baseline.

## Layout

- `torchsim/`: protocol core, synchroniser, network and discrete-event engine.
- `experiments/`: runners, TOML configurations, metrics and plot generators.
- `tests/`: unit, schedule replay, timed and property tests.
- `data/`: bundled measured matrix and provenance.
- `results/`: reference results for the evaluated experiment families.
- `figures/`: generated plots and tables; current evaluation outputs are in `matched/`.

Historical code and artifacts are retained in the extracted history. Manuscript
sources, review notes and reviewer correspondence are not included.
