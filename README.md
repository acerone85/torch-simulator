# Torch Simulator (`torchsim`)

Deterministic discrete-event and scripted-replay simulator for the **Torch** pipelined epoch-handoff overlay over Fast-HotStuff (FHS), static Fast-HotStuff (`B0`), and the finality-gated drain baseline (`B1`).

All three protocols run on a single zero-I/O protocol core driven either by a scripted replay harness (for exact step-by-step schedule verification) or by a deterministic timed discrete-event engine (for WAN experiments, invariant checking, and liveness testing).

## Requirements

- **Python 3.12+**
- **[`uv`](https://docs.astral.sh/uv/)** for environment and task management
- **Zero runtime third-party dependencies**: the protocol core, discrete-event engine, WAN delay model, message/byte accountant, trace collector, bootstrap statistics, sweep runner, and figure/table builder all use the Python 3.12+ standard library exclusively.
- Development dependencies (`pytest`, `mypy`, `hypothesis`) are managed via `pyproject.toml` and `uv.lock`.

## Quickstart

```bash
# Sync development tools (pytest, mypy, hypothesis)
uv sync --dev

# Run the full test suite (unit, replay, timed, property) and strict mypy type-checking
make test

# Run a single deterministic simulation from the CLI
uv run python -m torchsim.run --protocol torch --n 16 --minlen 20 --views 100 --seed 0 --digest

# Fast 2-seed smoke run of all experiment sweeps + figure generation (into results/smoke/)
make smoke WORKERS=8

# Run individual experiment sweeps (full 30-seed configs; override WORKERS as needed)
make e1 WORKERS=8
make e2 WORKERS=8
make e3a WORKERS=8
make e5 WORKERS=8

# Or run all four sweeps and regenerate all summary CSVs and LaTeX/pgfplots outputs
make experiments WORKERS=8
make figures

# Full end-to-end reproduction (tests + experiments + figures)
make all WORKERS=8
```

You can also invoke the sweep runner and figure builder directly:

```bash
uv run python -m torchsim.sim.sweep experiments/e1_happy.toml --out results/e1_happy --workers 8
uv run python experiments/build_figures.py --results results --out figures
```

## Protocol-to-Code Correspondence

Every protocol definition, state-machine rule, overlay action, synchroniser rule, baseline policy, and ablation switch maps directly to a dedicated module and symbol:

| Protocol component | Module | Symbol(s) |
|---|---|---|
| Blocks, `QC`, `AggQC`, `Propose`, `Vote`, `NewView`, `Intent`, canonical BLAKE2b digests | `torchsim/types.py` | `Block`, `QC`, `AggQC`, `Propose`, `Vote`, `NewView`, `Intent`, `digest_of`, `referenced` |
| **Definition 1** — Epoch tags (`src`, `estart`, `tgt`), `B ->qc B'`, snapshot height, tag validation | `torchsim/chain.py` | `source_epoch`, `epoch_start`, `target_epoch`, `snapshot_height`, `derivation_snapshot_height`, `Tree.derive_tags`, `Tree.tags_valid`, `Tree.qc_link`, `Tree.is_attempt`, `Tree.ancestor_at` |
| **Definition 2** — Committee derivation (`Gamma`) and round-robin leader schedule `Leader_e(v)` | `torchsim/gamma.py` | `Committee`, `Committee.leader`, `Gamma.committee`, `PoolGamma`, `TableGamma`, `Committees.of_source`, `Committees.of_target` |
| **QC lexicographic order** `(src(block(qc)), view(qc))` and `qc(j)` selection | `torchsim/chain.py` | `Tree.qc_key`, `Tree.qc_of` |
| **Algorithm 1** — FHS state machine (`on_event`, `on_timeout`, proposing, voting, finalising) | `torchsim/fhs.py` | `Instance.on_event`, `Instance.on_timeout`, `Instance._on_justification`, `Instance._on_proposal`, `Instance._finalise`, `safe_proposal`, `try_finalise`, `qc_witness`, `qc_of_event` |
| **Algorithm 1** — FHS aggregator (QC/NewView/AggQC verification, vote collection, AggQC reconsideration) | `torchsim/fhs.py` | `Aggregator.valid_qc`, `Aggregator.valid_newview`, `Aggregator.valid_aggqc`, `Aggregator.on_vote`, `Aggregator.on_block`, `Aggregator._collects`, `Aggregator._count`, `Aggregator.on_newview` |
| **Algorithm 2** — Torch overlay: instance activation (`NotStarted -> Active`) | `torchsim/torch.py` | `Overlay.start`, `Overlay.route`, `Overlay._activate` |
| **Algorithm 2** — Torch overlay: stop condition (`Active -> Completed`) | `torchsim/torch.py` | `Overlay.route`, `Overlay._complete` |
| **Algorithm 2** — Torch overlay: source-epoch discard for stale `QC`/`AggQC` | `torchsim/torch.py` | `Overlay.route` |
| **Algorithm 2** — Torch overlay: membership output filter & transition-attempt boundary fanout | `torchsim/torch.py` | `Overlay._forward`, `Overlay.timeout` |
| **Algorithm 3** — `SafeProposal` (Algorithm 1 + Def. 1 tags + `src(B) = e` + epoch locking) | `torchsim/torch.py` | `safe_proposal` |
| **Algorithm 3** — `TryFinalise` (finality truncation at snapshot height `estart(B) + M - 2`) | `torchsim/torch.py` | `try_finalise` |
| Node shell (unknown-block parking, leader check, static FHS vs Torch assembly) | `torchsim/node.py` | `Node.handle`, `Node._on_propose`, `Node._on_newview`, `Direct`, `static_node`, `torch_node` |
| Quorum-gated view-change synchroniser (intent timer R1, slow attempt timer, quorum gate R2/R3, Bracha echo R4, pre-activation buffering R6) | `torchsim/sync.py` | `IntentSynchroniser.handle`, `_on_timer`, `_on_intent`, `_observe`, `_check_intents`, `_arm` |
| Exponential-backoff pacemaker (unsynchronised reference for tests) | `torchsim/pacemaker.py` | `ArmTimer`, `Pacemaker`, `BackoffPacemaker.duration` |
| Baseline `B1` finality-gated drain policy (empty blocks above snapshot, `L = M`) | `torchsim/torch.py`, `torchsim/rules.py` | `drain`, `Rules.payload_above_snapshot` |
| Protocol parameters, `T-1c` single-collector variant, and ablation switches | `torchsim/rules.py` | `INFINITY`, `Rules` (`minlen`, `payload_above_snapshot`, `boundary_fanout`, `snapshot_offset`, `epoch_locking`, `truncation`, `stop_offset`, `view_only_qc_order`) |

## Validation Summary

The test suite (`make test`) enforces five validation gates:

- **V1 — Scripted protocol replays (`tests/replay/`)**: Exact step-by-step replays without clocks or randomness, driven by `torchsim/sim/script.py`:
  - `test_fig1a.py`: clean good-case handoff across committees `C_2 -> C_3`.
  - `test_fig1b.py`: delay-induced fork, competing snapshots, and incoming-committee recovery (replayed under both distinct and identical rival incoming committees).
  - `test_fig1c.py`: old-committee retry when the first attempt reaches only one incoming validator.
  - `test_discard.py`: late second attempt where Algorithm 2's source-epoch discard rule decides the outcome.
  - `test_static_fhs.py`: static FHS replay including AggQC view-change recovery.
- **V2 — Online safety & structural invariants (`torchsim/sim/observer.py`, `tests/unit/test_invariants.py`, `tests/property/test_invariants.py`)**: `Invariants` continuously checks five properties during every timed run—(1) pairwise chain-comparable finality across honest nodes, (2) unique snapshot and committee per epoch across all certified attempts, (3) at most one certified block per `(src, view)`, (4) `curView[e] >= view(highQC_e) + 1` at every active honest instance, and (5) post-GST honest delivery within `delta`. Unit tests confirm every fabricated violation triggers an immediate failure; property tests sweep randomised schedules across `withhold` and `mute` failures up to `p = 0.5`.
- **V3 — Static FHS equivalence & baseline cross-checks (`tests/timed/test_torch_matches_b0.py`, `test_happy_path.py`, `test_b1.py`)**: Differential testing verifies that Torch with `minlen = INFINITY` on a single pool yields a trace identical to static FHS (`B0`). Happy-path tests confirm 2-view finality and 1 block/view throughput for `B0`, and exactly 1 empty block per clean handoff for `B1`.
- **V4 — AWS 8-region CloudPing WAN calibration & message accounting (`torchsim/sim/wan.py`, `torchsim/sim/accounting.py`, `tests/unit/test_wan.py`, `tests/unit/test_accounting.py`, `tests/timed/test_sweep.py`)**: Calibrates inter-validator delays to a symmetric 8-region AWS CloudPing RTT matrix (`us-east-1`, `us-west-2`, `eu-west-1`, `eu-central-1`, `ap-northeast-1`, `ap-southeast-1`, `ap-south-1`, `sa-east-1`; 1 ms intra-region RTT, ±10% CRN jitter, identical geographic spread across alternating pools via `pool_size`). End-to-end sweep tests cross-check measured committee traffic against closed-form formulas (`2n` ordinary msgs/view, `n^2` attempt votes, `n(n-1)` extra votes, `n` peak inbound attempt votes, `n(n-1)/M` amortised extra votes/view).
- **V5 — 1,000-handoff post-GST liveness gate (`tests/timed/test_liveness.py`)**: Verifies 1,000 consecutive 100%-disjoint committee rotations with `Watchdog` enabled across `B0`, `B1`, and `Torch` at `p = 0.0` and `p = 0.2` under both `withhold` and `mute` failures and link jitter.

## Directory Layout

```text
.
├── DESIGN.md                       Architecture, modelling assumptions, and implementation notes
├── Makefile                        Reproducible test, sweep, smoke, and figure targets
├── pyproject.toml                  Project metadata, pytest and strict mypy configuration
├── uv.lock                         Pinned development tool versions
├── torchsim/
│   ├── types.py                    Blocks, certificates, messages, canonical BLAKE2b digests
│   ├── chain.py                    Block tree, Definition 1 tags, QC order, binary-lifting ancestry
│   ├── rules.py                    Protocol parameters and ablation switches
│   ├── gamma.py                    Committees, leader schedules, PoolGamma and TableGamma (Def. 2)
│   ├── fhs.py                      Algorithm 1 state machine (Instance) and Aggregator
│   ├── torch.py                    Algorithm 2 Overlay, Algorithm 3 predicates, B1 drain policy
│   ├── pacemaker.py                ArmTimer and exponential-backoff pacemaker
│   ├── sync.py                     Quorum-gated IntentSynchroniser (view-change intents & echo)
│   ├── node.py                     Node shell (parking, validation, Direct / Overlay routers)
│   ├── run.py                      Single-run CLI and simulation builder
│   └── sim/
│       ├── engine.py               Discrete-event priority queue and timer driver
│       ├── network.py              Delay models, GST release, proposal dissemination, accounting hook
│       ├── wan.py                  8-region AWS CloudPing WAN delay matrix with CRN jitter
│       ├── accounting.py           Wire SizeModel and per-view/per-type MessageAccountant
│       ├── crn.py                  Common random numbers via keyed BLAKE2b hashing
│       ├── faults.py               Leader failure wrappers (withhold and mute)
│       ├── workload.py             Exact FIFO arrival queue without per-tx objects
│       ├── scheduler.py            Adversarial delay/hold rules
│       ├── script.py               Clockless scripted replay driver
│       ├── observer.py             Online Invariants checker, Watchdog, and Trace digester
│       ├── traces.py               Block/handoff tables, post-hoc submit-to-final latency, CSV/JSON I/O
│       ├── stats.py                Deterministic bootstrap median CIs and analytic reference formulas
│       ├── sweep_config.py         TOML sweep configuration loader and validator
│       └── sweep.py                Parallel ProcessPoolExecutor sweep runner and aggregator
├── experiments/
│   ├── e1_happy.toml               E1: happy-path boundary profile (n=64, M=100, p=0, AWS-8 WAN)
│   ├── e2_epoch_length.toml        E2: epoch-length sweep (M in {10..1000}, p in {0, 0.1})
│   ├── e3a_failures.toml           E3(a): unreliable views (p in {0..0.3}, withhold & mute)
│   ├── e5_overhead.toml            E5: committee overhead across n in {4, 16, 64, 127, 256}
│   └── build_figures.py            Generates pgfplots CSVs and standalone LNCS .tex snippets
├── results/                        Sweep outputs (runs.csv, summary.csv, overhead.csv, metadata.json)
├── figures/                        Generated CSVs and LaTeX/pgfplots tables & figures
└── tests/
    ├── unit/                       Unit tests for tags, chain, FHS, Torch, WAN, accounting, stats, figures
    ├── replay/                     V1 scripted protocol replays
    ├── timed/                      V3/V4/V5 timed runs, determinism, faults, liveness, sweeps
    └── property/                   V2 randomised schedule invariant tests
```

## Generated Figures and Tables

Running `make figures` reads `results/{e1_happy,e2_epoch_length,e3a_failures,e5_overhead}/` and populates `figures/` with pgfplots-ready CSVs and standalone LNCS-styled `.tex` snippets (requiring `booktabs` for tables and `pgfplots` + `groupplots` for figures):

- `table_cost_per_handoff.{csv,tex}` — Primary per-handoff comparison across `B0`, `B1`, and `Torch` (E1 happy path + E3(a) `p = 0.2` `withhold` and `mute`, analytic vs measured).
- `fig_e1_boundary.{csv,tex}` — E1 boundary profile across view offsets `-20..+20` around the snapshot (saturated payload, finality delay in views, light-load submit-to-final latency).
- `fig_e2_epoch_length.{csv,tex}` — E2 throughput overhead vs `B0` across epoch length `M in {10, 25, 50, 100, 250, 1000}` at `p = 0.0` and `p = 0.1`, with the analytic `1/M` reference curve.
- `fig_e3a_failures.{csv,tex}` — E3(a) finalised payload blocks above snapshot (`Torch`) and empty blocks per handoff (`B1`) vs `p in {0, 0.05, 0.1, 0.2, 0.3}` for `withhold` and `mute` with 95% bootstrap CIs.
- `fig_e3a_latency.{csv,tex}` — E3(a) companion light-load submit-to-final handoff latency vs `p` for `B0`, `B1`, and `Torch`.
- `table_e5_overhead.{csv,tex}` — E5 committee communication overhead and wire bytes across `n in {4, 16, 64, 127, 256}` at `M = 100`.
- `table_e6_shifted.{csv,tex}` — E6 shifted costs derived from E1 and E3(a): finality delay by block position (`B0` vs `Torch`) and rotation latency / committee exposure window from snapshot to activation and retirement (`Torch`, `B1`, and analytically derived `T-deep` adding `+M` views).

## Reproducibility Notes

- **Common Random Numbers (CRN)**: Failed views (`torchsim/sim/faults.py`) and WAN link jitter (`torchsim/sim/wan.py`) are drawn from keyed BLAKE2b hashes (`torchsim/sim/crn.py`) over `(seed, purpose, view/link, counter)`, never from Python's built-in `hash()` or a shared PRNG stream. Identical seeds therefore expose `B0`, `B1`, and `Torch` to the exact same failed views and link delays regardless of `PYTHONHASHSEED` (verified in `tests/timed/test_determinism.py`).
- **Deterministic statistics**: Bootstrap median confidence intervals (`torchsim/sim/stats.py:median_ci`) use a fixed-seed `random.Random(0)` over 2,000 resamples, producing byte-identical summary CSVs on repeated runs.
- **Provenance metadata**: Every sweep writes `metadata.json` containing the full `SweepSpec`, calibrated light-load arrival rates, seed counts, wall-clock runtime, analytic happy-path baselines, and the repository commit SHA (`torchsim/sim/traces.py:git_sha`).

## Diem-style baseline

The separate `diem` protocol uses outgoing-committee drain collectors, a broadcast
epoch-finality proof and synthetic incoming genesis QCs. B1 remains available as
the communication-matched drain ablation. See [DIEM.md](DIEM.md) for the precise
rules, metric interpretation, configurable four-protocol confidence sweep and
validation coverage. Run `make diem` to repeat that sweep.

Payload batching is configurable with `--payload-interval-ms` (timed CLI) or
`payload_interval_ms` (Diem comparison TOML). Payloads are selected at the pacing
deadline; drains remain unpaced. See [DIEM.md](DIEM.md#payload-pacing-experiments)
for the matched zero/200 ms pilots and their finality-observation semantics.
