# Finality-gated handoff baseline

**Finality-gated** is the baseline described in Appendix E.
Its stable internal identifier is `finality-gated`; it runs from genesis over the shared
Fast-HotStuff core. `b0`, `b1`, `torch`, and `t-1c` retain their existing behavior.
Finality-gated uses the same agnostic epoch committee provider and view synchroniser, with
no Torch overlay and no boundary vote fanout.

## Precise block and handoff rules

For configured payload epoch length `M`, epoch `e` has payload execution heights
`e*M+1` through `(e+1)*M`; genesis has execution height zero. Let `H=(e+1)*M`.
A proposal's parent is the block selected by its QC or AggQC.

- When that parent is an epoch-`e` payload below `H`, or the installed epoch-start
  block for epoch `e`, the proposal must be a payload block. It advances execution
  height by one even if it contains zero transactions.
- When the parent is epoch `e`'s boundary payload at `H`, or any of its drain
  successors, the proposal must be a drain. It has zero transaction payload and
  keeps execution height `H`. It still has its own consensus height, view,
  digest, parent, and justification.
- Every real proposal obeys the FHS view/justification and leader checks.
  Draining ends when FHS proves the boundary final, rather than after a fixed
  number of proposals. Both QC and AggQC recovery paths remain available.
- All votes, including drain votes, go to the next **outgoing-committee** leader.
  The collector that learns a QC for `Y`, where `X` is its consecutive-view parent
  in the same old epoch, can finalise `X`. If `X` is the boundary or a drain,
  the boundary is finalised. The collector broadcasts the boundary-to-`Y`
  header chain and `QC(Y)` to every validator. NewViews can carry that QC to a
  later old-committee collector if the original collector withholds its proof.
- A receiver checks each header and justification, old-committee signers and
  quorums, chain continuity, fixed boundary/payload policy, and the consecutive
  finality witness before installing the next epoch.
- The incoming epoch-start block extends the finalised boundary's execution state;
  it excludes the empty suffix. Its deterministic identity binds the chain root,
  epoch, boundary and incoming committee, independently of proof signer subsets.
  It has an unsigned, locally trusted view-0 QC only after proof verification.
  The first incoming payload has execution height `H+1`. Incoming views restart
  at one, and an unavailable first proposer recovers through incoming-committee
  NewViews/AggQCs carrying that synthetic epoch-start QC. Old-committee quorums are no longer needed.

Signatures remain symbolic. This models the Finality-gated baseline
handoff with Fast-HotStuff as the base protocol; FHS remains the base consensus protocol.

## Running the comparison

From the repository root, with Python 3.12+:

```sh
uv sync --frozen --python 3.12
uv run --frozen pytest
uv run --frozen mypy
uv run --frozen python experiments/run_finality_gated_comparison.py --out results/finality_gated_comparison
```

`experiments/finality_gated_comparison.toml` configures protocols, seeds, workers, transaction
capacity, delay model, jitter, committee sizes, epoch lengths, warmup/measurement
windows, offered utilization, view-failure probabilities/forms, burst durations,
and queue observation limits. `--config`, `--seeds`, and `--workers` override defaults.
There are 156 default cases with three seeds, intended as a confidence check.
The runner writes per-case checkpoints keyed by source/configuration fingerprint,
`runs.csv`, bootstrap `summary.csv`, and full configuration/provenance metadata.

## Measurement interpretation

The FIFO workload, AWS latency matrix, intent synchroniser, failure models and
burst scheduler are reused. The burst holds consecutive-view proposals while
permitting certified recovery blocks. It is a controlled finality-lag schedule,
not a simulation of a complete outage. Payload construction, execution and crypto
still take zero modeled time. All protocols see the same absolute offered rate
at each utilization, calibrated against static FHS.

`minlen` means Torch's minimum consensus epoch length for Torch/B1, and the fixed
number of **payload** blocks per epoch for Finality-gated. B1 therefore has fewer payloads
per clean rotation; the implementations intentionally retain their own agreed
boundary rules. Genesis accounting and epoch-local leader/view resets also differ.

Finality-gated block traces retain consensus height for ancestry and epoch-local views;
`FinalityGatedTree.execution_height()` provides the separate payload height. Epoch-start
blocks are local installation observations, not network proposals or payload
blocks. Cross-epoch view-difference metrics are absent for Finality-gated. The trace
adapter's legacy `empty_final_blocks` field counts drains in the accepted proof,
including the terminal certified drain, since these consumed proposal opportunities.
It does not assert that those drains became part of the incoming execution chain.

Latency keeps the existing first `Finalised` observation and FIFO cohort method.
Finality-gated finalises on QC evidence, as required to assemble its boundary-finalisation proof; Torch/B1
retain proposal-triggered finalisation. Healthy collectors process their next
proposal immediately in this zero-processing-time model. Failed leaders can make
those trigger choices matter. Uniform first-evidence instrumentation and tighter
submission cohorts remain a separate measurement refinement; protocol state is
not changed for an advantageous graph.

A queue that does not clear within `observation_s` is recorded with
`queue_cleared=False` and no finite clearance-block count. The run must still
finalise the complete finite transaction cohort and demonstrate ongoing finality.
The limit therefore does not turn sustained overload into a consensus failure.
The `queue_cleared` field must accompany clearance comparisons; absent summary
rows for clearance counts must not be silently treated as zero.

Finality-gated fault draws use `(epoch, local view)` to avoid repeating an identical failed
view schedule after every view-number reset. Seeds couple the experimental input
settings but do not give identical failed-view sequences to global-view protocols.
Per-view byte accounting has not been extended to epoch-local indices: the
comparison records actual network send totals for boundary-finalisation-proof messages instead.

## Validation

`tests/timed/test_finality_gated.py` covers old-committee collectors and broadcasts,
ordinary single-collector routing, fixed execution heights including zero-tx
payloads, variable-length draining, first-proposer recovery, withheld proof
recovery, proof reordering, insufficient signers, invalid finality links,
committee-bound epoch-start identity and signer-subset-independent epoch-start blocks.
Shared online invariants check finalised ancestry, per-epoch/view QC uniqueness,
committee agreement and the high-QC/current-view invariant during the new runs.
The existing Torch/FHS/B1 tests and trace comparisons remain enabled.

### Payload pacing experiments

`Config.payload_interval` / `Rules.payload_interval` sets a minimum interval in
simulated seconds between payload proposals on a branch (default zero). The timed
CLI exposes `--payload-interval-ms`; the comparison TOML exposes
`payload_interval_ms`. This is a minimum interval from the parent payload's proposal
time, not an extra construction delay added after every QC. Network/consensus time
counts toward that interval. Payload timestamps are carried in headers; the
epoch-start block inherits the finalised boundary's timestamp.

At the deadline the proposer selects all available FIFO arrivals, up to capacity.
It reserves its proposal slot while waiting; a view change or retired epoch cancels
the pending proposal. Consensus timers keep running. Normal blocks containing zero
transactions still count as payload blocks and are paced. Finality-gated drains and B1's empty
suffix bypass pacing and retain the last payload timestamp. This models batching,
not CPU execution, serialized bytes, or transaction propagation.

`experiments/pacing_pilot{,_zero}.toml` compare 200 ms and zero intervals over three
seeds, with all four protocols, saturated healthy traffic, 30/75/90% static-FHS
loads, and a 10 s finality-lag burst at 30/75% load. Capacity and offered rates are
recalibrated for each interval. Rates are identical across protocols within one
setting; rates differ between pacing settings. Burst loads avoid the earlier
85%-of-static-FHS sustained Finality-gated overload.

These configs explicitly enable `qc_evidence_finality`: the observer timestamps
finality when a node forms sufficient QC evidence, without waiting for its next
payload proposal. Torch's finality truncation still applies; Finality-gated's empty proof
suffix maps to the boundary payload and never becomes execution ancestry. This
changes observation only, not protocol voting, finality state, or epoch activation.
The original comparison defaults to its legacy proposal-triggered observation.
Do not compare finality numbers across those endpoints without labeling them.

Run from the repository root:

```sh
python experiments/run_finality_gated_comparison.py --config experiments/pacing_pilot_zero.toml --out results/pacing_pilot_zero
python experiments/run_finality_gated_comparison.py --config experiments/pacing_pilot.toml --out results/pacing_pilot_200ms
```

Each output contains per-run values, median summaries, queue-clearance counts, exact
configurations and source hashes. Handoff percentiles retain the original simulator's
block-based cohort selection (Torch/B1: after snapshot through first incoming view
+8; Finality-gated: first nine incoming payloads). These are exploratory handoff comparisons;
a publication evaluation should additionally use identical transaction-submission
windows across protocols.

### Matched transaction-cohort parameter table

`experiments/run_matched_handoff.py` and `experiments/matched_handoff.toml` sweep
payload intervals 0/200/500/1000 ms, imposed finality-loss durations 0/2/5/10 seconds,
and offered loads 10/30/50/100% of calibrated static-FHS capacity. The fixed setting
is 16 validators per disjoint committee, epoch parameter 20, 100 transactions per
payload, the archive-derived latency matrix with 10% jitter, and three seeds. The synchroniser
base timeout is `max(8*delta, payload_interval + 4*delta)` for every protocol so
pacing itself does not cause avoidable timeouts.

Each protocol first reaches its epoch-1 boundary/snapshot with an empty queue and
zero offered transactions. The first collected QC for that boundary establishes
relative time zero, starts deterministic arrivals `tx(k)` at `k/rate`, and arms the
same finality-loss scheduler used by the earlier sweeps. Consensus can continue
with nonconsecutive recovery proposals during the disturbance. This is an isolated
handoff experiment with identical relative arrival streams; absolute startup times
need not match across protocols. It does not model an already backlogged workload.

The measured cohort is exactly the transaction IDs submitted in `(0,30s]`.
Background traffic continues at the configured rate until every selected transaction
has finalised; late finalisation is included, with no survivor filtering. Partial
first/last blocks are sliced by transaction ID before exact transaction quantiles
are computed. Finality means first locally collected sufficient QC evidence,
respecting Torch truncation and mapping Finality-gated drain evidence to the payload boundary.

The table reports the median across seeds of each per-run percentile, rather than
pooling samples across seeds. Load is an offered-rate reference, not each protocol's
observed block fullness. In particular, 100% of static FHS can overload the rotating
protocols; those rows characterize a finite 30-second cohort and must not be described
as steady-state latency. The observation window, timeout cap, grid, and seed count
are configurable. Per-run transaction counts and exact rates are saved in `runs.csv`;
`table.csv`, `TABLE.txt`, checkpoints and metadata record the complete comparison.

```sh
python experiments/run_matched_handoff.py --config experiments/matched_handoff.toml --out results/matched_handoff
```

### Protocols in the paper evaluation

The matched-cohort runner and figure appendix compare Torch, Finality-gated handoff,
and static FHS (`b0`). B1 is retained as a diagnostic implementation and in earlier
confidence sweeps, but does not appear in the current evaluation grid or PDF.
Static FHS starts measurement at the QC for height `2*M-2`; this marker rotates no
committee and changes no consensus rule. Its original committee remains active.
The marker arms the same relative fault duration and transaction stream used for
the rotating protocols. The runner also generates the illustrative first-transaction
trace automatically, including static-FHS epoch/source checks in the tests.

Plot and table generation is independent of manuscript sources. The optional
`simulation_figures.pdf` contains figures only; no manuscript sections or appendix
text are generated. Earlier B1 result snapshots are preserved by Git history.

### Archive-backed evaluation inputs and references

The primary matched evaluation now uses the versioned archive-derived network
model rather than the historical fixed `aws8` constants. Its 64 parameter cells
(576 protocol runs) use payload intervals 0/200/500/1000 ms, loss durations
0/2/5/10 s and loads 10/30/50/100% of freshly calibrated static-FHS capacity.
See `data/cloudping_v1_matrix.json` for complete extraction provenance and
`evaluation_sources.bib` for the data and protocol sources. Earlier numerical
comparisons in this file describe the former network model and are not the current
latency results. The direct-throughput and prolonged-stall runners now measure certification,
finalisation, backlog and latency components; see README.md for reproduction.
