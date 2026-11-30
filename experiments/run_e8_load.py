"""E8: Utilization sweep and post-burst backlog clearance latency.

Quantifies where Torch outperforms the B1 payload-suppression ablation in submit-to-final tail
latency and backlog clearance once arrival utilization exceeds the 50% capacity-spill
threshold and after sustained finality-lag bursts:

1. Regime A (happy-path utilization sweep, ``regime="happy"``):
   - Protocols: ``b0``, ``b1``, ``torch``.
   - ``n = 16``, ``minlen = 20``, ``delay_mode = "aws8"``, ``p = 0.0``, ``capacity = 100``,
     ``warmup = 3``, ``measured = 20``, ``seeds = 10`` (default).
   - Calibrates static FHS (B0) saturated ``tx_per_sec`` capacity ``mu`` first, then sweeps
     ``rho in (0.30, 0.50, 0.65, 0.75, 0.85, 0.90)`` at ``rate = rho * mu``.
   - Measures submit-to-final latency across the aligned measured window and across the
     handoff + post-handoff recovery window (``snapshot_view + 1`` through
     ``first_new_view + 8``) to capture B1's multi-view queuing spill when ``rho > 0.5``.

2. Regime B (post-burst backlog clearance, ``regime="burst"``):
   - Protocols: ``b0``, ``b1``, ``torch``.
   - ``ScheduledNetwork`` with ``alternating_burst_rules`` (``D = 10.0`` s finality-lag burst
     starting at epoch-1 snapshot certification), ``n = 4``, ``minlen = 10``,
     ``delay_mode = "aws8"``, ``capacity = 100``, ``seeds = 10`` (default).
   - Sweeps ``rho in (0.30, 0.50, 0.65, 0.75, 0.85)`` at ``rate = rho * mu_b0_happy`` and
     runs until both backlog clearance and a common post-burst transaction horizon finish.
   - Measures submit-to-final latency over the identical burst-and-drain transaction range,
     full post-burst blocks required to drain the backlog, drain duration, and payload blocks
     finalised above the snapshot during the burst.

Usage:
    uv run python experiments/run_e8_load.py [--out results/e8_load] [--fig-out figures] [--seeds 10]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
import time

_SIM_ROOT = str(Path(__file__).resolve().parent.parent)
if _SIM_ROOT not in sys.path:
    sys.path.insert(0, _SIM_ROOT)

from torchsim.chain import GENESIS, Anchor, Tree, snapshot_height
from torchsim.fhs import Finalised
from torchsim.gamma import Committee, PoolGamma
from torchsim.node import Input, Node, Output, static_node, torch_node
from torchsim.rules import INFINITY, Rules
from torchsim.run import Config, DelayKind, build, make_delay, make_gamma
from torchsim.sim.engine import Engine
from torchsim.sim.observer import Invariants, Watchdog
from torchsim.sim.scheduler import ScheduledNetwork, ScheduleRule, alternating_burst_rules
from torchsim.sim.stats import Summary, median_ci
from torchsim.sim.traces import (
    BlockTraceRow,
    TraceCollector,
    compute_latency_stats,
    git_sha,
    write_csv,
    write_metadata,
)
from torchsim.sim.workload import Workload
from torchsim.sync import IntentSynchroniser, Process
from torchsim.types import Broadcast, Digest, Propose, ValidatorId

PROTOCOLS: tuple[str, ...] = ("b0", "b1", "torch")
HAPPY_RHOS: tuple[float, ...] = (0.30, 0.50, 0.65, 0.75, 0.85, 0.90)
BURST_RHOS: tuple[float, ...] = (0.30, 0.50, 0.65, 0.75, 0.85)

HAPPY_N: int = 16
HAPPY_MINLEN: int = 20
HAPPY_WARMUP: int = 3
HAPPY_MEASURED: int = 20
HAPPY_RECOVERY_TAIL_VIEWS: int = 8
HAPPY_TAU_FACTOR: float = 8.0

BURST_N: int = 4
BURST_MINLEN: int = 10
BURST_DURATION_S: float = 10.0
BURST_TARGET_EPOCH: int = 1
BURST_TAU_FACTOR: float = 3.0
BURST_DRAIN_HORIZON_S: float = 60.0

DEFAULT_CAPACITY: int = 100
DEFAULT_DELAY_MODE: DelayKind = "aws8"
DEFAULT_JITTER_FRAC: float = 0.1


# ---------------------------------------------------------------------------- data records


@dataclass(frozen=True, slots=True)
class HappyJob:
    """One Regime A (happy-path utilization sweep) simulation task."""

    protocol: str
    rho: float
    rate: float
    mu_calibrated: float
    seed: int
    n: int = HAPPY_N
    minlen: int = HAPPY_MINLEN
    warmup: int = HAPPY_WARMUP
    measured: int = HAPPY_MEASURED
    recovery_tail_views: int = HAPPY_RECOVERY_TAIL_VIEWS
    capacity: int = DEFAULT_CAPACITY
    delay_mode: DelayKind = DEFAULT_DELAY_MODE
    jitter_frac: float = DEFAULT_JITTER_FRAC
    tau_factor: float = HAPPY_TAU_FACTOR


@dataclass(frozen=True, slots=True)
class BurstJob:
    """One Regime B (post-burst backlog clearance) simulation task."""

    protocol: str
    rho: float
    rate: float
    mu_calibrated: float
    seed: int
    n: int = BURST_N
    minlen: int = BURST_MINLEN
    duration_s: float = BURST_DURATION_S
    target_epoch: int = BURST_TARGET_EPOCH
    drain_horizon_s: float = BURST_DRAIN_HORIZON_S
    capacity: int = DEFAULT_CAPACITY
    delay_mode: DelayKind = DEFAULT_DELAY_MODE
    jitter_frac: float = DEFAULT_JITTER_FRAC
    tau_factor: float = BURST_TAU_FACTOR


@dataclass(frozen=True, slots=True)
class LoadRunRow:
    """Per-seed measured E8 metrics for either Regime A (happy) or Regime B (burst)."""

    regime: str
    protocol: str
    n: int
    minlen: int
    delay_mode: str
    rho: float
    rate: float
    mu_calibrated: float
    seed: int
    delta: float
    tau: float
    wall_s: float
    sim_time: float
    steps: int
    finalised_tx_per_sec: float | None
    window_mean_s: float | None
    window_p50_s: float | None
    window_p95_s: float | None
    window_p99_s: float | None
    window_tx_count: int | None
    handoff_mean_s: float | None
    handoff_p50_s: float | None
    handoff_p95_s: float | None
    handoff_p99_s: float | None
    handoff_tx_count: int | None
    full_recovery_blocks_per_handoff: float | None
    burst_duration_s: float | None
    burst_payload_blocks: int | None
    blocks_to_drain_backlog: int | None
    total_post_burst_blocks_to_drain: int | None
    drain_time_s: float | None
    drain_mean_s: float | None
    drain_p50_s: float | None
    drain_p95_s: float | None
    drain_p99_s: float | None
    drain_tx_count: int | None


@dataclass(frozen=True, slots=True)
class LoadSummaryRow:
    """Per-`(regime, protocol, rho)` bootstrap summary across seeds."""

    regime: str
    protocol: str
    n: int
    minlen: int
    delay_mode: str
    rho: float
    rate: float
    mu_calibrated: float
    seeds: int
    handoff_mean_s_median: float | None
    handoff_mean_s_ci_low: float | None
    handoff_mean_s_ci_high: float | None
    handoff_p50_s_median: float | None
    handoff_p50_s_ci_low: float | None
    handoff_p50_s_ci_high: float | None
    handoff_p95_s_median: float | None
    handoff_p95_s_ci_low: float | None
    handoff_p95_s_ci_high: float | None
    handoff_p99_s_median: float | None
    handoff_p99_s_ci_low: float | None
    handoff_p99_s_ci_high: float | None
    window_p95_s_median: float | None
    window_p95_s_ci_low: float | None
    window_p95_s_ci_high: float | None
    full_recovery_blocks_median: float | None
    burst_payload_blocks_median: float | None
    blocks_to_drain_backlog_median: float | None
    blocks_to_drain_backlog_ci_low: float | None
    blocks_to_drain_backlog_ci_high: float | None
    blocks_to_drain_backlog_mean: float | None
    drain_time_s_median: float | None
    drain_time_s_ci_low: float | None
    drain_time_s_ci_high: float | None
    drain_mean_s_median: float | None
    drain_mean_s_ci_low: float | None
    drain_mean_s_ci_high: float | None
    drain_p95_s_median: float | None
    drain_p95_s_ci_low: float | None
    drain_p95_s_ci_high: float | None
    drain_p99_s_median: float | None
    drain_p99_s_ci_low: float | None
    drain_p99_s_ci_high: float | None


# ---------------------------------------------------------------------------- lightweight drain observer


class _DrainTracker:
    """O(1)-amortised observer detecting when post-GST backlog clears and tracking max final cum."""

    def __init__(self, root: Anchor, rules: Rules, burst_end: float, capacity: int) -> None:
        self._rules = rules
        self._tree = Tree(root, rules)
        self._burst_end = burst_end
        self._capacity = capacity
        self._nonfull_heights: dict[Digest, int] = {}
        self._finalised: set[Digest] = set()
        self.drained_height: int | None = None
        self.max_final_cum: int = 0

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        for out in outputs:
            match out:
                case Broadcast(Propose(block)):
                    if block.digest in self._tree:
                        continue
                    d = self._tree.add(block)
                    if now >= self._burst_end and block.payload < self._capacity:
                        h = self._tree.height(d)
                        snap = snapshot_height(block.estart, self._rules.minlen)
                        is_drain = (not self._rules.payload_above_snapshot) and (h > snap)
                        if not is_drain:
                            self._nonfull_heights[d] = h
                case Finalised(_, digest):
                    at: Digest | None = digest
                    while at is not None and at not in self._finalised and at in self._tree:
                        self._finalised.add(at)
                        c = self._tree.cum(at)
                        if c > self.max_final_cum:
                            self.max_final_cum = c
                        if self.drained_height is None and at in self._nonfull_heights:
                            self.drained_height = self._nonfull_heights[at]
                        at = self._tree.parent(at)
                case _:
                    pass


# ---------------------------------------------------------------------------- Regime A helpers


def _calibrate_b0_happy_seed(
    args: tuple[int, int, int, int, int, DelayKind, float, float, int],
) -> float:
    """Run one saturated B0 calibration seed and return finalised `tx_per_sec`."""
    n, minlen, warmup, measured, capacity, delay_mode, jitter_frac, tau_factor, seed = args
    probe = Config(
        protocol="b0",
        n=n,
        minlen=minlen,
        seed=seed,
        delay_mode=delay_mode,
        jitter_frac=jitter_frac,
        capacity=capacity,
    )
    _, delta = make_delay(probe)
    tau = tau_factor * delta
    cap = 64.0 * tau
    cfg = Config(
        protocol="b0",
        n=n,
        minlen=minlen,
        delta=delta,
        tau=tau,
        slow=3.0 * tau,
        beta=2.0,
        cap=cap,
        rate=INFINITY,
        capacity=capacity,
        until=1e9,
        seed=seed,
        p=0.0,
        delay_mode=delay_mode,
        jitter_frac=jitter_frac,
        sync="intent",
    )
    gamma = make_gamma(cfg)
    collector = TraceCollector(GENESIS, cfg.rules, gamma=gamma)
    invariants = Invariants(GENESIS, cfg.rules)
    watchdog = Watchdog(
        GENESIS,
        cfg.rules,
        max_views=200,
        max_silence=max(500.0 * delta, 10.0 * cap),
    )
    engine = build(cfg, (collector, invariants, watchdog))
    target_height = (warmup + measured + 2) * minlen + 5
    sim_limit = (warmup + measured + 20) * minlen * max(50.0 * delta, 20.0 * tau)
    engine.run_until(lambda: collector.finalised_height() >= target_height, limit=sim_limit)
    watchdog.check_end(engine.now)

    final_blocks = sorted(
        (b for b in collector.block_rows() if b.on_final_chain and b.final_at is not None),
        key=lambda b: b.height,
    )
    start_h = warmup * minlen
    end_h = (warmup + measured) * minlen
    window = [b for b in final_blocks if start_h < b.height <= end_h]
    prev = [b for b in final_blocks if b.height <= start_h]
    assert window, "B0 calibration produced no blocks in measured window"
    t_start = prev[-1].final_at if prev and prev[-1].final_at is not None else 0.0
    t_end = window[-1].final_at
    assert t_end is not None
    elapsed = max(1e-12, t_end - t_start)
    return sum(b.payload for b in window) / elapsed


def calibrate_b0_capacity(
    *,
    n: int,
    minlen: int,
    warmup: int = 3,
    measured: int = 20,
    capacity: int = DEFAULT_CAPACITY,
    delay_mode: DelayKind = DEFAULT_DELAY_MODE,
    jitter_frac: float = DEFAULT_JITTER_FRAC,
    tau_factor: float = HAPPY_TAU_FACTOR,
    seeds: int = 5,
    workers: int = 1,
) -> float:
    """Measure mean saturated B0 throughput (`tx_per_sec`) across CRN seeds."""
    tasks = [
        (n, minlen, warmup, measured, capacity, delay_mode, jitter_frac, tau_factor, s)
        for s in range(seeds)
    ]
    if workers <= 1 or len(tasks) <= 1:
        rates = [_calibrate_b0_happy_seed(t) for t in tasks]
    else:
        rates = []
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            for fut in as_completed([pool.submit(_calibrate_b0_happy_seed, t) for t in tasks]):
                rates.append(fut.result())
    return sum(rates) / len(rates)


def run_happy_single(job: HappyJob) -> LoadRunRow:
    """Execute one Regime A happy-path utilization run with invariants and watchdog."""
    probe = Config(
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        seed=job.seed,
        delay_mode=job.delay_mode,
        jitter_frac=job.jitter_frac,
        capacity=job.capacity,
    )
    _, delta = make_delay(probe)
    tau = job.tau_factor * delta
    cap = 64.0 * tau
    cfg = Config(
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        delta=delta,
        tau=tau,
        slow=3.0 * tau,
        beta=2.0,
        cap=cap,
        rate=job.rate,
        capacity=job.capacity,
        until=1e9,
        seed=job.seed,
        p=0.0,
        delay_mode=job.delay_mode,
        jitter_frac=job.jitter_frac,
        sync="intent",
    )

    gamma = make_gamma(cfg)
    collector = TraceCollector(GENESIS, cfg.rules, gamma=gamma)
    invariants = Invariants(GENESIS, cfg.rules)
    watchdog = Watchdog(
        GENESIS,
        cfg.rules,
        max_views=200,
        max_silence=max(500.0 * delta, 10.0 * cap),
    )
    engine = build(cfg, (collector, invariants, watchdog))

    total_needed = job.warmup + job.measured
    sim_limit = (total_needed + 20) * job.minlen * max(50.0 * delta, 20.0 * tau)

    t0 = time.perf_counter()
    if job.protocol == "b0":
        target_height = (total_needed + 2) * job.minlen + 5
        engine.run_until(lambda: collector.finalised_height() >= target_height, limit=sim_limit)
    else:
        engine.run_until(lambda: collector.completed_handoffs() >= total_needed + 2, limit=sim_limit)
    watchdog.check_end(engine.now)
    wall_s = time.perf_counter() - t0

    final_blocks = sorted(
        (b for b in collector.block_rows() if b.on_final_chain and b.final_at is not None),
        key=lambda b: b.height,
    )
    M = job.minlen

    if job.protocol == "b0":
        start_h = job.warmup * M
        end_h = (job.warmup + job.measured) * M
        window_blocks = [b for b in final_blocks if start_h < b.height <= end_h]
        assert window_blocks, "B0 produced no blocks in measured window"
        prev_blocks = [b for b in final_blocks if b.height <= start_h]
        t_start = prev_blocks[-1].final_at if prev_blocks and prev_blocks[-1].final_at is not None else 0.0
        t_end = window_blocks[-1].final_at
        assert t_end is not None

        by_height = {b.height: b for b in final_blocks}
        handoff_blocks: list[BlockTraceRow] = []
        full_rec_counts: list[int] = []
        for e in range(job.warmup, job.warmup + job.measured):
            snap_b = by_height[e * M + M - 2]
            first_b = by_height[(e + 1) * M]
            rec_window = [
                b
                for b in final_blocks
                if snap_b.view < b.view <= first_b.view + job.recovery_tail_views
            ]
            handoff_blocks.extend(rec_window)
            full_rec_counts.append(
                sum(
                    1
                    for b in rec_window
                    if b.view >= first_b.view and b.payload == job.capacity
                )
            )
    else:
        handoffs = collector.handoff_rows()
        selected = [h for h in handoffs if job.warmup <= h.epoch < job.warmup + job.measured]
        assert len(selected) == job.measured, f"expected {job.measured} handoffs, got {len(selected)}"
        start_epoch = job.warmup
        end_epoch = job.warmup + job.measured - 1
        # Align measured window on complete (attempt, first) pairs just like sweep.py.
        window_blocks = [
            b
            for b in final_blocks
            if (start_epoch <= b.src <= end_epoch and not (b.src == start_epoch and b.kind == "first"))
            or (b.src == end_epoch + 1 and b.kind == "first")
        ]
        assert window_blocks, "no blocks in measured epochs"
        first_h = window_blocks[0].height
        prev_blocks = [b for b in final_blocks if b.height < first_h]
        t_start = prev_blocks[-1].final_at if prev_blocks and prev_blocks[-1].final_at is not None else 0.0
        t_end = window_blocks[-1].final_at
        assert t_end is not None

        handoff_blocks = []
        full_rec_counts = []
        for h in selected:
            assert h.snapshot_view is not None and h.first_new_view is not None
            rec_window = [
                b
                for b in final_blocks
                if h.snapshot_view < b.view <= h.first_new_view + job.recovery_tail_views
            ]
            handoff_blocks.extend(rec_window)
            full_rec_counts.append(
                sum(
                    1
                    for b in rec_window
                    if b.view >= h.first_new_view and b.payload == job.capacity
                )
            )

    elapsed = max(1e-12, t_end - t_start)
    tx_per_sec = sum(b.payload for b in window_blocks) / elapsed
    win_lat = compute_latency_stats(window_blocks, job.rate)
    ho_lat = compute_latency_stats(handoff_blocks, job.rate)
    assert win_lat is not None and ho_lat is not None
    full_rec_mean = sum(full_rec_counts) / len(full_rec_counts) if full_rec_counts else 0.0

    return LoadRunRow(
        regime="happy",
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        delay_mode=job.delay_mode,
        rho=job.rho,
        rate=job.rate,
        mu_calibrated=job.mu_calibrated,
        seed=job.seed,
        delta=delta,
        tau=tau,
        wall_s=wall_s,
        sim_time=engine.now,
        steps=engine.steps,
        finalised_tx_per_sec=tx_per_sec,
        window_mean_s=win_lat.mean,
        window_p50_s=win_lat.p50,
        window_p95_s=win_lat.p95,
        window_p99_s=win_lat.p99,
        window_tx_count=win_lat.tx_count,
        handoff_mean_s=ho_lat.mean,
        handoff_p50_s=ho_lat.p50,
        handoff_p95_s=ho_lat.p95,
        handoff_p99_s=ho_lat.p99,
        handoff_tx_count=ho_lat.tx_count,
        full_recovery_blocks_per_handoff=full_rec_mean,
        burst_duration_s=None,
        burst_payload_blocks=None,
        blocks_to_drain_backlog=None,
        total_post_burst_blocks_to_drain=None,
        drain_time_s=None,
        drain_mean_s=None,
        drain_p50_s=None,
        drain_p95_s=None,
        drain_p99_s=None,
        drain_tx_count=None,
    )


# ---------------------------------------------------------------------------- Regime B helpers


def _build_scheduled_engine(
    cfg: Config,
    *,
    gst: float,
    rules: Sequence[ScheduleRule],
    max_views: int,
    max_silence: float,
    track_drain_after: float | None = None,
) -> tuple[Engine, ScheduledNetwork, TraceCollector, Watchdog, _DrainTracker | None]:
    """Construct an `Engine` wired with `ScheduledNetwork`, `TraceCollector`, `Invariants`, `Watchdog`."""
    workload = Workload(cfg.rate, cfg.capacity)
    gamma = make_gamma(cfg)
    nodes: list[Node]
    if cfg.protocol == "b0":
        committee = Committee(tuple(range(cfg.n)))
        nodes = [static_node(me, committee, payload=workload.payload) for me in committee.members]
    else:
        assert isinstance(gamma, PoolGamma)
        nodes = [
            torch_node(me, GENESIS, cfg.rules, gamma, payload=workload.payload)
            for pool in gamma.pools
            for me in pool.members
        ]

    invariants = Invariants(GENESIS, cfg.rules)
    invariants.attach(nodes)
    watchdog = Watchdog(
        GENESIS,
        cfg.rules,
        max_views=max_views,
        gst=gst,
        max_silence=max_silence,
    )
    collector = TraceCollector(GENESIS, cfg.rules, gamma=gamma)
    delay, _ = make_delay(cfg)
    network = ScheduledNetwork(delay, delta=cfg.delta, gst=gst, rules=rules)

    slow = 3.0 * cfg.tau if cfg.slow is None else cfg.slow
    processes: list[Process] = [
        IntentSynchroniser(node, node, tau=cfg.tau, slow=slow, beta=cfg.beta, cap=cfg.cap)
        for node in nodes
    ]
    tracker: _DrainTracker | None = (
        _DrainTracker(GENESIS, cfg.rules, track_drain_after, cfg.capacity)
        if track_drain_after is not None
        else None
    )
    observers = (
        (network, collector, invariants, watchdog, tracker)
        if tracker is not None
        else (network, collector, invariants, watchdog)
    )
    engine = Engine(processes, network, None, observers)
    return engine, network, collector, watchdog, tracker


def _probe_snapshot_certified(
    cfg: Config,
    *,
    target_epoch: int,
    minlen: int,
) -> tuple[float, int]:
    """Find `(certified_at, snapshot_height)` of the target handoff snapshot in a fault-free run."""
    engine, _, collector, watchdog, _ = _build_scheduled_engine(
        cfg,
        gst=0.0,
        rules=(),
        max_views=200,
        max_silence=max(200.0 * cfg.tau, 60.0),
    )
    limit = max(200.0 * cfg.tau, 100.0)
    if cfg.protocol == "b0":
        snap_h = (target_epoch + 1) * minlen - 2
        engine.run_until(lambda: collector.finalised_height() >= snap_h + 2, limit=limit)
        watchdog.check_end(engine.now)
        snap_block = next(
            (b for b in collector.block_rows() if b.height == snap_h and b.certified_at is not None),
            None,
        )
        if snap_block is None or snap_block.certified_at is None:
            raise RuntimeError(f"b0 probe failed to certify virtual snapshot at height {snap_h}")
        return snap_block.certified_at, snap_h

    engine.run_until(lambda: collector.completed_handoffs() >= target_epoch + 1, limit=limit)
    watchdog.check_end(engine.now)
    snap_block = next(
        (
            b
            for b in collector.block_rows()
            if b.src == target_epoch and b.kind == "snapshot" and b.certified_at is not None
        ),
        None,
    )
    if snap_block is None or snap_block.certified_at is None:
        raise RuntimeError(f"{cfg.protocol} probe failed to certify snapshot of epoch {target_epoch}")
    return snap_block.certified_at, snap_block.height


def run_burst_single(job: BurstJob) -> LoadRunRow:
    """Execute one Regime B post-burst backlog clearance run with invariants and watchdog."""
    t0 = time.perf_counter()
    probe_cfg = Config(
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        seed=job.seed,
        delay_mode=job.delay_mode,
        jitter_frac=job.jitter_frac,
        capacity=job.capacity,
        rate=job.rate,
    )
    _, delta = make_delay(probe_cfg)
    tau = job.tau_factor * delta
    cap = 64.0 * tau
    cfg = Config(
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        delta=delta,
        tau=tau,
        slow=3.0 * tau,
        beta=2.0,
        cap=cap,
        rate=job.rate,
        capacity=job.capacity,
        seed=job.seed,
        delay_mode=job.delay_mode,
        jitter_frac=job.jitter_frac,
    )

    burst_start, snap_h = _probe_snapshot_certified(
        cfg,
        target_epoch=job.target_epoch,
        minlen=job.minlen,
    )
    burst_end = burst_start + job.duration_s
    pools = 1 if job.protocol == "b0" else 2
    rules = alternating_burst_rules(burst_start, burst_end, n=job.n, committee_pools=pools)

    max_views = max(250, int(job.duration_s / max(delta, 0.05)) + 200)
    max_silence = max(50.0 * tau, 30.0)
    engine, _, collector, watchdog, tracker = _build_scheduled_engine(
        cfg,
        gst=burst_end,
        rules=rules,
        max_views=max_views,
        max_silence=max_silence,
        track_drain_after=burst_end,
    )
    assert tracker is not None

    target_cum = math.floor(job.rate * (burst_end + job.drain_horizon_s))
    sim_limit = burst_end + max(600.0, job.drain_horizon_s + 200.0)

    def _done() -> bool:
        if tracker.drained_height is None:
            return False
        if tracker.max_final_cum < target_cum:
            return False
        return collector.finalised_height() >= max(tracker.drained_height + 10, snap_h + 70)

    engine.run_until(_done, limit=sim_limit)
    watchdog.check_end(engine.now)
    wall_s = time.perf_counter() - t0

    final_blocks = sorted(
        (b for b in collector.block_rows() if b.on_final_chain and b.final_at is not None),
        key=lambda b: b.height,
    )

    if job.protocol == "b0":
        first_post = next(
            (
                b
                for b in final_blocks
                if b.height >= snap_h + 2 and b.proposed_at >= burst_end - 1e-12
            ),
            None,
        )
        if first_post is None:
            raise RuntimeError(f"b0 failed to finalise post-burst block (seed={job.seed}, rho={job.rho})")
        burst_payload_blocks = sum(
            1 for b in final_blocks if snap_h < b.height < first_post.height and b.payload > 0
        )
    else:
        first_post = next(
            (b for b in final_blocks if b.src == job.target_epoch + 1 and b.kind == "first"),
            None,
        )
        if first_post is None:
            raise RuntimeError(
                f"{job.protocol} failed to finalise first post-burst new-epoch block "
                f"(seed={job.seed}, rho={job.rho})"
            )
        burst_payload_blocks = sum(
            1
            for b in final_blocks
            if b.src == job.target_epoch and b.height > snap_h and b.payload > 0
        )

    post_blocks = [b for b in final_blocks if b.height >= first_post.height]
    drain_idx = next(
        (i for i, b in enumerate(post_blocks) if b.kind != "drain" and b.payload < job.capacity),
        None,
    )
    if drain_idx is None:
        raise RuntimeError(
            f"{job.protocol} failed to clear burst backlog within sim limit "
            f"(seed={job.seed}, rho={job.rho})"
        )

    blocks_to_drain_backlog = sum(
        1 for b in post_blocks[:drain_idx] if b.payload == job.capacity
    )
    drain_block_final = post_blocks[drain_idx].final_at
    assert drain_block_final is not None
    drain_time_s = drain_block_final - burst_end

    # Common arrival horizon [snapshot(1), burst_end + drain_horizon_s]: identical tx range across protocols.
    drain_window_blocks = [
        b for b in final_blocks if b.height > snap_h and (b.cum - b.payload) < target_cum
    ]
    drain_lat = compute_latency_stats(drain_window_blocks, job.rate)
    assert drain_lat is not None

    return LoadRunRow(
        regime="burst",
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        delay_mode=job.delay_mode,
        rho=job.rho,
        rate=job.rate,
        mu_calibrated=job.mu_calibrated,
        seed=job.seed,
        delta=delta,
        tau=tau,
        wall_s=wall_s,
        sim_time=engine.now,
        steps=engine.steps,
        finalised_tx_per_sec=None,
        window_mean_s=None,
        window_p50_s=None,
        window_p95_s=None,
        window_p99_s=None,
        window_tx_count=None,
        handoff_mean_s=None,
        handoff_p50_s=None,
        handoff_p95_s=None,
        handoff_p99_s=None,
        handoff_tx_count=None,
        full_recovery_blocks_per_handoff=None,
        burst_duration_s=job.duration_s,
        burst_payload_blocks=burst_payload_blocks,
        blocks_to_drain_backlog=blocks_to_drain_backlog,
        total_post_burst_blocks_to_drain=drain_idx,
        drain_time_s=drain_time_s,
        drain_mean_s=drain_lat.mean,
        drain_p50_s=drain_lat.p50,
        drain_p95_s=drain_lat.p95,
        drain_p99_s=drain_lat.p99,
        drain_tx_count=drain_lat.tx_count,
    )


# ---------------------------------------------------------------------------- aggregation


def _opt_ci(values: Sequence[float | int | None], *, seed: int) -> Summary | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return median_ci(clean, seed=seed)


def summarise_runs(runs: Sequence[LoadRunRow]) -> list[LoadSummaryRow]:
    """Aggregate `LoadRunRow` records per `(regime, protocol, rho)` using bootstrap CIs."""
    grouped: dict[tuple[str, str, float], list[LoadRunRow]] = defaultdict(list)
    for r in runs:
        grouped[(r.regime, r.protocol, r.rho)].append(r)

    regime_order = {"happy": 0, "burst": 1}
    proto_order = {p: i for i, p in enumerate(PROTOCOLS)}
    keys = sorted(
        grouped,
        key=lambda k: (regime_order.get(k[0], 99), k[2], proto_order.get(k[1], 99), k[1]),
    )

    summaries: list[LoadSummaryRow] = []
    for regime, proto, rho in keys:
        bucket = grouped[(regime, proto, rho)]
        first = bucket[0]

        ho_mean = _opt_ci([r.handoff_mean_s for r in bucket], seed=1)
        ho_p50 = _opt_ci([r.handoff_p50_s for r in bucket], seed=2)
        ho_p95 = _opt_ci([r.handoff_p95_s for r in bucket], seed=3)
        ho_p99 = _opt_ci([r.handoff_p99_s for r in bucket], seed=4)
        win_p95 = _opt_ci([r.window_p95_s for r in bucket], seed=5)
        full_rec = _opt_ci([r.full_recovery_blocks_per_handoff for r in bucket], seed=6)
        b_pay = _opt_ci([r.burst_payload_blocks for r in bucket], seed=7)
        b_drain = _opt_ci([r.blocks_to_drain_backlog for r in bucket], seed=8)
        d_time = _opt_ci([r.drain_time_s for r in bucket], seed=9)
        d_mean = _opt_ci([r.drain_mean_s for r in bucket], seed=10)
        d_p95 = _opt_ci([r.drain_p95_s for r in bucket], seed=11)
        d_p99 = _opt_ci([r.drain_p99_s for r in bucket], seed=12)

        summaries.append(
            LoadSummaryRow(
                regime=regime,
                protocol=proto,
                n=first.n,
                minlen=first.minlen,
                delay_mode=first.delay_mode,
                rho=rho,
                rate=first.rate,
                mu_calibrated=first.mu_calibrated,
                seeds=len(bucket),
                handoff_mean_s_median=ho_mean.median if ho_mean else None,
                handoff_mean_s_ci_low=ho_mean.ci_low if ho_mean else None,
                handoff_mean_s_ci_high=ho_mean.ci_high if ho_mean else None,
                handoff_p50_s_median=ho_p50.median if ho_p50 else None,
                handoff_p50_s_ci_low=ho_p50.ci_low if ho_p50 else None,
                handoff_p50_s_ci_high=ho_p50.ci_high if ho_p50 else None,
                handoff_p95_s_median=ho_p95.median if ho_p95 else None,
                handoff_p95_s_ci_low=ho_p95.ci_low if ho_p95 else None,
                handoff_p95_s_ci_high=ho_p95.ci_high if ho_p95 else None,
                handoff_p99_s_median=ho_p99.median if ho_p99 else None,
                handoff_p99_s_ci_low=ho_p99.ci_low if ho_p99 else None,
                handoff_p99_s_ci_high=ho_p99.ci_high if ho_p99 else None,
                window_p95_s_median=win_p95.median if win_p95 else None,
                window_p95_s_ci_low=win_p95.ci_low if win_p95 else None,
                window_p95_s_ci_high=win_p95.ci_high if win_p95 else None,
                full_recovery_blocks_median=full_rec.median if full_rec else None,
                burst_payload_blocks_median=b_pay.median if b_pay else None,
                blocks_to_drain_backlog_median=b_drain.median if b_drain else None,
                blocks_to_drain_backlog_ci_low=b_drain.ci_low if b_drain else None,
                blocks_to_drain_backlog_ci_high=b_drain.ci_high if b_drain else None,
                blocks_to_drain_backlog_mean=b_drain.mean if b_drain else None,
                drain_time_s_median=d_time.median if d_time else None,
                drain_time_s_ci_low=d_time.ci_low if d_time else None,
                drain_time_s_ci_high=d_time.ci_high if d_time else None,
                drain_mean_s_median=d_mean.median if d_mean else None,
                drain_mean_s_ci_low=d_mean.ci_low if d_mean else None,
                drain_mean_s_ci_high=d_mean.ci_high if d_mean else None,
                drain_p95_s_median=d_p95.median if d_p95 else None,
                drain_p95_s_ci_low=d_p95.ci_low if d_p95 else None,
                drain_p95_s_ci_high=d_p95.ci_high if d_p95 else None,
                drain_p99_s_median=d_p99.median if d_p99 else None,
                drain_p99_s_ci_low=d_p99.ci_low if d_p99 else None,
                drain_p99_s_ci_high=d_p99.ci_high if d_p99 else None,
            )
        )
    return summaries


# ---------------------------------------------------------------------------- LNCS figure builder


def _fmt_csv(value: float | int | str, digits: int = 6) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError(f"refusing to emit non-finite value: {value}")
    if value == 0.0:
        return "0"
    formatted = f"{value:.{digits}f}"
    if digits > 0:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _err_pair(med: float, lo: float, hi: float) -> tuple[float, float]:
    return (max(0.0, med - lo), max(0.0, hi - med))


def build_fig_e8_backlog(
    summaries: Sequence[LoadSummaryRow],
    fig_out_dir: Path,
) -> tuple[Path, Path]:
    """Generate LNCS-ready `fig_e8_backlog.csv` and `fig_e8_backlog.tex`.

    Every cell in `fig_e8_backlog.csv` is finite and non-empty: happy-path rows come first
    (indices `0 .. n_happy - 1`) followed by burst rows (indices `n_happy .. n_happy + n_burst - 1`),
    and pgfplots selects each panel's slice via `skip coords between index`.
    """
    by_key: dict[tuple[str, str, float], LoadSummaryRow] = {
        (s.regime, s.protocol, round(s.rho, 6)): s for s in summaries
    }
    happy_rhos = sorted({round(s.rho, 6) for s in summaries if s.regime == "happy"})
    burst_rhos = sorted({round(s.rho, 6) for s in summaries if s.regime == "burst"})
    if not happy_rhos or not burst_rhos:
        raise ValueError("build_fig_e8_backlog requires both 'happy' and 'burst' summary rows")

    fieldnames = [
        "regime",
        "rho",
        "b0_primary_med",
        "b0_primary_err_minus",
        "b0_primary_err_plus",
        "b1_primary_med",
        "b1_primary_err_minus",
        "b1_primary_err_plus",
        "torch_primary_med",
        "torch_primary_err_minus",
        "torch_primary_err_plus",
        "b0_secondary_med",
        "b1_secondary_med",
        "torch_secondary_med",
    ]

    csv_rows: list[dict[str, str]] = []

    # Panel (a) rows: happy-path handoff-window p95 latency (s); secondary = handoff mean latency (s)
    happy_p95_vals: list[float] = []
    for rho in happy_rhos:
        row: dict[str, str] = {"regime": "happy", "rho": _fmt_csv(rho, 4)}
        for proto in PROTOCOLS:
            s = by_key[("happy", proto, rho)]
            assert (
                s.handoff_p95_s_median is not None
                and s.handoff_p95_s_ci_low is not None
                and s.handoff_p95_s_ci_high is not None
                and s.handoff_mean_s_median is not None
            )
            em, ep = _err_pair(
                s.handoff_p95_s_median,
                s.handoff_p95_s_ci_low,
                s.handoff_p95_s_ci_high,
            )
            row[f"{proto}_primary_med"] = _fmt_csv(s.handoff_p95_s_median, 5)
            row[f"{proto}_primary_err_minus"] = _fmt_csv(em, 5)
            row[f"{proto}_primary_err_plus"] = _fmt_csv(ep, 5)
            row[f"{proto}_secondary_med"] = _fmt_csv(s.handoff_mean_s_median, 5)
            happy_p95_vals.extend((s.handoff_p95_s_ci_low, s.handoff_p95_s_ci_high))
        csv_rows.append(row)

    # Panel (b) rows: post-10 s-burst backlog drain (full blocks); secondary = drain p95 latency (s)
    burst_drain_vals: list[float] = []
    for rho in burst_rhos:
        row = {"regime": "burst", "rho": _fmt_csv(rho, 4)}
        for proto in PROTOCOLS:
            s = by_key[("burst", proto, rho)]
            assert (
                s.blocks_to_drain_backlog_median is not None
                and s.blocks_to_drain_backlog_ci_low is not None
                and s.blocks_to_drain_backlog_ci_high is not None
                and s.drain_p95_s_median is not None
            )
            em, ep = _err_pair(
                s.blocks_to_drain_backlog_median,
                s.blocks_to_drain_backlog_ci_low,
                s.blocks_to_drain_backlog_ci_high,
            )
            row[f"{proto}_primary_med"] = _fmt_csv(s.blocks_to_drain_backlog_median, 3)
            row[f"{proto}_primary_err_minus"] = _fmt_csv(em, 3)
            row[f"{proto}_primary_err_plus"] = _fmt_csv(ep, 3)
            row[f"{proto}_secondary_med"] = _fmt_csv(s.drain_p95_s_median, 4)
            burst_drain_vals.append(s.blocks_to_drain_backlog_ci_high)
        csv_rows.append(row)

    n_happy = len(happy_rhos)
    n_total = len(csv_rows)

    a_ymin = max(0.0, math.floor((min(happy_p95_vals) - 0.025) * 20.0) / 20.0)
    a_ymax = math.ceil((max(happy_p95_vals) + 0.02) * 20.0) / 20.0
    b_ymax = max(100, int(math.ceil((max(burst_drain_vals) * 1.08) / 250.0) * 250))

    happy_sample = by_key[("happy", "torch", happy_rhos[0])]
    burst_sample = by_key[("burst", "torch", burst_rhos[0])]

    tex = "\n".join(
        [
            "% Auto-generated by experiments/run_e8_load.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{groupplot}[",
            "  group style={group size=2 by 1, horizontal sep=1.65cm},",
            "  width=0.43\\textwidth,",
            "  height=4.4cm,",
            "  xmin=0.25, xmax=0.95,",
            "  xtick={0.3,0.5,0.7,0.9},",
            "  xticklabels={0.3,0.5,0.7,0.9},",
            "  xticklabel style={/pgf/number format/fixed},",
            "  yticklabel style={/pgf/number format/fixed},",
            "  scaled y ticks=false,",
            "  xlabel={Utilization $\\rho = \\lambda / \\mu$},",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  title style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, draw=none, fill=none},",
            "  error bars/y dir=both,",
            "  error bars/y explicit,",
            "  error bars/error mark options={rotate=90, mark size=1.8pt, line width=0.6pt},",
            "]",
            "% Panel (a): Happy-path p95 handoff-window latency vs. utilization",
            "\\nextgroupplot[",
            f"  title={{(a) Happy path ($n={happy_sample.n}, M={happy_sample.minlen}$)}},",
            "  ylabel={Handoff p95 (s)},",
            "  yticklabel style={/pgf/number format/fixed, /pgf/number format/fixed zerofill, /pgf/number format/precision=2},",
            f"  ymin={a_ymin:.2f}, ymax={a_ymax:.2f},",
            "  legend columns=3,",
            "  legend to name=leg:e8backlog,",
            "]",
            f"\\draw[gray!70, dotted, line width=0.75pt] (axis cs:0.5,{a_ymin:.2f}) -- (axis cs:0.5,{a_ymax:.2f});",
            f"\\addplot[color=black!65, densely dashed, mark=o, mark size=1.7pt, line width=0.9pt, skip coords between index={{{n_happy}}}{{{n_total}}}] "
            "table[col sep=comma, x=rho, y=b0_primary_med, y error minus=b0_primary_err_minus, y error plus=b0_primary_err_plus] {figures/fig_e8_backlog.csv};",
            "\\addlegendentry{B0 (static FHS)}",
            f"\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=0.95pt, skip coords between index={{{n_happy}}}{{{n_total}}}] "
            "table[col sep=comma, x=rho, y=b1_primary_med, y error minus=b1_primary_err_minus, y error plus=b1_primary_err_plus] {figures/fig_e8_backlog.csv};",
            "\\addlegendentry{B1 (drain)}",
            f"\\addplot[color=blue!75!black, solid, mark=*, mark size=1.7pt, line width=0.95pt, skip coords between index={{{n_happy}}}{{{n_total}}}] "
            "table[col sep=comma, x=rho, y=torch_primary_med, y error minus=torch_primary_err_minus, y error plus=torch_primary_err_plus] {figures/fig_e8_backlog.csv};",
            "\\addlegendentry{Torch}",
            "",
            "% Panel (b): Post-10s-burst backlog clearance (full new-epoch blocks to drain)",
            "\\nextgroupplot[",
            f"  title={{(b) Post-10\\,s burst ($n={burst_sample.n}, M={burst_sample.minlen}$)}},",
            "  ylabel={Full drain blocks},",
            f"  ymin=0, ymax={b_ymax},",
            "]",
            f"\\addplot[color=black!65, densely dashed, mark=o, mark size=1.7pt, line width=0.9pt, skip coords between index={{0}}{{{n_happy}}}] "
            "table[col sep=comma, x=rho, y=b0_primary_med, y error minus=b0_primary_err_minus, y error plus=b0_primary_err_plus] {figures/fig_e8_backlog.csv};",
            f"\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=0.95pt, skip coords between index={{0}}{{{n_happy}}}] "
            "table[col sep=comma, x=rho, y=b1_primary_med, y error minus=b1_primary_err_minus, y error plus=b1_primary_err_plus] {figures/fig_e8_backlog.csv};",
            f"\\addplot[color=blue!75!black, solid, mark=*, mark size=1.7pt, line width=0.95pt, skip coords between index={{0}}{{{n_happy}}}] "
            "table[col sep=comma, x=rho, y=torch_primary_med, y error minus=torch_primary_err_minus, y error plus=torch_primary_err_plus] {figures/fig_e8_backlog.csv};",
            "\\end{groupplot}",
            "\\end{tikzpicture}",
            "\\vspace{2pt}",
            "\\pgfplotslegendfromname{leg:e8backlog}",
            f"\\caption{{E8 utilization sweep and post-burst backlog clearance (AWS-8 WAN, {happy_sample.seeds} seeds, 95\\% bootstrap CIs). "
            "(a) On the happy path, Torch and B1 match closely for $\\rho \\le 0.5$ (vertical dotted line) where B1's first new-epoch block absorbs all displaced transactions; "
            "for $\\rho > 0.5$, B1 saturates and spills a multi-view queuing wave, driving handoff-window p95 latency above Torch. "
            "(b) After a 10\\,s finality-lag burst, Torch carries payload during the burst and drains the backlog alongside B0, whereas B1's empty drain blocks compound at high load.}",
            "\\label{fig:e8-backlog}",
            "\\end{figure}",
            "",
        ]
    )

    fig_out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = fig_out_dir / "fig_e8_backlog.csv"
    tex_path = fig_out_dir / "fig_e8_backlog.tex"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    tex_path.write_text(tex, encoding="utf-8")
    return csv_path, tex_path


# ---------------------------------------------------------------------------- sweep orchestration


def _execute_happy(jobs: Sequence[HappyJob], *, workers: int) -> list[LoadRunRow]:
    if workers <= 1 or len(jobs) <= 1:
        return [run_happy_single(j) for j in jobs]
    out: list[LoadRunRow] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for fut in as_completed([pool.submit(run_happy_single, j) for j in jobs]):
            out.append(fut.result())
    return out


def _execute_burst(jobs: Sequence[BurstJob], *, workers: int) -> list[LoadRunRow]:
    if workers <= 1 or len(jobs) <= 1:
        return [run_burst_single(j) for j in jobs]
    out: list[LoadRunRow] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for fut in as_completed([pool.submit(run_burst_single, j) for j in jobs]):
            out.append(fut.result())
    return out


def run_sweep(
    *,
    out_dir: Path,
    fig_out_dir: Path,
    seeds: int = 10,
    workers: int | None = None,
    happy_rhos: Sequence[float] = HAPPY_RHOS,
    burst_rhos: Sequence[float] = BURST_RHOS,
) -> tuple[list[LoadRunRow], list[LoadSummaryRow], Path, Path]:
    """Run Regime A + Regime B sweeps, write CSV/metadata outputs, and build LNCS figures."""
    t_start = time.perf_counter()
    max_workers = max(1, os.cpu_count() or 1) if workers is None else max(1, workers)

    # Calibrate B0 saturated capacities for Regime A (n=16, M=20) and Regime B (n=4, M=10).
    cal_seeds = min(seeds, 5)
    mu_happy = calibrate_b0_capacity(
        n=HAPPY_N,
        minlen=HAPPY_MINLEN,
        warmup=HAPPY_WARMUP,
        measured=HAPPY_MEASURED,
        capacity=DEFAULT_CAPACITY,
        delay_mode=DEFAULT_DELAY_MODE,
        jitter_frac=DEFAULT_JITTER_FRAC,
        tau_factor=HAPPY_TAU_FACTOR,
        seeds=cal_seeds,
        workers=max_workers,
    )
    mu_burst = calibrate_b0_capacity(
        n=BURST_N,
        minlen=BURST_MINLEN,
        warmup=3,
        measured=20,
        capacity=DEFAULT_CAPACITY,
        delay_mode=DEFAULT_DELAY_MODE,
        jitter_frac=DEFAULT_JITTER_FRAC,
        tau_factor=BURST_TAU_FACTOR,
        seeds=cal_seeds,
        workers=max_workers,
    )

    happy_jobs = [
        HappyJob(
            protocol=proto,
            rho=rho,
            rate=rho * mu_happy,
            mu_calibrated=mu_happy,
            seed=seed,
        )
        for rho in happy_rhos
        for proto in PROTOCOLS
        for seed in range(seeds)
    ]
    burst_jobs = [
        BurstJob(
            protocol=proto,
            rho=rho,
            rate=rho * mu_burst,
            mu_calibrated=mu_burst,
            seed=seed,
        )
        for rho in burst_rhos
        for proto in PROTOCOLS
        for seed in range(seeds)
    ]

    happy_runs = _execute_happy(happy_jobs, workers=max_workers)
    burst_runs = _execute_burst(burst_jobs, workers=max_workers)

    regime_order = {"happy": 0, "burst": 1}
    proto_order = {p: i for i, p in enumerate(PROTOCOLS)}
    all_runs = sorted(
        [*happy_runs, *burst_runs],
        key=lambda r: (regime_order[r.regime], r.rho, proto_order[r.protocol], r.seed),
    )
    summaries = summarise_runs(all_runs)
    total_wall_s = time.perf_counter() - t_start

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", all_runs)
    write_csv(out_dir / "summary.csv", summaries)
    write_metadata(
        out_dir / "metadata.json",
        {
            "experiment": "e8_load",
            "description": "Utilization sweep (happy-path capacity spill) and post-burst backlog clearance",
            "protocols": list(PROTOCOLS),
            "seeds": seeds,
            "workers": max_workers,
            "delay_mode": DEFAULT_DELAY_MODE,
            "capacity": DEFAULT_CAPACITY,
            "regime_a_happy": {
                "n": HAPPY_N,
                "minlen": HAPPY_MINLEN,
                "warmup": HAPPY_WARMUP,
                "measured": HAPPY_MEASURED,
                "recovery_tail_views": HAPPY_RECOVERY_TAIL_VIEWS,
                "tau_factor": HAPPY_TAU_FACTOR,
                "rhos": list(happy_rhos),
                "mu_b0_tx_per_sec": round(mu_happy, 4),
            },
            "regime_b_burst": {
                "n": BURST_N,
                "minlen": BURST_MINLEN,
                "burst_duration_s": BURST_DURATION_S,
                "target_epoch": BURST_TARGET_EPOCH,
                "drain_horizon_s": BURST_DRAIN_HORIZON_S,
                "tau_factor": BURST_TAU_FACTOR,
                "rhos": list(burst_rhos),
                "mu_b0_tx_per_sec": round(mu_burst, 4),
            },
            "total_runs": len(all_runs),
            "wall_s": round(total_wall_s, 3),
            "git_sha": git_sha(),
        },
    )

    csv_path, tex_path = build_fig_e8_backlog(summaries, fig_out_dir)
    return all_runs, summaries, csv_path, tex_path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/e8_load"))
    parser.add_argument("--fig-out", type=Path, default=Path("figures"))
    parser.add_argument("--seeds", type=int, default=10, help="number of CRN seeds per point")
    parser.add_argument("--workers", type=int, default=None, help="worker processes (default: CPU count)")
    args = parser.parse_args(argv)

    _, summaries, fig_csv, fig_tex = run_sweep(
        out_dir=args.out,
        fig_out_dir=args.fig_out,
        seeds=args.seeds,
        workers=args.workers,
    )

    print("=== Regime A: Happy-path utilization sweep (n=16, M=20, AWS-8) ===")
    hdr_a = f"{'rho':>5s} {'proto':5s} {'mean(s)':>8s} {'p50(s)':>8s} {'p95(s)':>8s} {'p99(s)':>8s} {'full_rec':>8s}"
    print(hdr_a)
    print("-" * len(hdr_a))
    for s in summaries:
        if s.regime != "happy":
            continue
        assert (
            s.handoff_mean_s_median is not None
            and s.handoff_p50_s_median is not None
            and s.handoff_p95_s_median is not None
            and s.handoff_p99_s_median is not None
            and s.full_recovery_blocks_median is not None
        )
        print(
            f"{s.rho:5.2f} {s.protocol:5s} "
            f"{s.handoff_mean_s_median:8.4f} {s.handoff_p50_s_median:8.4f} "
            f"{s.handoff_p95_s_median:8.4f} {s.handoff_p99_s_median:8.4f} "
            f"{s.full_recovery_blocks_median:8.2f}"
        )

    print("\n=== Regime B: Post-10s-burst backlog clearance (n=4, M=10, AWS-8) ===")
    hdr_b = (
        f"{'rho':>5s} {'proto':5s} {'burst_pb':>8s} {'drain_blk':>9s} "
        f"{'drain(s)':>8s} {'mean(s)':>8s} {'p95(s)':>8s} {'p99(s)':>8s}"
    )
    print(hdr_b)
    print("-" * len(hdr_b))
    for s in summaries:
        if s.regime != "burst":
            continue
        assert (
            s.burst_payload_blocks_median is not None
            and s.blocks_to_drain_backlog_median is not None
            and s.drain_time_s_median is not None
            and s.drain_mean_s_median is not None
            and s.drain_p95_s_median is not None
            and s.drain_p99_s_median is not None
        )
        print(
            f"{s.rho:5.2f} {s.protocol:5s} "
            f"{s.burst_payload_blocks_median:8.1f} {s.blocks_to_drain_backlog_median:9.1f} "
            f"{s.drain_time_s_median:8.2f} {s.drain_mean_s_median:8.3f} "
            f"{s.drain_p95_s_median:8.3f} {s.drain_p99_s_median:8.3f}"
        )

    print(
        f"\nWrote {args.out / 'runs.csv'}, {args.out / 'summary.csv'}, "
        f"{args.out / 'metadata.json'}, {fig_csv}, {fig_tex}"
    )


if __name__ == "__main__":
    main()
