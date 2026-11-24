"""Parallel experiment sweep runner and aggregator (Milestone M4).

    uv run python -m torchsim.sim.sweep experiments/e1_happy.toml --out results/e1_happy
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import time

from torchsim.chain import GENESIS
from torchsim.rules import INFINITY
from torchsim.run import Config, build, make_accountant, make_delay, make_gamma
from torchsim.sim.accounting import MessageAccountant
from torchsim.sim.faults import Form
from torchsim.sim.observer import Invariants, Watchdog
from torchsim.sim.stats import analytic_happy_path, analytic_overhead, median_ci
from torchsim.sim.sweep_config import DelayMode, LoadMode, SweepSpec, effective_handoffs, load_sweep
from torchsim.sim.traces import (
    BlockTraceRow,
    HandoffRow,
    TraceCollector,
    compute_latency_stats,
    git_sha,
    write_csv,
    write_metadata,
)


@dataclass(frozen=True, slots=True)
class RunJob:
    """One deterministic simulation point inside a sweep."""

    protocol: str
    n: int
    minlen: int
    p: float
    failure: Form
    load: LoadMode
    rate: float
    seed: int
    delay_mode: DelayMode
    jitter_frac: float
    tau_factor: float
    capacity: int
    warmup_handoffs: int
    measured_handoffs: int
    max_views_per_handoff: int
    window: int
    record_messages: bool
    record_profile: bool


@dataclass(frozen=True, slots=True)
class ProfilePoint:
    """Per-offset boundary profile summary from one run."""

    protocol: str
    load: str
    seed: int
    offset: int
    payload_tx: float
    finality_delay_views: float
    latency_mean: float | None


@dataclass(frozen=True, slots=True)
class RunSummary:
    """Flat summary row for one completed simulation run."""

    protocol: str
    n: int
    minlen: int
    p: float
    failure: str
    load: str
    rate: float
    seed: int
    delay_mode: str
    delta: float
    tau: float
    wall_s: float
    sim_time: float
    steps: int
    measured_handoffs: int
    measured_views: int
    measured_blocks_final: int
    empty_blocks_per_handoff: float
    handoff_payload_blocks_per_handoff: float
    handoff_payload_tx_per_handoff: float
    surviving_stretch_per_handoff: float
    orphaned_stretch_per_handoff: float
    attempts_per_handoff: float
    rotation_latency_views: float | None
    rotation_latency_time: float | None
    attempt_finality_delay_views: float | None
    stretch_finality_delay_views: float | None
    ordinary_finality_delay_views: float | None
    first_new_finality_delay_views: float | None
    handoff_first_new_final_lag_time: float | None
    finalised_tx_per_view: float
    finalised_tx_per_sec: float
    finalised_blocks_per_view: float
    latency_mean: float | None
    latency_p50: float | None
    latency_p95: float | None
    latency_p99: float | None
    handoff_latency_mean: float | None
    handoff_latency_p50: float | None
    handoff_latency_p95: float | None
    ordinary_committee_msgs_per_view: float | None
    ordinary_committee_bytes_per_view: float | None
    disseminate_msgs_per_view: float | None
    disseminate_bytes_per_view: float | None
    attempt_total_votes_per_attempt: float | None
    attempt_extra_votes_per_attempt: float | None
    attempt_vote_bytes_per_attempt: float | None
    peak_inbound_ordinary_msgs: float | None
    peak_inbound_ordinary_bytes: float | None
    peak_inbound_attempt_msgs: float | None
    peak_inbound_attempt_bytes: float | None
    peak_inbound_attempt_votes: float | None
    amortised_extra_votes_per_view: float | None


def _mean_or_none(vals: Sequence[float]) -> float | None:
    return sum(vals) / len(vals) if vals else None


def _run_job(job: RunJob) -> tuple[RunSummary, tuple[ProfilePoint, ...]]:
    """Execute one simulation job with invariants and watchdog enabled."""
    delay_mode = job.delay_mode
    probe_cfg = Config(
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        seed=job.seed,
        delay_mode=delay_mode,
        jitter_frac=job.jitter_frac,
    )
    _, delta = make_delay(probe_cfg)
    tau = job.tau_factor * delta
    slow = 3.0 * tau
    cap = 64.0 * tau

    cfg = Config(
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        delta=delta,
        tau=tau,
        slow=slow,
        beta=2.0,
        cap=cap,
        rate=job.rate,
        capacity=job.capacity,
        until=1e9,
        seed=job.seed,
        p=job.p,
        failure=job.failure,
        delay_mode=delay_mode,
        jitter_frac=job.jitter_frac,
        sync="intent",
    )

    gamma = make_gamma(cfg)
    collector = TraceCollector(GENESIS, cfg.rules, gamma=gamma)
    invariants = Invariants(GENESIS, cfg.rules)
    max_silence = max(500.0 * delta, 10.0 * cap)
    watchdog = Watchdog(
        GENESIS,
        cfg.rules,
        max_views=job.max_views_per_handoff,
        max_silence=max_silence,
    )
    accountant: MessageAccountant | None = make_accountant(cfg) if job.record_messages else None
    engine = build(cfg, (collector, invariants, watchdog), accountant=accountant)

    total_needed = job.warmup_handoffs + job.measured_handoffs
    sim_limit = (total_needed + 20) * job.minlen * max(50.0 * delta, 20.0 * tau)

    t0 = time.perf_counter()
    if job.protocol == "b0":
        target_height = (total_needed + 2) * job.minlen + 5
        engine.run_until(lambda: collector.finalised_height() >= target_height, limit=sim_limit)
    else:
        engine.run_until(lambda: collector.completed_handoffs() >= total_needed + 2, limit=sim_limit)
    watchdog.check_end(engine.now)
    wall_s = time.perf_counter() - t0

    blocks = collector.block_rows()
    final_blocks = sorted(
        (b for b in blocks if b.on_final_chain and b.final_at is not None and b.final_view is not None),
        key=lambda b: b.height,
    )
    handoffs = collector.handoff_rows()

    summary, profile = _summarise_run(job, delta, tau, wall_s, engine.now, engine.steps, final_blocks, handoffs, accountant)
    return summary, profile


def _summarise_run(
    job: RunJob,
    delta: float,
    tau: float,
    wall_s: float,
    sim_time: float,
    steps: int,
    final_blocks: list[BlockTraceRow],
    handoffs: list[HandoffRow],
    accountant: MessageAccountant | None,
) -> tuple[RunSummary, tuple[ProfilePoint, ...]]:
    M = job.minlen
    warmup = job.warmup_handoffs
    measured = job.measured_handoffs

    if job.protocol == "b0":
        # Align B0 on virtual epoch windows of length M so comparisons share the same horizon.
        start_h = warmup * M
        end_h = (warmup + measured) * M
        window_blocks = [b for b in final_blocks if start_h < b.height <= end_h]
        assert window_blocks, "B0 produced no blocks in measured window"
        prev_blocks = [b for b in final_blocks if b.height <= start_h]
        v_start = prev_blocks[-1].view if prev_blocks else 0
        t_start = prev_blocks[-1].final_at if prev_blocks and prev_blocks[-1].final_at is not None else 0.0
        v_end = window_blocks[-1].view
        t_end = window_blocks[-1].final_at
        assert t_end is not None

        measured_views = max(1, v_end - v_start)
        elapsed_t = max(1e-12, t_end - t_start)
        total_tx = sum(b.payload for b in window_blocks)

        # Virtual "attempt" positions at height % M == M - 1 (same position as Torch attempt).
        attempt_delays = [
            float(b.final_view - b.view)
            for b in window_blocks
            if b.final_view is not None and b.height % M == M - 1
        ]
        ordinary_delays = [
            float(b.final_view - b.view)
            for b in window_blocks
            if b.final_view is not None and b.height % M != M - 1
        ]
        first_delays = [
            float(b.final_view - b.view)
            for b in window_blocks
            if b.final_view is not None and b.height % M == 0
        ]
        virtual_attempt_tx = [float(b.payload) for b in window_blocks if b.height % M == M - 1]
        handoff_blocks_lat = [b for b in window_blocks if b.height % M in (M - 1, 0)]

        lat_all = compute_latency_stats(window_blocks, job.rate) if job.load == "light" else None
        lat_ho = compute_latency_stats(handoff_blocks_lat, job.rate) if job.load == "light" else None

        profile = _b0_profile(job, final_blocks, warmup, measured) if job.record_profile else ()
        msg_stats = _message_metrics(accountant, job.n, M, v_start, v_end) if accountant is not None else {}

        return (
            RunSummary(
                protocol=job.protocol,
                n=job.n,
                minlen=M,
                p=job.p,
                failure=job.failure,
                load=job.load,
                rate=job.rate,
                seed=job.seed,
                delay_mode=job.delay_mode,
                delta=delta,
                tau=tau,
                wall_s=wall_s,
                sim_time=sim_time,
                steps=steps,
                measured_handoffs=measured,
                measured_views=measured_views,
                measured_blocks_final=len(window_blocks),
                empty_blocks_per_handoff=0.0,
                handoff_payload_blocks_per_handoff=(
                    (sum(virtual_attempt_tx) / len(virtual_attempt_tx)) / job.capacity if virtual_attempt_tx else 0.0
                ),
                handoff_payload_tx_per_handoff=(
                    sum(virtual_attempt_tx) / len(virtual_attempt_tx) if virtual_attempt_tx else 0.0
                ),
                surviving_stretch_per_handoff=0.0,
                orphaned_stretch_per_handoff=0.0,
                attempts_per_handoff=0.0,
                rotation_latency_views=None,
                rotation_latency_time=None,
                attempt_finality_delay_views=_mean_or_none(attempt_delays),
                stretch_finality_delay_views=None,
                ordinary_finality_delay_views=_mean_or_none(ordinary_delays),
                first_new_finality_delay_views=_mean_or_none(first_delays),
                handoff_first_new_final_lag_time=None,
                finalised_tx_per_view=total_tx / measured_views,
                finalised_tx_per_sec=total_tx / elapsed_t,
                finalised_blocks_per_view=len(window_blocks) / measured_views,
                latency_mean=lat_all.mean if lat_all is not None else None,
                latency_p50=lat_all.p50 if lat_all is not None else None,
                latency_p95=lat_all.p95 if lat_all is not None else None,
                latency_p99=lat_all.p99 if lat_all is not None else None,
                handoff_latency_mean=lat_ho.mean if lat_ho is not None else None,
                handoff_latency_p50=lat_ho.p50 if lat_ho is not None else None,
                handoff_latency_p95=lat_ho.p95 if lat_ho is not None else None,
                ordinary_committee_msgs_per_view=msg_stats.get("ordinary_committee_msgs_per_view"),
                ordinary_committee_bytes_per_view=msg_stats.get("ordinary_committee_bytes_per_view"),
                disseminate_msgs_per_view=msg_stats.get("disseminate_msgs_per_view"),
                disseminate_bytes_per_view=msg_stats.get("disseminate_bytes_per_view"),
                attempt_total_votes_per_attempt=msg_stats.get("attempt_total_votes_per_attempt"),
                attempt_extra_votes_per_attempt=msg_stats.get("attempt_extra_votes_per_attempt"),
                attempt_vote_bytes_per_attempt=msg_stats.get("attempt_vote_bytes_per_attempt"),
                peak_inbound_ordinary_msgs=msg_stats.get("peak_inbound_ordinary_msgs"),
                peak_inbound_ordinary_bytes=msg_stats.get("peak_inbound_ordinary_bytes"),
                peak_inbound_attempt_msgs=msg_stats.get("peak_inbound_attempt_msgs"),
                peak_inbound_attempt_bytes=msg_stats.get("peak_inbound_attempt_bytes"),
                peak_inbound_attempt_votes=msg_stats.get("peak_inbound_attempt_votes"),
                amortised_extra_votes_per_view=msg_stats.get("amortised_extra_votes_per_view"),
            ),
            profile,
        )

    # Torch / B1: select measured handoffs [warmup .. warmup + measured - 1].
    selected = [h for h in handoffs if warmup <= h.epoch < warmup + measured]
    assert len(selected) == measured, f"expected {measured} handoffs, got {len(selected)}"

    start_epoch = warmup
    end_epoch = warmup + measured - 1
    # Align the measured window so every measured handoff e has both its attempt(e) and
    # first(e + 1) inside the window (so Torch and B1 carry the exact same tx range at light load).
    window_blocks = [
        b
        for b in final_blocks
        if (start_epoch <= b.src <= end_epoch and not (b.src == start_epoch and b.kind == "first"))
        or (b.src == end_epoch + 1 and b.kind == "first")
    ]
    assert window_blocks, "no blocks in measured epochs"
    first_h = window_blocks[0].height
    prev_blocks = [b for b in final_blocks if b.height < first_h]
    v_start = prev_blocks[-1].view if prev_blocks else 0
    t_start = prev_blocks[-1].final_at if prev_blocks and prev_blocks[-1].final_at is not None else 0.0
    v_end = window_blocks[-1].view
    t_end = window_blocks[-1].final_at
    assert t_end is not None

    measured_views = max(1, v_end - v_start)
    elapsed_t = max(1e-12, t_end - t_start)
    total_tx = sum(b.payload for b in window_blocks)

    empty_per_ho = sum(h.empty_final_blocks for h in selected) / measured
    payload_tx_per_ho = sum(h.handoff_finalised_payload for h in selected) / measured
    payload_blk_per_ho = payload_tx_per_ho / job.capacity
    stretch_per_ho = sum(h.surviving_stretch_blocks for h in selected) / measured
    orphan_per_ho = sum(h.orphaned_stretch_blocks for h in selected) / measured
    attempts_per_ho = sum(h.attempts_proposed for h in selected) / measured

    rot_views = [float(h.rotation_latency_views) for h in selected if h.rotation_latency_views is not None]
    rot_time = [float(h.rotation_latency_time) for h in selected if h.rotation_latency_time is not None]
    attempt_delays = [
        float(h.certified_attempt_final_view - h.certified_attempt_view)
        for h in selected
        if h.certified_attempt_final_view is not None and h.certified_attempt_view is not None
    ]
    first_delays = [
        float(h.first_new_final_view - h.first_new_view)
        for h in selected
        if h.first_new_final_view is not None and h.first_new_view is not None
    ]
    first_lags = [
        float(h.first_new_final_at - h.snapshot_proposed_at)
        for h in selected
        if h.first_new_final_at is not None and h.snapshot_proposed_at is not None
    ]
    stretch_delays = [
        float(b.final_view - b.view)
        for b in window_blocks
        if b.final_view is not None and b.above_snapshot and not b.is_attempt
    ]
    ordinary_delays = [
        float(b.final_view - b.view)
        for b in window_blocks
        if b.final_view is not None and b.kind in ("ordinary", "snapshot")
    ]

    # Handoff-window blocks for submit-to-final latency: blocks from snapshot+1 through first_new.
    handoff_window_blocks: list[BlockTraceRow] = []
    ho_by_epoch = {h.epoch: h for h in selected}
    for b in final_blocks:
        ho = ho_by_epoch.get(b.src)
        if ho is not None and b.above_snapshot:
            handoff_window_blocks.append(b)
        prev_ho = ho_by_epoch.get(b.src - 1)
        if prev_ho is not None and b.kind == "first":
            handoff_window_blocks.append(b)

    lat_all = compute_latency_stats(window_blocks, job.rate) if job.load == "light" else None
    lat_ho = compute_latency_stats(handoff_window_blocks, job.rate) if job.load == "light" else None

    profile = _handoff_profile(job, final_blocks, selected) if job.record_profile else ()
    msg_stats = _message_metrics(accountant, job.n, M, v_start, v_end) if accountant is not None else {}

    return (
        RunSummary(
            protocol=job.protocol,
            n=job.n,
            minlen=M,
            p=job.p,
            failure=job.failure,
            load=job.load,
            rate=job.rate,
            seed=job.seed,
            delay_mode=job.delay_mode,
            delta=delta,
            tau=tau,
            wall_s=wall_s,
            sim_time=sim_time,
            steps=steps,
            measured_handoffs=measured,
            measured_views=measured_views,
            measured_blocks_final=len(window_blocks),
            empty_blocks_per_handoff=empty_per_ho,
            handoff_payload_blocks_per_handoff=payload_blk_per_ho,
            handoff_payload_tx_per_handoff=payload_tx_per_ho,
            surviving_stretch_per_handoff=stretch_per_ho,
            orphaned_stretch_per_handoff=orphan_per_ho,
            attempts_per_handoff=attempts_per_ho,
            rotation_latency_views=_mean_or_none(rot_views),
            rotation_latency_time=_mean_or_none(rot_time),
            attempt_finality_delay_views=_mean_or_none(attempt_delays),
            stretch_finality_delay_views=_mean_or_none(stretch_delays),
            ordinary_finality_delay_views=_mean_or_none(ordinary_delays),
            first_new_finality_delay_views=_mean_or_none(first_delays),
            handoff_first_new_final_lag_time=_mean_or_none(first_lags),
            finalised_tx_per_view=total_tx / measured_views,
            finalised_tx_per_sec=total_tx / elapsed_t,
            finalised_blocks_per_view=len(window_blocks) / measured_views,
            latency_mean=lat_all.mean if lat_all is not None else None,
            latency_p50=lat_all.p50 if lat_all is not None else None,
            latency_p95=lat_all.p95 if lat_all is not None else None,
            latency_p99=lat_all.p99 if lat_all is not None else None,
            handoff_latency_mean=lat_ho.mean if lat_ho is not None else None,
            handoff_latency_p50=lat_ho.p50 if lat_ho is not None else None,
            handoff_latency_p95=lat_ho.p95 if lat_ho is not None else None,
            ordinary_committee_msgs_per_view=msg_stats.get("ordinary_committee_msgs_per_view"),
            ordinary_committee_bytes_per_view=msg_stats.get("ordinary_committee_bytes_per_view"),
            disseminate_msgs_per_view=msg_stats.get("disseminate_msgs_per_view"),
            disseminate_bytes_per_view=msg_stats.get("disseminate_bytes_per_view"),
            attempt_total_votes_per_attempt=msg_stats.get("attempt_total_votes_per_attempt"),
            attempt_extra_votes_per_attempt=msg_stats.get("attempt_extra_votes_per_attempt"),
            attempt_vote_bytes_per_attempt=msg_stats.get("attempt_vote_bytes_per_attempt"),
            peak_inbound_ordinary_msgs=msg_stats.get("peak_inbound_ordinary_msgs"),
            peak_inbound_ordinary_bytes=msg_stats.get("peak_inbound_ordinary_bytes"),
            peak_inbound_attempt_msgs=msg_stats.get("peak_inbound_attempt_msgs"),
            peak_inbound_attempt_bytes=msg_stats.get("peak_inbound_attempt_bytes"),
            peak_inbound_attempt_votes=msg_stats.get("peak_inbound_attempt_votes"),
            amortised_extra_votes_per_view=msg_stats.get("amortised_extra_votes_per_view"),
        ),
        profile,
    )


def _profile_from_anchors(
    job: RunJob, final_blocks: list[BlockTraceRow], anchor_views: Sequence[int]
) -> tuple[ProfilePoint, ...]:
    by_view: dict[int, BlockTraceRow] = {b.view: b for b in final_blocks}
    w = job.window
    points: list[ProfilePoint] = []
    for off in range(-w, w + 1):
        matched = [b for av in anchor_views if (b := by_view.get(av + off)) is not None and b.final_view is not None]
        if not matched:
            continue
        payload_mean = sum(b.payload for b in matched) / len(matched)
        delay_mean = sum(b.final_view - b.view for b in matched if b.final_view is not None) / len(matched)
        lat = compute_latency_stats(matched, job.rate) if job.load == "light" else None
        points.append(
            ProfilePoint(
                protocol=job.protocol,
                load=job.load,
                seed=job.seed,
                offset=off,
                payload_tx=payload_mean,
                finality_delay_views=delay_mean,
                latency_mean=lat.mean if lat is not None else None,
            )
        )
    return tuple(points)


def _b0_profile(job: RunJob, final_blocks: list[BlockTraceRow], warmup: int, measured: int) -> tuple[ProfilePoint, ...]:
    M = job.minlen
    by_height = {b.height: b for b in final_blocks}
    anchors = [
        by_height[h].view
        for e in range(warmup, warmup + measured)
        if (h := e * M + M - 2) in by_height
    ]
    return _profile_from_anchors(job, final_blocks, anchors)


def _handoff_profile(
    job: RunJob, final_blocks: list[BlockTraceRow], selected: Sequence[HandoffRow]
) -> tuple[ProfilePoint, ...]:
    anchors = [h.snapshot_view for h in selected if h.snapshot_view is not None]
    return _profile_from_anchors(job, final_blocks, anchors)


def _message_metrics(
    accountant: MessageAccountant, n: int, minlen: int, v_start: int, v_end: int
) -> dict[str, float]:
    rows = [r for r in accountant.rows() if v_start < r.view <= v_end]
    peaks = accountant.peak_inbound_per_view()
    attempt_views = {r.view for r in rows if r.attempt}
    all_views = {r.view for r in rows if r.msg_type in ("Propose", "Vote")}
    ordinary_views = sorted(all_views - attempt_views)
    sorted_attempts = sorted(attempt_views)

    ord_comm_msgs = [
        sum(r.count for r in rows if r.view == v and r.msg_type in ("Propose", "Vote", "NewView", "Intent"))
        for v in ordinary_views
    ]
    ord_comm_bytes = [
        sum(r.bytes for r in rows if r.view == v and r.msg_type in ("Propose", "Vote", "NewView", "Intent"))
        for v in ordinary_views
    ]
    diss_msgs = [sum(r.count for r in rows if r.view == v and r.msg_type == "Disseminate") for v in all_views]
    diss_bytes = [sum(r.bytes for r in rows if r.view == v and r.msg_type == "Disseminate") for v in all_views]

    att_votes = [sum(r.count for r in rows if r.view == v and r.msg_type == "Vote" and r.attempt) for v in sorted_attempts]
    att_vote_bytes = [
        sum(r.bytes for r in rows if r.view == v and r.msg_type == "Vote" and r.attempt) for v in sorted_attempts
    ]
    att_peak_votes = [
        max((r.peak_inbound_msgs for r in rows if r.view == v and r.msg_type == "Vote" and r.attempt), default=0)
        for v in sorted_attempts
    ]

    peak_ord_msgs = [peaks[v][0] for v in ordinary_views if v in peaks]
    peak_ord_bytes = [peaks[v][1] for v in ordinary_views if v in peaks]
    peak_att_msgs = [peaks[v][0] for v in sorted_attempts if v in peaks]
    peak_att_bytes = [peaks[v][1] for v in sorted_attempts if v in peaks]

    out: dict[str, float] = {}
    if ord_comm_msgs:
        out["ordinary_committee_msgs_per_view"] = sum(ord_comm_msgs) / len(ord_comm_msgs)
        out["ordinary_committee_bytes_per_view"] = sum(ord_comm_bytes) / len(ord_comm_bytes)
    if diss_msgs:
        out["disseminate_msgs_per_view"] = sum(diss_msgs) / len(diss_msgs)
        out["disseminate_bytes_per_view"] = sum(diss_bytes) / len(diss_bytes)
    if peak_ord_msgs:
        out["peak_inbound_ordinary_msgs"] = float(max(peak_ord_msgs))
        out["peak_inbound_ordinary_bytes"] = float(max(peak_ord_bytes))
    if sorted_attempts:
        mean_att_votes = sum(att_votes) / len(att_votes)
        extra_votes = mean_att_votes - n
        out["attempt_total_votes_per_attempt"] = mean_att_votes
        out["attempt_extra_votes_per_attempt"] = extra_votes
        out["attempt_vote_bytes_per_attempt"] = sum(att_vote_bytes) / len(att_vote_bytes)
        out["peak_inbound_attempt_msgs"] = float(max(peak_att_msgs))
        out["peak_inbound_attempt_bytes"] = float(max(peak_att_bytes))
        out["peak_inbound_attempt_votes"] = float(max(att_peak_votes))
        out["amortised_extra_votes_per_view"] = extra_votes / minlen
    return out


# ---------------------------------------------------------------------------- sweep orchestration


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """Aggregated across seeds with median and 95% bootstrap CI."""

    protocol: str
    n: int
    minlen: int
    p: float
    failure: str
    load: str
    metric: str
    seeds: int
    median: float
    ci_low: float
    ci_high: float
    mean: float
    p5: float
    p95: float


@dataclass(frozen=True, slots=True)
class ProfileSummaryRow:
    """Aggregated boundary profile across seeds."""

    protocol: str
    load: str
    offset: int
    seeds: int
    payload_median: float
    payload_ci_low: float
    payload_ci_high: float
    delay_median: float
    delay_ci_low: float
    delay_ci_high: float
    latency_median: float | None
    latency_ci_low: float | None
    latency_ci_high: float | None


@dataclass(frozen=True, slots=True)
class OverheadComparisonRow:
    """E5 measured vs analytic overhead per committee size."""

    protocol: str
    n: int
    minlen: int
    measured_ordinary_msgs: float
    analytic_ordinary_msgs: int
    measured_disseminate_msgs: float
    measured_attempt_votes: float | None
    analytic_attempt_votes: int
    measured_extra_votes: float | None
    analytic_extra_votes: int
    measured_peak_inbound_ordinary: float
    analytic_peak_inbound_ordinary: int
    measured_peak_inbound_attempt_votes: float | None
    analytic_peak_inbound_attempt_votes: int
    measured_amortised_extra_per_view: float | None
    analytic_amortised_extra_per_view: float
    measured_ordinary_bytes: float
    measured_attempt_vote_bytes: float | None


_SUMMARY_METRICS: tuple[str, ...] = (
    "empty_blocks_per_handoff",
    "handoff_payload_blocks_per_handoff",
    "handoff_payload_tx_per_handoff",
    "surviving_stretch_per_handoff",
    "orphaned_stretch_per_handoff",
    "attempts_per_handoff",
    "rotation_latency_views",
    "rotation_latency_time",
    "attempt_finality_delay_views",
    "stretch_finality_delay_views",
    "ordinary_finality_delay_views",
    "first_new_finality_delay_views",
    "handoff_first_new_final_lag_time",
    "finalised_tx_per_view",
    "finalised_tx_per_sec",
    "finalised_blocks_per_view",
    "latency_mean",
    "latency_p50",
    "latency_p95",
    "latency_p99",
    "handoff_latency_mean",
    "handoff_latency_p50",
    "handoff_latency_p95",
    "ordinary_committee_msgs_per_view",
    "ordinary_committee_bytes_per_view",
    "disseminate_msgs_per_view",
    "disseminate_bytes_per_view",
    "attempt_total_votes_per_attempt",
    "attempt_extra_votes_per_attempt",
    "attempt_vote_bytes_per_attempt",
    "peak_inbound_ordinary_msgs",
    "peak_inbound_attempt_msgs",
    "peak_inbound_attempt_votes",
    "amortised_extra_votes_per_view",
)


def _calibrate_light_rates(
    spec: SweepSpec, *, workers: int, seeds_override: int | None
) -> dict[tuple[int, int], float]:
    """Design §8: light lambda = light_fraction * B0 saturated rate at max(p)."""
    if "light" not in spec.loads:
        return {}
    max_p = max(spec.p_values)
    cal_seeds = min(5, seeds_override if seeds_override is not None else spec.seeds)
    # Use the worst-case failure mode ("mute" if present, else first) so light stays strictly below saturation.
    cal_failure: Form = "mute" if "mute" in spec.failures else spec.failures[0]

    jobs: list[RunJob] = []
    for n in spec.n_values:
        for M in spec.minlen_values:
            meas = min(15, effective_handoffs(spec, M))
            for s in range(cal_seeds):
                jobs.append(
                    RunJob(
                        protocol="b0",
                        n=n,
                        minlen=M,
                        p=max_p,
                        failure=cal_failure,
                        load="saturated",
                        rate=INFINITY,
                        seed=s,
                        delay_mode=spec.delay_mode,
                        jitter_frac=spec.jitter_frac,
                        tau_factor=spec.tau_factor,
                        capacity=spec.capacity,
                        warmup_handoffs=min(2, spec.warmup_handoffs),
                        measured_handoffs=meas,
                        max_views_per_handoff=spec.max_views_per_handoff,
                        window=spec.window,
                        record_messages=False,
                        record_profile=False,
                    )
                )

    results = _execute_jobs(jobs, workers=workers)
    by_key: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    for summary, _ in results:
        by_key[summary.n, summary.minlen].append(summary.finalised_tx_per_sec)
    return {
        k: spec.light_fraction * (sum(vals) / len(vals))
        for k, vals in by_key.items()
    }


def _execute_jobs(
    jobs: Sequence[RunJob], *, workers: int, progress: bool = False
) -> list[tuple[RunSummary, tuple[ProfilePoint, ...]]]:
    if workers <= 1 or len(jobs) <= 1:
        return [_run_job(j) for j in jobs]
    # Submit longest runs first (largest M, then n, then p) to avoid tail stragglers,
    # while returning results in the caller's exact job order.
    order = sorted(range(len(jobs)), key=lambda i: (jobs[i].minlen, jobs[i].n, jobs[i].p), reverse=True)
    out: list[tuple[RunSummary, tuple[ProfilePoint, ...]] | None] = [None] * len(jobs)
    t0 = time.perf_counter()
    done = 0
    step = max(1, len(jobs) // 10)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futs = {pool.submit(_run_job, jobs[i]): i for i in order}
        for fut in as_completed(futs):
            idx = futs[fut]
            out[idx] = fut.result()
            done += 1
            if progress and (done % step == 0 or done == len(jobs)):
                j = jobs[idx]
                print(
                    f"  [{time.perf_counter() - t0:6.1f}s] {done}/{len(jobs)} "
                    f"({j.protocol} n={j.n} M={j.minlen} p={j.p} {j.failure} {j.load} s={j.seed})",
                    flush=True,
                )
    return [r for r in out if r is not None]


def aggregate_summaries(runs: Sequence[RunSummary]) -> list[SummaryRow]:
    """Compute per-group medians and 95% bootstrap CIs across seeds, plus B0 overhead."""
    grouped: defaultdict[tuple[str, int, int, float, str, str], list[RunSummary]] = defaultdict(list)
    for r in runs:
        grouped[r.protocol, r.n, r.minlen, r.p, r.failure, r.load].append(r)

    # Index B0 baselines by (n, minlen, p, failure, load, seed) for paired relative overhead.
    b0_by_key: dict[tuple[int, int, float, str, str, int], RunSummary] = {
        (r.n, r.minlen, r.p, r.failure, r.load, r.seed): r for r in runs if r.protocol == "b0"
    }

    rows: list[SummaryRow] = []
    for key in sorted(grouped):
        proto, n, minlen, p, failure, load = key
        items = grouped[key]
        for metric in _SUMMARY_METRICS:
            vals = [float(v) for r in items if (v := getattr(r, metric)) is not None and math.isfinite(float(v))]
            if not vals:
                continue
            s = median_ci(vals, seed=0)
            rows.append(
                SummaryRow(
                    protocol=proto,
                    n=n,
                    minlen=minlen,
                    p=p,
                    failure=failure,
                    load=load,
                    metric=metric,
                    seeds=s.n,
                    median=s.median,
                    ci_low=s.ci_low,
                    ci_high=s.ci_high,
                    mean=s.mean,
                    p5=s.p5,
                    p95=s.p95,
                )
            )
        # Paired throughput overhead relative to B0: (b0 - proto) / b0.
        overheads_view: list[float] = []
        overheads_sec: list[float] = []
        for r in items:
            base = b0_by_key.get((r.n, r.minlen, r.p, r.failure, r.load, r.seed))
            if base is not None and base.finalised_tx_per_view > 0.0:
                overheads_view.append((base.finalised_tx_per_view - r.finalised_tx_per_view) / base.finalised_tx_per_view)
            if base is not None and base.finalised_tx_per_sec > 0.0:
                overheads_sec.append((base.finalised_tx_per_sec - r.finalised_tx_per_sec) / base.finalised_tx_per_sec)
        for mname, ovals in (
            ("payload_overhead_vs_b0_view", overheads_view),
            ("payload_overhead_vs_b0_sec", overheads_sec),
        ):
            if ovals:
                s = median_ci(ovals, seed=0)
                rows.append(
                    SummaryRow(
                        protocol=proto,
                        n=n,
                        minlen=minlen,
                        p=p,
                        failure=failure,
                        load=load,
                        metric=mname,
                        seeds=s.n,
                        median=s.median,
                        ci_low=s.ci_low,
                        ci_high=s.ci_high,
                        mean=s.mean,
                        p5=s.p5,
                        p95=s.p95,
                    )
                )
    return rows


def aggregate_profiles(points: Sequence[ProfilePoint]) -> list[ProfileSummaryRow]:
    grouped: defaultdict[tuple[str, str, int], list[ProfilePoint]] = defaultdict(list)
    for pt in points:
        grouped[pt.protocol, pt.load, pt.offset].append(pt)
    rows: list[ProfileSummaryRow] = []
    for (proto, load, offset) in sorted(grouped):
        items = grouped[proto, load, offset]
        ps = median_ci([x.payload_tx for x in items], seed=0)
        ds = median_ci([x.finality_delay_views for x in items], seed=0)
        lvals = [x.latency_mean for x in items if x.latency_mean is not None]
        ls = median_ci(lvals, seed=0) if lvals else None
        rows.append(
            ProfileSummaryRow(
                protocol=proto,
                load=load,
                offset=offset,
                seeds=ps.n,
                payload_median=ps.median,
                payload_ci_low=ps.ci_low,
                payload_ci_high=ps.ci_high,
                delay_median=ds.median,
                delay_ci_low=ds.ci_low,
                delay_ci_high=ds.ci_high,
                latency_median=ls.median if ls is not None else None,
                latency_ci_low=ls.ci_low if ls is not None else None,
                latency_ci_high=ls.ci_high if ls is not None else None,
            )
        )
    return rows


def build_overhead_table(runs: Sequence[RunSummary]) -> list[OverheadComparisonRow]:
    grouped: defaultdict[tuple[str, int, int], list[RunSummary]] = defaultdict(list)
    for r in runs:
        if r.ordinary_committee_msgs_per_view is not None:
            grouped[r.protocol, r.n, r.minlen].append(r)
    rows: list[OverheadComparisonRow] = []
    for (proto, n, minlen) in sorted(grouped):
        items = grouped[proto, n, minlen]
        ana = analytic_overhead(n, minlen)

        def _med(attr: str) -> float | None:
            vals = [float(v) for x in items if (v := getattr(x, attr)) is not None]
            return median_ci(vals, seed=0).median if vals else None

        ord_msgs = _med("ordinary_committee_msgs_per_view")
        ord_bytes = _med("ordinary_committee_bytes_per_view")
        diss_msgs = _med("disseminate_msgs_per_view") or 0.0
        peak_ord = _med("peak_inbound_ordinary_msgs")
        assert ord_msgs is not None and ord_bytes is not None and peak_ord is not None
        rows.append(
            OverheadComparisonRow(
                protocol=proto,
                n=n,
                minlen=minlen,
                measured_ordinary_msgs=ord_msgs,
                analytic_ordinary_msgs=ana.ordinary_committee_msgs,
                measured_disseminate_msgs=diss_msgs,
                measured_attempt_votes=_med("attempt_total_votes_per_attempt"),
                analytic_attempt_votes=ana.attempt_total_votes,
                measured_extra_votes=_med("attempt_extra_votes_per_attempt"),
                analytic_extra_votes=ana.attempt_extra_votes,
                measured_peak_inbound_ordinary=peak_ord,
                analytic_peak_inbound_ordinary=ana.peak_inbound_ordinary,
                measured_peak_inbound_attempt_votes=_med("peak_inbound_attempt_votes"),
                analytic_peak_inbound_attempt_votes=ana.peak_inbound_attempt,
                measured_amortised_extra_per_view=_med("amortised_extra_votes_per_view"),
                analytic_amortised_extra_per_view=ana.amortised_extra_votes_per_view,
                measured_ordinary_bytes=ord_bytes,
                measured_attempt_vote_bytes=_med("attempt_vote_bytes_per_attempt"),
            )
        )
    return rows


def run_sweep(
    spec: SweepSpec,
    out_dir: Path,
    *,
    workers: int = 1,
    seeds_override: int | None = None,
    record_messages: bool | None = None,
    record_profile: bool | None = None,
    progress: bool = False,
) -> tuple[list[RunSummary], list[SummaryRow]]:
    """Run all points in `spec`, write CSV/JSON results to `out_dir`, and return rows."""
    t0 = time.perf_counter()
    seeds = spec.seeds if seeds_override is None else seeds_override
    rec_msgs = ("e5" in spec.name.lower() or "overhead" in spec.name.lower()) if record_messages is None else record_messages
    rec_prof = ("e1" in spec.name.lower() or "happy" in spec.name.lower()) if record_profile is None else record_profile

    light_rates = _calibrate_light_rates(spec, workers=workers, seeds_override=seeds_override)

    jobs: list[RunJob] = []
    for n in spec.n_values:
        for M in spec.minlen_values:
            meas = effective_handoffs(spec, M)
            for p in spec.p_values:
                failures_for_p: Sequence[Form] = (spec.failures[0],) if p == 0.0 else spec.failures
                for failure in failures_for_p:
                    for load in spec.loads:
                        rate = INFINITY if load == "saturated" else light_rates[n, M]
                        for proto in spec.protocols:
                            for seed in range(seeds):
                                jobs.append(
                                    RunJob(
                                        protocol=proto,
                                        n=n,
                                        minlen=M,
                                        p=p,
                                        failure=failure,
                                        load=load,
                                        rate=rate,
                                        seed=seed,
                                        delay_mode=spec.delay_mode,
                                        jitter_frac=spec.jitter_frac,
                                        tau_factor=spec.tau_factor,
                                        capacity=spec.capacity,
                                        warmup_handoffs=spec.warmup_handoffs,
                                        measured_handoffs=meas,
                                        max_views_per_handoff=spec.max_views_per_handoff,
                                        window=spec.window,
                                        record_messages=rec_msgs,
                                        record_profile=rec_prof,
                                    )
                                )

    raw = _execute_jobs(jobs, workers=workers, progress=progress)
    runs = [r for r, _ in raw]
    profiles = [pt for _, pts in raw for pt in pts]
    summaries = aggregate_summaries(runs)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", runs)
    write_csv(out_dir / "summary.csv", summaries)
    if profiles:
        write_csv(out_dir / "boundary_profile.csv", aggregate_profiles(profiles))
    if rec_msgs:
        write_csv(out_dir / "overhead.csv", build_overhead_table(runs))

    analytic_hp = {k: asdict(v) for k, v in analytic_happy_path().items()}
    write_metadata(
        out_dir / "metadata.json",
        {
            "spec": asdict(spec),
            "seeds_run": seeds,
            "total_runs": len(runs),
            "wall_s": round(time.perf_counter() - t0, 3),
            "git_sha": git_sha(),
            "light_rates": {f"n={k[0]},M={k[1]}": v for k, v in light_rates.items()},
            "analytic_happy_path": analytic_hp,
        },
    )
    return runs, summaries


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a TOML experiment sweep.")
    parser.add_argument("config", type=Path, help="Path to experiment TOML file")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for CSV/JSON results")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seeds", type=int, default=None, help="Override seed count (for smoke runs)")
    args = parser.parse_args(argv)

    spec = load_sweep(args.config)
    t0 = time.perf_counter()
    runs, summaries = run_sweep(spec, args.out, workers=args.workers, seeds_override=args.seeds, progress=True)
    wall = time.perf_counter() - t0
    print(f"Sweep {spec.name!r}: {len(runs)} runs, {len(summaries)} summary rows -> {args.out} ({wall:.2f} s)")


if __name__ == "__main__":
    main()
