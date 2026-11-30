"""Experiment E4: Byzantine and crashed-leader placement faults (Torch vs T-1c vs B1).

    uv run python experiments/run_e4.py [--out results/e4_byzantine] [--seeds 15]

Compares Torch (`torch`), single-collector Torch without boundary fanout (`t-1c`), and the
B1 payload-suppression ablation (`b1`) across committee sizes `n in (4, 16)` under three
BFT-bounded (`<= f` per committee) silent-Byzantine placement regimes:

1. `worst`: adversary places `f` silent validators at worst-case boundary leader and incoming
   collector positions (`worst_case_faulty`) under AWS 8-region WAN delays.
2. `random`: adversary places `f` silent validators uniformly at random per committee
   (`random_faulty`) under AWS 8-region WAN delays.
3. `collector_lock`: adversary aligns `<= f` silent validators with the round-robin retry
   period (`collector_aligned_faulty`) under both AWS 8-region WAN and constant delays,
   isolating the single-collector withholding/livelock vulnerability of `t-1c`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Final, Literal

_SIM_ROOT = str(Path(__file__).resolve().parent.parent)
if _SIM_ROOT not in sys.path:
    sys.path.insert(0, _SIM_ROOT)

from torchsim.chain import GENESIS
from torchsim.gamma import PoolGamma
from torchsim.run import Config, DelayKind, make_delay, make_gamma
from torchsim.sim.byzantine import (
    collector_aligned_faulty,
    random_faulty,
    run_with_byzantine,
    worst_case_faulty,
)
from torchsim.sim.observer import LivenessStall
from torchsim.sim.stats import median_ci
from torchsim.sim.traces import (
    BlockTraceRow,
    HandoffRow,
    TraceCollector,
    git_sha,
    write_csv,
    write_metadata,
)

type Placement = Literal["worst", "random", "collector_lock"]

PROTOCOLS: Final[tuple[str, ...]] = ("torch", "t-1c", "b1")
PLACEMENTS: Final[tuple[Placement, ...]] = ("worst", "random", "collector_lock")
N_VALUES: Final[tuple[int, ...]] = (4, 16)
TAU_FACTOR: Final[float] = 8.0
CAPACITY: Final[int] = 100


@dataclass(frozen=True, slots=True)
class E4Job:
    """One deterministic E4 simulation configuration."""

    protocol: str
    placement: Placement
    delay_mode: DelayKind
    n: int
    minlen: int
    seed: int
    warmup_handoffs: int
    target_handoffs: int
    max_views: int


@dataclass(frozen=True, slots=True)
class E4RunRow:
    """Flat per-run output row written to `runs.csv`."""

    protocol: str
    placement: str
    delay_mode: str
    n: int
    f: int
    minlen: int
    seed: int
    faulty_count: int
    stalled: bool
    completed_handoffs: int
    measured_handoffs: int
    rotation_latency_views: float | None
    handoff_final_views: float | None
    activation_latency_time: float | None
    handoff_final_time: float | None
    attempts_per_handoff: float | None
    empty_blocks_per_handoff: float | None
    payload_free_views_per_handoff: float | None
    surviving_stretch_per_handoff: float | None
    orphaned_stretch_per_handoff: float | None
    sim_time: float
    steps: int
    wall_s: float


@dataclass(frozen=True, slots=True)
class E4SummaryRow:
    """Aggregated summary row per (placement, delay_mode, n, minlen, protocol)."""

    placement: str
    delay_mode: str
    n: int
    f: int
    minlen: int
    protocol: str
    runs: int
    stalled_runs: int
    stall_rate: float
    completed_handoffs_median: float
    rotation_latency_views_median: float | None
    rotation_latency_views_ci_low: float | None
    rotation_latency_views_ci_high: float | None
    rotation_latency_views_mean: float | None
    handoff_final_views_median: float | None
    handoff_final_views_mean: float | None
    activation_latency_time_median: float | None
    activation_latency_time_ci_low: float | None
    activation_latency_time_ci_high: float | None
    activation_latency_time_mean: float | None
    handoff_final_time_median: float | None
    handoff_final_time_ci_low: float | None
    handoff_final_time_ci_high: float | None
    handoff_final_time_mean: float | None
    attempts_per_handoff_median: float | None
    attempts_per_handoff_mean: float | None
    empty_blocks_per_handoff_median: float | None
    empty_blocks_per_handoff_mean: float | None
    payload_free_views_per_handoff_median: float | None
    payload_free_views_per_handoff_mean: float | None


def _mean_or_none(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _select_faulty(
    placement: Placement,
    gamma: PoolGamma,
    *,
    minlen: int,
    seed: int,
) -> frozenset[int]:
    match placement:
        case "worst":
            return worst_case_faulty(gamma.pools, attempt_view=minlen - 1, minlen=minlen)
        case "random":
            return random_faulty(gamma.pools, seed=seed)
        case "collector_lock":
            return collector_aligned_faulty(gamma.pools, minlen=minlen)


def _payload_free_views(handoff: HandoffRow, final_blocks: Sequence[BlockTraceRow]) -> float | None:
    if handoff.snapshot_view is None or handoff.first_new_view is None:
        return None
    span = handoff.first_new_view - handoff.snapshot_view
    if span <= 0:
        return 0.0
    payload_blocks = sum(
        1
        for b in final_blocks
        if b.on_final_chain
        and b.payload > 0
        and handoff.snapshot_view < b.view <= handoff.first_new_view
    )
    return float(max(0, span - payload_blocks))


def _execute_job(job: E4Job) -> E4RunRow:
    probe = Config(
        protocol=job.protocol,
        n=job.n,
        minlen=job.minlen,
        seed=job.seed,
        delay_mode=job.delay_mode,
    )
    _, delta = make_delay(probe)
    tau = TAU_FACTOR * delta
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
        capacity=CAPACITY,
        until=1e9,
        seed=job.seed,
        delay_mode=job.delay_mode,
        sync="intent",
    )

    gamma = make_gamma(cfg)
    assert isinstance(gamma, PoolGamma)
    faulty = _select_faulty(job.placement, gamma, minlen=job.minlen, seed=job.seed)

    # Secondary collector allows inspecting exact progress if Watchdog halts a stalled run.
    spy = TraceCollector(GENESIS, cfg.rules, gamma=gamma)

    stalled = False
    t0 = time.perf_counter()
    try:
        blocks, handoffs, sim_time, steps = run_with_byzantine(
            cfg,
            faulty,
            target_handoffs=job.target_handoffs,
            warmup_handoffs=job.warmup_handoffs,
            max_views=job.max_views,
            observers=(spy,),
        )
    except LivenessStall:
        stalled = True
        blocks = spy.block_rows()
        handoffs = spy.handoff_rows()
        sim_time = max((b.proposed_at for b in blocks), default=0.0)
        steps = 0
    wall_s = time.perf_counter() - t0

    completed = spy.completed_handoffs()
    f = (job.n - 1) // 3

    if stalled:
        total_attempts = sum(1 for b in blocks if b.is_attempt)
        return E4RunRow(
            protocol=job.protocol,
            placement=job.placement,
            delay_mode=job.delay_mode,
            n=job.n,
            f=f,
            minlen=job.minlen,
            seed=job.seed,
            faulty_count=len(faulty),
            stalled=True,
            completed_handoffs=completed,
            measured_handoffs=0,
            rotation_latency_views=None,
            handoff_final_views=None,
            activation_latency_time=None,
            handoff_final_time=None,
            attempts_per_handoff=float(total_attempts),
            empty_blocks_per_handoff=None,
            payload_free_views_per_handoff=None,
            surviving_stretch_per_handoff=None,
            orphaned_stretch_per_handoff=None,
            sim_time=sim_time,
            steps=steps,
            wall_s=wall_s,
        )

    selected = [
        h for h in handoffs if job.warmup_handoffs <= h.epoch < job.warmup_handoffs + job.target_handoffs
    ]
    final_blocks = [b for b in blocks if b.on_final_chain and b.final_at is not None]

    rot_views = [float(h.rotation_latency_views) for h in selected if h.rotation_latency_views is not None]
    final_views = [
        float(h.first_new_final_view - h.snapshot_view)
        for h in selected
        if h.first_new_final_view is not None and h.snapshot_view is not None
    ]
    act_times = [float(h.rotation_latency_time) for h in selected if h.rotation_latency_time is not None]
    final_times = [
        float(h.first_new_final_at - h.snapshot_proposed_at)
        for h in selected
        if h.first_new_final_at is not None and h.snapshot_proposed_at is not None
    ]
    attempts = [float(h.attempts_proposed) for h in selected]
    empties = [float(h.empty_final_blocks) for h in selected]
    pf_views = [
        v for h in selected if (v := _payload_free_views(h, final_blocks)) is not None
    ]
    surv_stretch = [float(h.surviving_stretch_blocks) for h in selected]
    orph_stretch = [float(h.orphaned_stretch_blocks) for h in selected]

    return E4RunRow(
        protocol=job.protocol,
        placement=job.placement,
        delay_mode=job.delay_mode,
        n=job.n,
        f=f,
        minlen=job.minlen,
        seed=job.seed,
        faulty_count=len(faulty),
        stalled=False,
        completed_handoffs=completed,
        measured_handoffs=len(selected),
        rotation_latency_views=_mean_or_none(rot_views),
        handoff_final_views=_mean_or_none(final_views),
        activation_latency_time=_mean_or_none(act_times),
        handoff_final_time=_mean_or_none(final_times),
        attempts_per_handoff=_mean_or_none(attempts),
        empty_blocks_per_handoff=_mean_or_none(empties),
        payload_free_views_per_handoff=_mean_or_none(pf_views),
        surviving_stretch_per_handoff=_mean_or_none(surv_stretch),
        orphaned_stretch_per_handoff=_mean_or_none(orph_stretch),
        sim_time=sim_time,
        steps=steps,
        wall_s=wall_s,
    )


def _build_jobs(
    *,
    seeds: int,
    warmup_handoffs: int,
    target_handoffs: int,
    max_views: int,
) -> list[E4Job]:
    jobs: list[E4Job] = []
    for n in N_VALUES:
        minlen = n
        for placement in PLACEMENTS:
            delay_modes: tuple[DelayKind, ...] = (
                ("constant", "aws8") if placement == "collector_lock" else ("aws8",)
            )
            for delay_mode in delay_modes:
                seed_count = 1 if delay_mode == "constant" else seeds
                for protocol in PROTOCOLS:
                    for seed in range(seed_count):
                        jobs.append(
                            E4Job(
                                protocol=protocol,
                                placement=placement,
                                delay_mode=delay_mode,
                                n=n,
                                minlen=minlen,
                                seed=seed,
                                warmup_handoffs=warmup_handoffs,
                                target_handoffs=target_handoffs,
                                max_views=max_views,
                            )
                        )
    return jobs


def _summarise_metric(
    values: Sequence[float], *, seed: int = 0
) -> tuple[float | None, float | None, float | None, float | None]:
    if not values:
        return None, None, None, None
    s = median_ci(values, seed=seed)
    return s.median, s.ci_low, s.ci_high, s.mean


def _aggregate(rows: Sequence[E4RunRow]) -> list[E4SummaryRow]:
    groups: dict[tuple[str, str, int, int, str], list[E4RunRow]] = defaultdict(list)
    for row in rows:
        key = (row.placement, row.delay_mode, row.n, row.minlen, row.protocol)
        groups[key].append(row)

    order_placement: dict[str, int] = {p: i for i, p in enumerate(PLACEMENTS)}
    order_proto: dict[str, int] = {p: i for i, p in enumerate(PROTOCOLS)}

    summaries: list[E4SummaryRow] = []
    for key in sorted(
        groups,
        key=lambda k: (order_placement.get(k[0], 99), k[1], k[2], k[3], order_proto.get(k[4], 99)),
    ):
        placement, delay_mode, n, minlen, protocol = key
        grp = groups[key]
        runs = len(grp)
        stalled_runs = sum(1 for r in grp if r.stalled)
        ok = [r for r in grp if not r.stalled]

        comp_med = median_ci([float(r.completed_handoffs) for r in grp], seed=0).median

        rv_med, rv_lo, rv_hi, rv_mean = _summarise_metric(
            [r.rotation_latency_views for r in ok if r.rotation_latency_views is not None]
        )
        fv_med, _, _, fv_mean = _summarise_metric(
            [r.handoff_final_views for r in ok if r.handoff_final_views is not None]
        )
        at_med, at_lo, at_hi, at_mean = _summarise_metric(
            [r.activation_latency_time for r in ok if r.activation_latency_time is not None]
        )
        ft_med, ft_lo, ft_hi, ft_mean = _summarise_metric(
            [r.handoff_final_time for r in ok if r.handoff_final_time is not None]
        )
        att_med, _, _, att_mean = _summarise_metric(
            [r.attempts_per_handoff for r in ok if r.attempts_per_handoff is not None]
        )
        emp_med, _, _, emp_mean = _summarise_metric(
            [r.empty_blocks_per_handoff for r in ok if r.empty_blocks_per_handoff is not None]
        )
        pf_med, _, _, pf_mean = _summarise_metric(
            [r.payload_free_views_per_handoff for r in ok if r.payload_free_views_per_handoff is not None]
        )

        summaries.append(
            E4SummaryRow(
                placement=placement,
                delay_mode=delay_mode,
                n=n,
                f=(n - 1) // 3,
                minlen=minlen,
                protocol=protocol,
                runs=runs,
                stalled_runs=stalled_runs,
                stall_rate=stalled_runs / runs,
                completed_handoffs_median=comp_med,
                rotation_latency_views_median=rv_med,
                rotation_latency_views_ci_low=rv_lo,
                rotation_latency_views_ci_high=rv_hi,
                rotation_latency_views_mean=rv_mean,
                handoff_final_views_median=fv_med,
                handoff_final_views_mean=fv_mean,
                activation_latency_time_median=at_med,
                activation_latency_time_ci_low=at_lo,
                activation_latency_time_ci_high=at_hi,
                activation_latency_time_mean=at_mean,
                handoff_final_time_median=ft_med,
                handoff_final_time_ci_low=ft_lo,
                handoff_final_time_ci_high=ft_hi,
                handoff_final_time_mean=ft_mean,
                attempts_per_handoff_median=att_med,
                attempts_per_handoff_mean=att_mean,
                empty_blocks_per_handoff_median=emp_med,
                empty_blocks_per_handoff_mean=emp_mean,
                payload_free_views_per_handoff_median=pf_med,
                payload_free_views_per_handoff_mean=pf_mean,
            )
        )
    return summaries


def run_e4(
    out_dir: Path,
    *,
    seeds: int = 15,
    warmup_handoffs: int = 2,
    target_handoffs: int = 10,
    max_views: int = 150,
    workers: int | None = None,
) -> tuple[list[E4RunRow], list[E4SummaryRow]]:
    """Execute the full E4 experiment matrix and persist `runs.csv`, `summary.csv`, `metadata.json`."""
    jobs = _build_jobs(
        seeds=seeds,
        warmup_handoffs=warmup_handoffs,
        target_handoffs=target_handoffs,
        max_views=max_views,
    )
    max_workers = workers if workers is not None else max(1, os.cpu_count() or 1)
    t0 = time.perf_counter()

    rows: list[E4RunRow] = []
    if max_workers == 1 or len(jobs) <= 1:
        rows = [_execute_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_execute_job, job) for job in jobs]
            for fut in as_completed(futures):
                rows.append(fut.result())

    wall_s = time.perf_counter() - t0
    rows.sort(key=lambda r: (r.placement, r.delay_mode, r.n, r.minlen, r.protocol, r.seed))
    summaries = _aggregate(rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", rows)
    write_csv(out_dir / "summary.csv", summaries)
    write_metadata(
        out_dir / "metadata.json",
        {
            "experiment": "e4_byzantine",
            "git_sha": git_sha(),
            "python": sys.version,
            "protocols": list(PROTOCOLS),
            "placements": list(PLACEMENTS),
            "n_values": list(N_VALUES),
            "seeds": seeds,
            "warmup_handoffs": warmup_handoffs,
            "target_handoffs": target_handoffs,
            "max_views": max_views,
            "tau_factor": TAU_FACTOR,
            "capacity": CAPACITY,
            "total_runs": len(rows),
            "wall_s": round(wall_s, 3),
        },
    )
    return rows, summaries


def _fmt(val: float | None, digits: int = 3) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/e4_byzantine"))
    parser.add_argument("--seeds", type=int, default=15)
    parser.add_argument("--warmup-handoffs", type=int, default=2)
    parser.add_argument("--target-handoffs", type=int, default=10)
    parser.add_argument("--max-views", type=int, default=150)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)

    rows, summaries = run_e4(
        args.out,
        seeds=args.seeds,
        warmup_handoffs=args.warmup_handoffs,
        target_handoffs=args.target_handoffs,
        max_views=args.max_views,
        workers=args.workers,
    )

    print(f"E4 completed {len(rows)} runs -> {args.out}")
    header = (
        f"{'placement':14s} {'delay':8s} {'n':>2s} {'proto':5s} "
        f"{'stalls':>7s} {'rot_v':>6s} {'act_t':>7s} {'fin_t':>7s} "
        f"{'att':>5s} {'emp':>5s} {'pf_v':>5s}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        stall_str = f"{s.stalled_runs}/{s.runs}"
        print(
            f"{s.placement:14s} {s.delay_mode:8s} {s.n:2d} {s.protocol:5s} "
            f"{stall_str:>7s} {_fmt(s.rotation_latency_views_median, 2):>6s} "
            f"{_fmt(s.activation_latency_time_median, 3):>7s} "
            f"{_fmt(s.handoff_final_time_median, 3):>7s} "
            f"{_fmt(s.attempts_per_handoff_median, 2):>5s} "
            f"{_fmt(s.empty_blocks_per_handoff_median, 2):>5s} "
            f"{_fmt(s.payload_free_views_per_handoff_median, 2):>5s}"
        )


if __name__ == "__main__":
    main()
