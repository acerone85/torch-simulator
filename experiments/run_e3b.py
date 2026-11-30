"""E3(b): Sustained finality-lag bursts at the epoch handoff boundary (Milestone M6).

Sweeps adversarial finality-lag burst durations `D in (0, 1, 2, 5, 10, 30)` seconds starting
right at a handoff snapshot for static FHS (`b0`), B1 payload-suppression ablation (`b1`), and Torch
(`torch`), with online safety invariants (`Invariants`), post-GST delivery invariant
(Invariant 5 in `ScheduledNetwork`), and post-GST liveness watchdog (`Watchdog`) enabled.

Usage:
    uv run python experiments/run_e3b.py [--out results/e3b_burst] [--n 4] [--minlen 10] [--seeds 5]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
import time

_SIM_ROOT = str(Path(__file__).resolve().parent.parent)
if _SIM_ROOT not in sys.path:
    sys.path.insert(0, _SIM_ROOT)

from torchsim.chain import GENESIS
from torchsim.gamma import Committee, PoolGamma
from torchsim.node import Node, static_node, torch_node
from torchsim.run import Config, DelayKind, make_delay, make_gamma
from torchsim.sim.engine import Engine
from torchsim.sim.observer import Invariants, Watchdog
from torchsim.sim.scheduler import ScheduledNetwork, ScheduleRule, alternating_burst_rules
from torchsim.sim.stats import median_ci
from torchsim.sim.traces import TraceCollector, git_sha, write_csv, write_metadata
from torchsim.sim.workload import Workload
from torchsim.sync import IntentSynchroniser, Process

DEFAULT_DURATIONS: tuple[float, ...] = (0.0, 1.0, 2.0, 5.0, 10.0, 30.0)
PROTOCOLS: tuple[str, ...] = ("b0", "b1", "torch")


@dataclass(frozen=True, slots=True)
class BurstRunRow:
    """Measured E3(b) metrics for one `(protocol, duration_s, seed)` run."""

    protocol: str
    n: int
    minlen: int
    seed: int
    delay_mode: str
    delta: float
    tau: float
    duration_s: float
    burst_start_s: float
    burst_end_s: float
    delayed_messages: int
    handoff_payload_blocks: int
    handoff_payload_tx: int
    surviving_stretch_blocks: int
    orphaned_burst_blocks: int
    empty_drain_blocks: int
    attempts_proposed: int
    first_new_final_lag_s: float
    post_gst_recovery_s: float
    wall_s: float


@dataclass(frozen=True, slots=True)
class BurstSummaryRow:
    """Per-`(protocol, duration_s)` aggregate across seeds."""

    protocol: str
    n: int
    minlen: int
    delay_mode: str
    duration_s: float
    seeds: int
    handoff_payload_blocks_median: float
    handoff_payload_blocks_mean: float
    handoff_payload_tx_median: float
    handoff_payload_tx_ci_low: float
    handoff_payload_tx_ci_high: float
    handoff_payload_tx_mean: float
    surviving_stretch_blocks_median: float
    surviving_stretch_blocks_mean: float
    orphaned_burst_blocks_median: float
    orphaned_burst_blocks_mean: float
    empty_drain_blocks_median: float
    empty_drain_blocks_mean: float
    first_new_final_lag_s_median: float
    first_new_final_lag_s_ci_low: float
    first_new_final_lag_s_ci_high: float
    first_new_final_lag_s_mean: float
    post_gst_recovery_s_median: float
    delayed_messages_median: float


def _build_scheduled_engine(
    cfg: Config,
    *,
    gst: float,
    rules: Sequence[ScheduleRule],
    max_views: int,
    max_silence: float,
) -> tuple[Engine, ScheduledNetwork, TraceCollector, Watchdog]:
    """Construct an `Engine` wired with `ScheduledNetwork`, `TraceCollector`, `Invariants`, and `Watchdog`."""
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
    engine = Engine(processes, network, None, (network, collector, invariants, watchdog))
    return engine, network, collector, watchdog


def _probe_snapshot_certified(
    cfg: Config,
    *,
    target_epoch: int,
    minlen: int,
) -> tuple[float, int]:
    """Find `(certified_at, snapshot_height)` of the target handoff snapshot in a fault-free run."""
    engine, _, collector, watchdog = _build_scheduled_engine(
        cfg,
        gst=0.0,
        rules=(),
        max_views=200,
        max_silence=max(200.0 * cfg.tau, 60.0),
    )
    limit = max(200.0 * cfg.tau, 100.0)
    if cfg.protocol == "b0":
        snap_h = (target_epoch + 1) * minlen - 2
        engine.run_until(
            lambda: any(
                b.height == snap_h and b.certified_at is not None for b in collector.block_rows()
            ),
            limit=limit,
        )
        watchdog.check_end(engine.now)
        snap_block = next(
            (b for b in collector.block_rows() if b.height == snap_h and b.certified_at is not None),
            None,
        )
        if snap_block is None or snap_block.certified_at is None:
            raise RuntimeError(f"b0 probe failed to certify virtual snapshot at height {snap_h}")
        return snap_block.certified_at, snap_h

    engine.run_until(
        lambda: any(
            b.src == target_epoch and b.kind == "snapshot" and b.certified_at is not None
            for b in collector.block_rows()
        ),
        limit=limit,
    )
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


def run_single(
    *,
    protocol: str,
    n: int,
    minlen: int,
    seed: int,
    duration_s: float,
    delay_mode: DelayKind = "aws8",
    delta_override: float = 0.1,
    tau_factor: float = 3.0,
    capacity: int = 100,
    target_epoch: int = 1,
) -> BurstRunRow:
    """Run one E3(b) burst trial for `(protocol, duration_s, seed)`."""
    t0 = time.perf_counter()
    probe_cfg = Config(
        protocol=protocol,
        n=n,
        minlen=minlen,
        delta=delta_override,
        seed=seed,
        delay_mode=delay_mode,
        capacity=capacity,
    )
    _, delta = make_delay(probe_cfg)
    tau = tau_factor * delta
    slow = 3.0 * tau
    cap = 64.0 * tau
    cfg = Config(
        protocol=protocol,
        n=n,
        minlen=minlen,
        delta=delta,
        tau=tau,
        slow=slow,
        beta=2.0,
        cap=cap,
        capacity=capacity,
        seed=seed,
        delay_mode=delay_mode,
    )

    burst_start, snap_h = _probe_snapshot_certified(cfg, target_epoch=target_epoch, minlen=minlen)
    burst_end = burst_start + duration_s
    pools = 1 if protocol == "b0" else 2
    rules = alternating_burst_rules(burst_start, burst_end, n=n, committee_pools=pools)

    # Allow enough view headroom for views accumulated before GST while bounding post-GST stalls.
    max_views = max(200, int(duration_s / max(delta, 0.05)) + 150)
    max_silence = max(50.0 * tau, 30.0)
    engine, network, collector, watchdog = _build_scheduled_engine(
        cfg,
        gst=burst_end,
        rules=rules,
        max_views=max_views,
        max_silence=max_silence,
    )

    limit = burst_end + max(100.0 * tau, 60.0)
    if protocol == "b0":
        def b0_done() -> bool:
            if engine.now < burst_end:
                return False
            for b in collector.block_rows():
                if (
                    b.on_final_chain
                    and b.final_at is not None
                    and b.height >= snap_h + 2
                    and b.proposed_at >= burst_end - 1e-12
                ):
                    return True
            return False

        engine.run_until(b0_done, limit=limit)
        watchdog.check_end(engine.now)

        blocks = collector.block_rows()
        first_new = next(
            (
                b
                for b in blocks
                if b.on_final_chain
                and b.final_at is not None
                and b.height >= snap_h + 2
                and b.proposed_at >= burst_end - 1e-12
            ),
            None,
        )
        if first_new is None or first_new.final_at is None:
            raise RuntimeError(
                f"b0 failed to finalise post-burst block (seed={seed}, duration={duration_s})"
            )

        window_final = [
            b for b in blocks if b.on_final_chain and snap_h < b.height < first_new.height
        ]
        window_orph = [
            b
            for b in blocks
            if not b.on_final_chain and b.height > snap_h and b.proposed_at < first_new.proposed_at
        ]
        payload_blocks = sum(1 for b in window_final if b.payload > 0)
        payload_tx = sum(b.payload for b in window_final)
        surviving_stretch = max(0, len(window_final) - 1)
        orphaned_blocks = len(window_orph)
        empty_drain = sum(1 for b in window_final if b.payload == 0)
        attempts_proposed = 0
        first_new_final_at = first_new.final_at
    else:
        engine.run_until(
            lambda: any(
                h.epoch == target_epoch and h.first_new_final_at is not None
                for h in collector.handoff_rows()
            ),
            limit=limit,
        )
        watchdog.check_end(engine.now)

        handoff = next(
            (h for h in collector.handoff_rows() if h.epoch == target_epoch),
            None,
        )
        if handoff is None or handoff.first_new_final_at is None:
            raise RuntimeError(
                f"{protocol} failed to complete epoch {target_epoch} handoff "
                f"(seed={seed}, duration={duration_s})"
            )

        epoch_blocks = [b for b in collector.block_rows() if b.src == target_epoch]
        payload_blocks = sum(
            1 for b in epoch_blocks if b.on_final_chain and b.height > snap_h and b.payload > 0
        )
        payload_tx = handoff.handoff_finalised_payload
        surviving_stretch = handoff.surviving_stretch_blocks
        orphaned_blocks = handoff.orphaned_stretch_blocks
        empty_drain = handoff.empty_final_blocks
        attempts_proposed = handoff.attempts_proposed
        first_new_final_at = handoff.first_new_final_at

    wall_s = time.perf_counter() - t0
    return BurstRunRow(
        protocol=protocol,
        n=n,
        minlen=minlen,
        seed=seed,
        delay_mode=delay_mode,
        delta=delta,
        tau=tau,
        duration_s=duration_s,
        burst_start_s=burst_start,
        burst_end_s=burst_end,
        delayed_messages=network.delayed_count,
        handoff_payload_blocks=payload_blocks,
        handoff_payload_tx=payload_tx,
        surviving_stretch_blocks=surviving_stretch,
        orphaned_burst_blocks=orphaned_blocks,
        empty_drain_blocks=empty_drain,
        attempts_proposed=attempts_proposed,
        first_new_final_lag_s=first_new_final_at - burst_start,
        post_gst_recovery_s=first_new_final_at - burst_end,
        wall_s=wall_s,
    )


def summarise_runs(runs: Sequence[BurstRunRow]) -> list[BurstSummaryRow]:
    """Aggregate `BurstRunRow` records per `(protocol, duration_s)`."""
    grouped: dict[tuple[str, float], list[BurstRunRow]] = defaultdict(list)
    for row in runs:
        grouped[(row.protocol, row.duration_s)].append(row)

    proto_order = {p: i for i, p in enumerate(PROTOCOLS)}
    keys = sorted(grouped, key=lambda k: (k[1], proto_order.get(k[0], 99), k[0]))
    summaries: list[BurstSummaryRow] = []
    for proto, duration_s in keys:
        bucket = grouped[(proto, duration_s)]
        first = bucket[0]
        p_blocks = median_ci([float(r.handoff_payload_blocks) for r in bucket], seed=0)
        p_tx = median_ci([float(r.handoff_payload_tx) for r in bucket], seed=1)
        surv = median_ci([float(r.surviving_stretch_blocks) for r in bucket], seed=2)
        orph = median_ci([float(r.orphaned_burst_blocks) for r in bucket], seed=3)
        empty = median_ci([float(r.empty_drain_blocks) for r in bucket], seed=4)
        lag = median_ci([r.first_new_final_lag_s for r in bucket], seed=5)
        post = median_ci([r.post_gst_recovery_s for r in bucket], seed=6)
        delayed = median_ci([float(r.delayed_messages) for r in bucket], seed=7)

        summaries.append(
            BurstSummaryRow(
                protocol=proto,
                n=first.n,
                minlen=first.minlen,
                delay_mode=first.delay_mode,
                duration_s=duration_s,
                seeds=len(bucket),
                handoff_payload_blocks_median=p_blocks.median,
                handoff_payload_blocks_mean=p_blocks.mean,
                handoff_payload_tx_median=p_tx.median,
                handoff_payload_tx_ci_low=p_tx.ci_low,
                handoff_payload_tx_ci_high=p_tx.ci_high,
                handoff_payload_tx_mean=p_tx.mean,
                surviving_stretch_blocks_median=surv.median,
                surviving_stretch_blocks_mean=surv.mean,
                orphaned_burst_blocks_median=orph.median,
                orphaned_burst_blocks_mean=orph.mean,
                empty_drain_blocks_median=empty.median,
                empty_drain_blocks_mean=empty.mean,
                first_new_final_lag_s_median=lag.median,
                first_new_final_lag_s_ci_low=lag.ci_low,
                first_new_final_lag_s_ci_high=lag.ci_high,
                first_new_final_lag_s_mean=lag.mean,
                post_gst_recovery_s_median=post.median,
                delayed_messages_median=delayed.median,
            )
        )
    return summaries


def run_sweep(
    *,
    out_dir: Path,
    n: int = 4,
    minlen: int = 10,
    seeds: int = 5,
    durations: Sequence[float] = DEFAULT_DURATIONS,
    delay_mode: DelayKind = "aws8",
    delta_override: float = 0.1,
    tau_factor: float = 3.0,
    capacity: int = 100,
    target_epoch: int = 1,
) -> tuple[list[BurstRunRow], list[BurstSummaryRow]]:
    """Execute the full E3(b) sweep and persist `runs.csv`, `summary.csv`, and `metadata.json`."""
    t_start = time.perf_counter()
    runs: list[BurstRunRow] = []
    for duration_s in durations:
        for proto in PROTOCOLS:
            for seed in range(seeds):
                runs.append(
                    run_single(
                        protocol=proto,
                        n=n,
                        minlen=minlen,
                        seed=seed,
                        duration_s=duration_s,
                        delay_mode=delay_mode,
                        delta_override=delta_override,
                        tau_factor=tau_factor,
                        capacity=capacity,
                        target_epoch=target_epoch,
                    )
                )

    summaries = summarise_runs(runs)
    total_wall_s = time.perf_counter() - t_start

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", runs)
    write_csv(out_dir / "summary.csv", summaries)
    write_metadata(
        out_dir / "metadata.json",
        {
            "experiment": "e3b_burst",
            "description": "Sustained finality-lag bursts at the epoch handoff snapshot",
            "protocols": list(PROTOCOLS),
            "n": n,
            "minlen": minlen,
            "seeds": seeds,
            "durations_s": list(durations),
            "delay_mode": delay_mode,
            "delta_override": delta_override,
            "tau_factor": tau_factor,
            "capacity": capacity,
            "target_epoch": target_epoch,
            "total_runs": len(runs),
            "wall_s": round(total_wall_s, 3),
            "git_sha": git_sha(),
        },
    )
    return runs, summaries


def _parse_durations(raw: str) -> tuple[float, ...]:
    vals = tuple(float(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals or any(v < 0.0 for v in vals):
        raise argparse.ArgumentTypeError("durations must be non-negative comma-separated floats")
    return vals


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/e3b_burst"))
    parser.add_argument("--n", type=int, default=4, help="committee size (3f + 1)")
    parser.add_argument("--minlen", type=int, default=10, help="minimum epoch length M")
    parser.add_argument("--seeds", type=int, default=5, help="number of CRN seeds")
    parser.add_argument(
        "--delay-mode",
        choices=("aws8", "constant", "jitter"),
        default="aws8",
        help="underlying link delay model",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=0.1,
        help="base delta in seconds for constant/jitter modes (ignored by aws8)",
    )
    parser.add_argument("--tau-factor", type=float, default=3.0, help="tau / delta multiplier")
    parser.add_argument("--capacity", type=int, default=100, help="transactions per block")
    parser.add_argument("--target-epoch", type=int, default=1, help="epoch whose handoff is targeted")
    parser.add_argument(
        "--durations",
        type=_parse_durations,
        default=DEFAULT_DURATIONS,
        help="comma-separated burst durations in seconds",
    )
    args = parser.parse_args(argv)

    _, summaries = run_sweep(
        out_dir=args.out,
        n=args.n,
        minlen=args.minlen,
        seeds=args.seeds,
        durations=args.durations,
        delay_mode=args.delay_mode,
        delta_override=args.delta,
        tau_factor=args.tau_factor,
        capacity=args.capacity,
        target_epoch=args.target_epoch,
    )

    header = (
        f"{'D(s)':>5s} {'proto':5s} {'pay_blk':>7s} {'pay_tx':>7s} "
        f"{'surv':>5s} {'orph':>5s} {'empty':>5s} {'lag(s)':>7s} {'post_gst(s)':>11s}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.duration_s:5.1f} {s.protocol:5s} "
            f"{s.handoff_payload_blocks_median:7.1f} {s.handoff_payload_tx_median:7.1f} "
            f"{s.surviving_stretch_blocks_median:5.1f} {s.orphaned_burst_blocks_median:5.1f} "
            f"{s.empty_drain_blocks_median:5.1f} {s.first_new_final_lag_s_median:7.2f} "
            f"{s.post_gst_recovery_s_median:11.2f}"
        )
    print(f"\nWrote {args.out / 'runs.csv'}, {args.out / 'summary.csv'}, {args.out / 'metadata.json'}")


if __name__ == "__main__":
    main()
