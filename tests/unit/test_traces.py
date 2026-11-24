"""Unit and end-to-end tests for `torchsim.sim.traces`."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Set
from pathlib import Path

import pytest

from torchsim.chain import GENESIS
from torchsim.gamma import Committee, PoolGamma
from torchsim.node import torch_node
from torchsim.pacemaker import BackoffPacemaker
from torchsim.rules import INFINITY, Rules
from torchsim.run import Config, build, simulate
from torchsim.sim.engine import Engine
from torchsim.sim.faults import FailedLeader, Form
from torchsim.sim.network import ConstantDelay, Network
from torchsim.sim.observer import Invariants, Observer
from torchsim.sim.traces import (
    BlockTraceRow,
    HandoffRow,
    LatencyStats,
    TraceCollector,
    block_tx_latency_range,
    boundary_profile_latency,
    compute_latency_stats,
    git_sha,
    write_csv,
    write_metadata,
)
from torchsim.sim.workload import Workload


def _pool_gamma(n: int, pools: int = 2) -> PoolGamma:
    return PoolGamma(tuple(Committee(tuple(range(j * n, (j + 1) * n))) for j in range(pools)))


def _run_with_collector(
    config: Config,
    *,
    with_gamma: bool = True,
    target_handoffs: int | None = None,
) -> tuple[Engine, TraceCollector]:
    gamma: PoolGamma | None = None
    if with_gamma:
        if config.protocol == "b0":
            gamma = PoolGamma((Committee(tuple(range(config.n))),))
        else:
            gamma = _pool_gamma(config.n, config.pools)
    collector = TraceCollector(GENESIS, config.rules, gamma=gamma)
    invariants = Invariants(GENESIS, config.rules)
    obs: Observer = collector
    engine = build(config, (obs, invariants))
    if target_handoffs is not None:
        engine.run_until(lambda: collector.completed_handoffs() >= target_handoffs, limit=config.until)
    else:
        engine.run(config.until)
    return engine, collector


def _run_injected_fault(
    protocol: str,
    failed: Set[int],
    form: Form,
    *,
    minlen: int = 4,
    rate: float = INFINITY,
    capacity: int = 100,
    until: float = 80.0,
) -> tuple[Engine, TraceCollector]:
    config = Config(protocol, n=4, minlen=minlen, rate=rate, capacity=capacity, until=until)
    workload = Workload(config.rate, config.capacity)
    gamma = _pool_gamma(4, 2)
    nodes = [
        torch_node(me, GENESIS, config.rules, gamma, payload=workload.payload)
        for pool in gamma.pools
        for me in pool.members
    ]
    collector = TraceCollector(GENESIS, config.rules, gamma=gamma)
    invariants = Invariants(GENESIS, config.rules)
    invariants.attach(nodes)
    engine = Engine(
        [FailedLeader(node, failed.__contains__, form) for node in nodes],
        Network(ConstantDelay(config.delta)),
        lambda: BackoffPacemaker(config.tau, config.beta, config.cap),
        (collector, invariants),
    )
    engine.run(until)
    return engine, collector


def _brute_force_latency_stats(blocks: list[BlockTraceRow], rate: float) -> LatencyStats | None:
    if not math.isfinite(rate) or rate <= 0.0:
        return None
    lats: list[float] = []
    for b in blocks:
        if not b.on_final_chain or b.final_at is None or b.payload <= 0:
            continue
        prev_cum = b.cum - b.payload
        for k in range(prev_cum + 1, b.cum + 1):
            lats.append(b.final_at - k / rate)
    if not lats:
        return None
    lats.sort()
    n = len(lats)

    def pct(p: int) -> float:
        idx = (n * p + 99) // 100 - 1
        return lats[max(0, min(n - 1, idx))]

    return LatencyStats(
        tx_count=n,
        mean=sum(lats) / n,
        p50=pct(50),
        p95=pct(95),
        p99=pct(99),
        min=lats[0],
        max=lats[-1],
    )


def _synthetic_block(
    *,
    digest: int,
    height: int,
    view: int,
    payload: int,
    cum: int,
    final_at: float | None,
    on_final_chain: bool = True,
    kind: str = "ordinary",
) -> BlockTraceRow:
    return BlockTraceRow(
        digest=digest,
        height=height,
        view=view,
        proposer=0,
        src=0,
        tgt=0,
        estart=0,
        payload=payload,
        cum=cum,
        kind=kind,
        is_attempt=False,
        above_snapshot=False,
        proposed_at=0.0,
        certified_at=1.0 if final_at is not None else None,
        final_at=final_at,
        final_view=view + 2 if final_at is not None else None,
        final_all_at=final_at + 1.0 if final_at is not None else None,
        on_final_chain=on_final_chain,
    )


# ---------------------------------------------------------------------------- end-to-end happy path


def test_happy_path_torch_saturated_handoffs_and_b0_finality_comparison() -> None:
    cfg_torch = Config("torch", n=4, minlen=4, capacity=100, until=120.0)
    cfg_b0 = Config("b0", n=4, capacity=100, until=120.0)

    _, torch_col = _run_with_collector(cfg_torch)
    _, b0_col = _run_with_collector(cfg_b0)

    b0_rows = b0_col.block_rows()
    assert b0_col.handoff_rows() == []
    assert b0_col.completed_handoffs() == 0
    assert all(r.kind == "ordinary" for r in b0_rows)

    torch_rows = torch_col.block_rows()
    handoffs = torch_col.handoff_rows()
    completed = [h for h in handoffs if h.first_new_final_at is not None]
    assert len(completed) == torch_col.completed_handoffs()
    assert len(completed) >= 10

    b0_by_view = {r.view: r for r in b0_rows}
    for r in torch_rows:
        if r.on_final_chain:
            assert r.final_at is not None
            assert r.final_view is not None
            b0_match = b0_by_view[r.view]
            assert b0_match.final_view == r.view + 2
            if r.is_attempt:
                assert r.kind == "attempt"
                assert r.above_snapshot is True
                # Truncation: attempt is finalised 1 view later than B0.
                assert r.final_view == b0_match.final_view + 1
            else:
                assert r.final_view == b0_match.final_view
            if r.final_all_at is not None:
                assert r.final_all_at >= r.final_at

    for h in completed:
        assert h.attempts_proposed == 1
        assert h.surviving_stretch_blocks == 0
        assert h.orphaned_stretch_blocks == 0
        assert h.empty_final_blocks == 0
        assert h.handoff_finalised_payload == cfg_torch.capacity
        assert h.snapshot_view is not None
        assert h.first_new_view == h.snapshot_view + 2
        assert h.rotation_latency_views == 2
        assert h.activation_first_at is not None
        assert h.activation_all_at is not None
        assert h.activation_first_at == h.activation_all_at  # boundary fanout under constant delta
        assert h.completion_first_at is not None
        assert h.completion_all_at is not None
        assert h.completion_first_at <= h.completion_all_at
        assert h.snapshot_proposed_at is not None
        assert h.rotation_latency_time == pytest.approx(h.activation_first_at - h.snapshot_proposed_at)
        assert h.certified_attempt_final_view == h.first_new_final_view


def test_happy_path_b1_saturated_handoffs() -> None:
    cfg = Config("b1", n=4, minlen=4, capacity=100, until=120.0)
    _, col = _run_with_collector(cfg)

    rows = col.block_rows()
    handoffs = col.handoff_rows()
    completed = [h for h in handoffs if h.first_new_final_at is not None]
    assert len(completed) == col.completed_handoffs()
    assert len(completed) >= 10

    for r in rows:
        if r.above_snapshot:
            assert r.kind == "drain"
            assert r.payload == 0
        else:
            assert r.kind in ("first", "snapshot", "ordinary")
            assert r.payload == cfg.capacity

    for h in completed:
        assert h.handoff_finalised_payload == 0
        assert h.empty_final_blocks == 1
        assert h.surviving_stretch_blocks == 0
        assert h.orphaned_stretch_blocks == 0
        assert h.snapshot_view is not None
        assert h.first_new_view == h.snapshot_view + 2
        assert h.rotation_latency_views == 2


def test_light_load_prediction_torch_and_b1_identical_latency() -> None:
    """Design §2 light-load prediction: when blocks are not full, Torch and B1 have identical
    submit-to-final LatencyStats across completed handoffs."""
    rate = 10.0
    capacity = 100
    target = 8

    _, torch_col = _run_with_collector(
        Config("torch", n=4, minlen=4, rate=rate, capacity=capacity, until=400.0),
        target_handoffs=target,
    )
    _, b1_col = _run_with_collector(
        Config("b1", n=4, minlen=4, rate=rate, capacity=capacity, until=400.0),
        target_handoffs=target,
    )

    assert torch_col.completed_handoffs() == target
    assert b1_col.completed_handoffs() == target

    torch_rows = torch_col.block_rows()
    b1_rows = b1_col.block_rows()
    torch_stats = compute_latency_stats(torch_rows, rate)
    b1_stats = compute_latency_stats(b1_rows, rate)
    assert torch_stats is not None
    assert b1_stats is not None

    assert torch_stats.tx_count == b1_stats.tx_count
    assert torch_stats.mean == pytest.approx(b1_stats.mean, abs=1e-9)
    assert torch_stats.p50 == pytest.approx(b1_stats.p50, abs=1e-9)
    assert torch_stats.p95 == pytest.approx(b1_stats.p95, abs=1e-9)
    assert torch_stats.p99 == pytest.approx(b1_stats.p99, abs=1e-9)
    assert torch_stats.min == pytest.approx(b1_stats.min, abs=1e-9)
    assert torch_stats.max == pytest.approx(b1_stats.max, abs=1e-9)

    # Also verify exact match against brute-force per-transaction latencies.
    brute = _brute_force_latency_stats(torch_rows, rate)
    assert brute is not None
    assert torch_stats.mean == pytest.approx(brute.mean, abs=1e-9)
    assert torch_stats.p50 == pytest.approx(brute.p50, abs=1e-9)
    assert torch_stats.p95 == pytest.approx(brute.p95, abs=1e-9)
    assert torch_stats.p99 == pytest.approx(brute.p99, abs=1e-9)

    # Boundary profile shows the +1 attempt offset present in Torch (higher latency by 1 view)
    # and absent in B1 (empty drain block).
    torch_prof = boundary_profile_latency(torch_rows, torch_col.handoff_rows(), rate, window=2)
    b1_prof = boundary_profile_latency(b1_rows, b1_col.handoff_rows(), rate, window=2)
    assert 0 in torch_prof and 1 in torch_prof and 2 in torch_prof
    assert 0 in b1_prof and 1 not in b1_prof and 2 in b1_prof
    assert torch_prof[1].mean == pytest.approx(torch_prof[0].mean + 2.0, abs=1e-9)


# ---------------------------------------------------------------------------- faults (withhold & mute)


def test_withhold_fault_on_attempt_view_torch_vs_b1() -> None:
    """With M=4, epoch 0 snapshot is at height 2 / view 2, attempt would be view 3.
    Withholding view 3 creates 1 stretch block at height 3 / view 4 and attempt at height 4 / view 5."""
    capacity = 100
    _, torch_col = _run_injected_fault("torch", {3}, "withhold", minlen=4, capacity=capacity, until=80.0)
    _, b1_col = _run_injected_fault("b1", {3}, "withhold", minlen=4, capacity=capacity, until=80.0)

    torch_h0 = torch_col.handoff_rows()[0]
    b1_h0 = b1_col.handoff_rows()[0]

    assert torch_h0.epoch == 0
    assert torch_h0.surviving_stretch_blocks == 1
    assert torch_h0.orphaned_stretch_blocks == 0
    assert torch_h0.empty_final_blocks == 0
    assert torch_h0.handoff_finalised_payload == 2 * capacity
    assert torch_h0.certified_attempt_view == 5
    assert torch_h0.certified_attempt_height == 4
    assert torch_h0.first_new_view == 6
    assert torch_h0.rotation_latency_views == 4

    assert b1_h0.epoch == 0
    assert b1_h0.surviving_stretch_blocks == 1
    assert b1_h0.orphaned_stretch_blocks == 0
    assert b1_h0.empty_final_blocks == 2
    assert b1_h0.handoff_finalised_payload == 0
    assert b1_h0.certified_attempt_view == 5
    assert b1_h0.certified_attempt_height == 4
    assert b1_h0.first_new_view == 6

    # Check block kinds on the stretched epoch.
    torch_by_view = {r.view: r for r in torch_col.block_rows()}
    assert torch_by_view[2].kind == "snapshot"
    assert torch_by_view[4].kind == "stretch"
    assert torch_by_view[5].kind == "attempt"
    assert torch_by_view[6].kind == "first"

    b1_by_view = {r.view: r for r in b1_col.block_rows()}
    assert b1_by_view[2].kind == "snapshot"
    assert b1_by_view[4].kind == "drain"
    assert b1_by_view[5].kind == "drain"
    assert b1_by_view[6].kind == "first"


def test_mute_fault_orphans_snapshot_and_uses_canonical_snapshot() -> None:
    _, col = _run_injected_fault("torch", {3}, "mute", minlen=4, capacity=100, until=80.0)
    by_view = {r.view: r for r in col.block_rows()}

    # View 2 snapshot was orphaned; view 4 rival snapshot is on the final chain.
    assert by_view[2].on_final_chain is False
    assert by_view[2].final_at is None
    assert by_view[2].final_all_at is None
    assert by_view[4].on_final_chain is True
    assert by_view[4].kind == "snapshot"

    h0 = col.handoff_rows()[0]
    assert h0.snapshot_view == 4
    assert h0.certified_attempt_view == 5
    assert h0.surviving_stretch_blocks == 0
    assert h0.handoff_finalised_payload == 100


def test_collector_without_gamma_uses_all_observed_nodes() -> None:
    cfg = Config("torch", n=4, minlen=4, capacity=100, until=60.0)
    col = TraceCollector(GENESIS, cfg.rules)
    simulate(cfg, col, Invariants(GENESIS, cfg.rules))
    handoffs = col.handoff_rows()
    assert len(handoffs) >= 3
    h0 = handoffs[0]
    assert h0.activation_first_at is not None
    assert h0.activation_all_at is not None
    # Without gamma, activation_all_at waits for outgoing committee members (t + delta).
    assert h0.activation_all_at > h0.activation_first_at
    assert h0.completion_first_at is not None
    assert h0.completion_all_at is not None


@pytest.mark.parametrize("failure", ["withhold", "mute"])
def test_jittered_faulty_run_trace_and_latency_consistency(failure: Form) -> None:
    rate = 5.0
    cfg = Config(
        "torch",
        n=4,
        minlen=4,
        rate=rate,
        capacity=100,
        p=0.2,
        failure=failure,
        jitter=True,
        seed=7,
        until=600.0,
    )
    _, col = _run_with_collector(cfg, target_handoffs=6)
    assert col.completed_handoffs() == 6

    rows = col.block_rows()
    handoffs = col.handoff_rows()
    completed = [h for h in handoffs if h.first_new_final_at is not None]
    assert len(completed) == 6
    for h in completed:
        assert h.snapshot_view is not None
        assert h.certified_attempt_view is not None
        assert h.first_new_view is not None
        assert h.first_new_view > h.certified_attempt_view > h.snapshot_view
        assert h.rotation_latency_views == h.first_new_view - h.snapshot_view
        assert h.surviving_stretch_blocks >= 0
        assert h.orphaned_stretch_blocks >= 0

    got = compute_latency_stats(rows, rate)
    expected = _brute_force_latency_stats(rows, rate)
    assert got is not None and expected is not None
    assert got.tx_count == expected.tx_count
    assert got.mean == pytest.approx(expected.mean, abs=1e-9)
    assert got.p50 == pytest.approx(expected.p50, abs=1e-9)
    assert got.p95 == pytest.approx(expected.p95, abs=1e-9)
    assert got.p99 == pytest.approx(expected.p99, abs=1e-9)
    assert got.min == pytest.approx(expected.min, abs=1e-9)
    assert got.max == pytest.approx(expected.max, abs=1e-9)


# ---------------------------------------------------------------------------- post-hoc latency


def test_block_tx_latency_range_and_edge_cases() -> None:
    b = _synthetic_block(digest=1, height=1, view=1, payload=10, cum=20, final_at=6.0)
    rng = block_tx_latency_range(b, rate=10.0)
    assert rng is not None
    p, mean_lat, min_lat, max_lat = rng
    assert p == 10
    assert min_lat == pytest.approx(6.0 - 20 / 10.0)
    assert max_lat == pytest.approx(6.0 - 11 / 10.0)
    assert mean_lat == pytest.approx(0.5 * (min_lat + max_lat))

    # Invalid/non-finalised/empty/infinite-rate cases return None.
    assert block_tx_latency_range(b, rate=INFINITY) is None
    assert block_tx_latency_range(b, rate=0.0) is None
    assert block_tx_latency_range(b, rate=-5.0) is None
    empty = _synthetic_block(digest=2, height=2, view=2, payload=0, cum=20, final_at=8.0)
    assert block_tx_latency_range(empty, rate=10.0) is None
    unfinal = _synthetic_block(digest=3, height=3, view=3, payload=10, cum=30, final_at=None, on_final_chain=False)
    assert block_tx_latency_range(unfinal, rate=10.0) is None


@pytest.mark.parametrize(
    ("rate", "specs"),
    [
        # Single transaction.
        (5.0, [(1, 1, 2.0)]),
        # Uniform contiguous blocks.
        (10.0, [(10, 10, 6.0), (10, 20, 8.0), (10, 30, 10.0)]),
        # Overlapping latency intervals (e.g., burst/drain + truncation jump).
        (
            7.5,
            [
                (13, 13, 5.2),
                (0, 13, 7.0),
                (27, 40, 11.4),
                (19, 59, 11.4),
                (4, 63, 15.1),
                (31, 94, 18.7),
            ],
        ),
        # Non-round total count with varying rates.
        (3.0, [(7, 7, 10.0), (11, 18, 12.5), (5, 23, 19.0)]),
        # Identical single-tx latencies across blocks.
        (2.0, [(1, 1, 5.5), (1, 2, 6.0), (1, 3, 6.5)]),
    ],
)
def test_compute_latency_stats_matches_brute_force(
    rate: float, specs: list[tuple[int, int, float]]
) -> None:
    blocks = [
        _synthetic_block(digest=i + 1, height=i + 1, view=i + 1, payload=p, cum=c, final_at=f)
        for i, (p, c, f) in enumerate(specs)
    ]
    # Add an orphaned block that must be ignored.
    blocks.append(
        _synthetic_block(
            digest=999, height=99, view=99, payload=50, cum=999, final_at=100.0, on_final_chain=False
        )
    )

    got = compute_latency_stats(blocks, rate)
    expected = _brute_force_latency_stats(blocks, rate)
    assert got is not None and expected is not None
    assert got.tx_count == expected.tx_count
    assert got.mean == pytest.approx(expected.mean, abs=1e-9)
    assert got.p50 == pytest.approx(expected.p50, abs=1e-9)
    assert got.p95 == pytest.approx(expected.p95, abs=1e-9)
    assert got.p99 == pytest.approx(expected.p99, abs=1e-9)
    assert got.min == pytest.approx(expected.min, abs=1e-9)
    assert got.max == pytest.approx(expected.max, abs=1e-9)


def test_compute_latency_stats_scales_to_millions_of_txs() -> None:
    rate = 10_000.0
    blocks = [
        _synthetic_block(
            digest=i + 1,
            height=i + 1,
            view=i + 1,
            payload=20_000,
            cum=(i + 1) * 20_000,
            final_at=2.0 * (i + 1) + 4.0,
        )
        for i in range(100)
    ]
    stats = compute_latency_stats(blocks, rate)
    assert stats is not None
    assert stats.tx_count == 2_000_000
    # Every block has identical latency interval [4.0, 6.0 - 1/rate].
    assert stats.min == pytest.approx(4.0, abs=1e-9)
    assert stats.max == pytest.approx(6.0 - 1.0 / rate, abs=1e-9)
    assert stats.mean == pytest.approx(5.0 - 0.5 / rate, abs=1e-9)
    assert stats.p50 == pytest.approx(5.0 - 1.0 / rate, abs=1e-6)
    assert stats.p95 == pytest.approx(5.9 - 1.0 / rate, abs=1e-6)
    assert stats.p99 == pytest.approx(5.98 - 1.0 / rate, abs=1e-6)

    assert compute_latency_stats([], rate) is None
    assert compute_latency_stats(blocks, INFINITY) is None


# ---------------------------------------------------------------------------- persistence


def test_csv_and_metadata_round_trip(tmp_path: Path) -> None:
    cfg = Config("torch", n=4, minlen=4, rate=10.0, capacity=100, until=60.0)
    _, col = _run_with_collector(cfg)
    blocks = col.block_rows()
    handoffs = col.handoff_rows()
    assert len(blocks) > 0 and len(handoffs) > 0

    blocks_csv = tmp_path / "nested" / "blocks.csv"
    handoffs_csv = tmp_path / "nested" / "handoffs.csv"
    empty_csv = tmp_path / "nested" / "empty.csv"
    meta_json = tmp_path / "nested" / "meta.json"

    write_csv(blocks_csv, blocks)
    write_csv(handoffs_csv, handoffs)
    write_csv(empty_csv, [])

    assert empty_csv.read_text(encoding="utf-8") == ""

    with blocks_csv.open(newline="", encoding="utf-8") as fh:
        parsed_blocks = list(csv.DictReader(fh))
    assert len(parsed_blocks) == len(blocks)
    assert int(parsed_blocks[0]["digest"]) == blocks[0].digest
    assert int(parsed_blocks[0]["height"]) == blocks[0].height
    assert parsed_blocks[0]["kind"] == blocks[0].kind
    assert parsed_blocks[0]["on_final_chain"] == str(blocks[0].on_final_chain)

    with handoffs_csv.open(newline="", encoding="utf-8") as fh:
        parsed_handoffs = list(csv.DictReader(fh))
    assert len(parsed_handoffs) == len(handoffs)
    assert int(parsed_handoffs[0]["epoch"]) == handoffs[0].epoch
    assert int(parsed_handoffs[0]["handoff_finalised_payload"]) == handoffs[0].handoff_finalised_payload

    sha = git_sha()
    assert isinstance(sha, str) and len(sha) > 0

    metadata: dict[str, object] = {
        "protocol": cfg.protocol,
        "n": cfg.n,
        "minlen": cfg.minlen,
        "seed": cfg.seed,
        "git_sha": sha,
        "rules": Rules(minlen=4),
        "out_dir": tmp_path / "nested",
    }
    write_metadata(meta_json, metadata)
    loaded = json.loads(meta_json.read_text(encoding="utf-8"))
    assert loaded["protocol"] == "torch"
    assert loaded["n"] == 4
    assert loaded["minlen"] == 4
    assert loaded["git_sha"] == sha
    assert loaded["rules"]["minlen"] == 4
    assert loaded["rules"]["payload_above_snapshot"] is True
    assert loaded["rules"]["boundary_fanout"] is True
    assert loaded["out_dir"] == str(tmp_path / "nested")


def test_parked_proposal_final_view_attribution() -> None:
    """When a parked proposal replays inside an ancestor's delivery, final_view reflects the
    completing proposal's view (via Finalised.by_view), not the unparking ancestor's view."""
    from torchsim.gamma import Committee
    from torchsim.node import Deliver, static_node
    from torchsim.types import QC, Block, Broadcast, Propose

    c = Committee((0, 1, 2, 3))
    node = static_node(3, c)
    rules = Rules(minlen=float("inf"))
    col = TraceCollector(GENESIS, rules)

    gqc = node.tree.root_qc()
    b1 = Block(view=1, proposer=c.leader(1), justif=gqc, payload=10, tgt=0, estart=0)
    q1 = QC(b1.digest, 1, frozenset({0, 1, 2}))
    b2 = Block(view=2, proposer=c.leader(2), justif=q1, payload=10, tgt=0, estart=0)
    q2 = QC(b2.digest, 2, frozenset({0, 1, 2}))
    b3 = Block(view=3, proposer=c.leader(3), justif=q2, payload=10, tgt=0, estart=0)

    # Record proposals in the collector's tree (as Broadcast outputs would).
    col.step(1.0, 0, Deliver(Propose(b1)), [Broadcast(Propose(b1))])
    col.step(2.0, 1, Deliver(Propose(b2)), [Broadcast(Propose(b2))])
    col.step(3.0, 2, Deliver(Propose(b3)), [Broadcast(Propose(b3))])

    # Deliver B1, then B3 out-of-order (parked on missing B2), then B2 (unparks B3!).
    out1 = node.handle(1.0, Deliver(Propose(b1)))
    col.step(1.0, 3, Deliver(Propose(b1)), out1)
    out3 = node.handle(3.0, Deliver(Propose(b3)))
    col.step(3.0, 3, Deliver(Propose(b3)), out3)
    out2 = node.handle(4.0, Deliver(Propose(b2)))
    col.step(4.0, 3, Deliver(Propose(b2)), out2)

    by_h = {r.height: r for r in col.block_rows()}
    # B1 is finalised by the unparked B3 (view 3), NOT by B2 (view 2).
    assert by_h[1].final_view == 3
