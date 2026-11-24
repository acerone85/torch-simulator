"""Tests for the adversarial scheduler, GST release, Invariant 5, and E3(b) burst rules."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from torchsim.chain import GENESIS
from torchsim.gamma import Committee, PoolGamma
from torchsim.node import Node, static_node, torch_node
from torchsim.run import Config, DelayKind, make_delay, make_gamma
from torchsim.sim.engine import Engine
from torchsim.sim.network import ConstantDelay, JitterDelay
from torchsim.sim.observer import Invariants, InvariantViolation, Watchdog
from torchsim.sim.scheduler import (
    ExtraDelay,
    HoldUntil,
    ScheduledNetwork,
    ScheduleRule,
    alternating_burst_rules,
)
from torchsim.sim.traces import HandoffRow, TraceCollector
from torchsim.sim.workload import Workload
from torchsim.sync import IntentSynchroniser, Process
from torchsim.types import Message, ValidatorId, Vote


@dataclass
class _FixedDelay:
    """Custom DelayModel returning a configurable delay (for Invariant 5 tests)."""

    value: float

    def sample(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        return self.value


@dataclass
class _StepDelay:
    """Custom DelayModel whose returned delay changes once a threshold count is reached."""

    before: float
    after: float
    switch_after: int
    calls: int = 0

    def sample(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        self.calls += 1
        return self.before if self.calls <= self.switch_after else self.after


def _build_engine(
    cfg: Config,
    *,
    gst: float,
    rules: tuple[ScheduleRule, ...] = (),
    delay_override: _FixedDelay | _StepDelay | None = None,
    max_views: int = 250,
    max_silence: float = 100.0,
) -> tuple[Engine, ScheduledNetwork, TraceCollector, Watchdog]:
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
    delay = delay_override if delay_override is not None else make_delay(cfg)[0]
    network = ScheduledNetwork(delay, delta=cfg.delta, gst=gst, rules=rules)
    slow = 3.0 * cfg.tau if cfg.slow is None else cfg.slow
    processes: list[Process] = [
        IntentSynchroniser(node, node, tau=cfg.tau, slow=slow, beta=cfg.beta, cap=cfg.cap)
        for node in nodes
    ]
    engine = Engine(processes, network, None, (network, collector, invariants, watchdog))
    return engine, network, collector, watchdog


# ---------------------------------------------------------------------------- ScheduledNetwork


def test_scheduled_network_holds_and_delays_before_gst_then_releases_at_gst() -> None:
    """Messages held before GST are released at GST and delivered at `gst + d`."""
    msg = Vote(view=1, digest=42, sender=0)

    hold_past_gst = ScheduleRule(
        "hold-past-gst",
        lambda src, dst, m, now: src == 0 and dst == 1,
        HoldUntil(until=50.0),
    )
    hold_before_gst = ScheduleRule(
        "hold-before-gst",
        lambda src, dst, m, now: src == 0 and dst == 2,
        HoldUntil(until=7.0),
    )
    extra_cross_gst = ScheduleRule(
        "extra-delay",
        lambda src, dst, m, now: src == 0 and dst == 3,
        ExtraDelay(extra=6.0),
    )

    net = ScheduledNetwork(
        ConstantDelay(1.0),
        delta=1.0,
        gst=10.0,
        rules=(hold_past_gst, hold_before_gst, extra_cross_gst),
    )

    # At t=2.0 (< GST): HoldUntil(50.0) clamps release to GST=10.0 -> arrives at 11.0 (delay 9.0).
    net.now = 2.0
    assert net.send(0, 1, msg) == pytest.approx(9.0)

    # At t=2.0 (< GST): HoldUntil(7.0 < GST) delivers at max(3.0, 7.0) = 7.0 (delay 5.0).
    assert net.send(0, 2, msg) == pytest.approx(5.0)

    # At t=2.0 (< GST): ExtraDelay(6.0) -> min(2+1+6, 10+1) = 9.0 (delay 7.0).
    assert net.send(0, 3, msg) == pytest.approx(7.0)

    # At t=8.0 (< GST): ExtraDelay(6.0) would cross GST -> clamped to gst + d = 11.0 (delay 3.0).
    net.now = 8.0
    assert net.send(0, 3, msg) == pytest.approx(3.0)
    assert net.delayed_count == 4

    # Self-deliveries are never delayed by network rules.
    assert net.send(0, 0, msg) == pytest.approx(1.0)
    assert net.delayed_count == 4

    # At t=10.0 (== GST): rules no longer apply; delivery takes base delay d = 1.0.
    net.now = 10.0
    assert net.send(0, 1, msg) == pytest.approx(1.0)
    assert net.send(0, 2, msg) == pytest.approx(1.0)
    assert net.send(0, 3, msg) == pytest.approx(1.0)
    assert net.delayed_count == 4


def test_scheduled_network_in_engine_releases_held_messages_at_gst() -> None:
    """Holding all remote messages before GST stalls progress until GST, then recovers cleanly."""
    gst = 15.0
    cfg = Config("torch", n=4, minlen=4, delta=1.0, tau=4.0, slow=12.0, cap=128.0)
    hold_all = (
        ScheduleRule("hold-all-remote", lambda src, dst, m, now: src != dst, HoldUntil(gst)),
    )
    engine, network, collector, watchdog = _build_engine(
        cfg, gst=gst, rules=hold_all, max_views=100, max_silence=100.0
    )

    # Just before GST, no block can be certified because no remote messages arrived yet.
    engine.run(gst - 0.01)
    assert network.delayed_count > 0
    assert all(b.certified_at is None for b in collector.block_rows())
    assert collector.finalised_height() == 0

    # After GST, held messages release and epoch 0 handoff completes cleanly.
    engine.run_until(lambda: collector.completed_handoffs() >= 2, limit=gst + 200.0)
    watchdog.check_end(engine.now)
    assert collector.completed_handoffs() >= 2
    assert all(
        b.final_at >= gst for b in collector.block_rows() if b.final_at is not None
    )


# ---------------------------------------------------------------------------- Invariant 5


def test_invariant_5_passes_on_valid_post_gst_delays() -> None:
    """ConstantDelay and JitterDelay bounded by delta pass Invariant 5 after GST."""
    msg = Vote(view=1, digest=1, sender=0)
    for model in (ConstantDelay(0.5), JitterDelay(0.5, seed=7)):
        net = ScheduledNetwork(model, delta=0.5, gst=5.0)
        net.now = 5.0
        for dst in range(1, 5):
            d = net.send(0, dst, msg)
            assert 0.0 <= d <= 0.5 + 1e-12


def test_invariant_5_raises_on_excessive_post_gst_delay() -> None:
    """A custom delay model returning `> delta` after GST must trigger InvariantViolation."""
    msg = Vote(view=1, digest=1, sender=0)
    bad = _FixedDelay(value=1.5)
    net = ScheduledNetwork(bad, delta=1.0, gst=10.0)

    # Before GST, arbitrary delays are allowed.
    net.now = 5.0
    assert net.send(0, 1, msg) == pytest.approx(1.5)

    # At GST, returning > delta violates Invariant 5.
    net.now = 10.0
    with pytest.raises(InvariantViolation, match="exceeds delta"):
        net.send(0, 1, msg)

    # Negative delays after GST also violate Invariant 5.
    neg_net = ScheduledNetwork(_FixedDelay(value=-0.01), delta=1.0, gst=0.0)
    neg_net.now = 0.0
    with pytest.raises(InvariantViolation, match="negative"):
        neg_net.send(0, 1, msg)


def test_invariant_5_aborts_engine_run_after_gst() -> None:
    """Inside `Engine`, a misconfigured delay model exceeding delta after GST aborts with InvariantViolation."""
    cfg = Config("b0", n=4, delta=1.0, tau=4.0, slow=12.0, cap=64.0)
    bad_delay = _StepDelay(before=0.5, after=2.0, switch_after=5)
    engine, _, _, _ = _build_engine(cfg, gst=1.0, delay_override=bad_delay)

    with pytest.raises(InvariantViolation, match="exceeds delta"):
        engine.run(20.0)


# ---------------------------------------------------------------------------- alternating_burst_rules


def _probe_epoch1_snapshot_cert(cfg: Config) -> tuple[float, int]:
    engine, _, collector, _ = _build_engine(cfg, gst=0.0, rules=(), max_views=200, max_silence=100.0)
    if cfg.protocol == "b0":
        snap_h = 2 * int(cfg.minlen) - 2
        engine.run_until(
            lambda: any(b.height == snap_h and b.certified_at is not None for b in collector.block_rows()),
            limit=100.0,
        )
        sb = next(b for b in collector.block_rows() if b.height == snap_h and b.certified_at is not None)
    else:
        engine.run_until(
            lambda: any(
                b.src == 1 and b.kind == "snapshot" and b.certified_at is not None
                for b in collector.block_rows()
            ),
            limit=100.0,
        )
        sb = next(
            b
            for b in collector.block_rows()
            if b.src == 1 and b.kind == "snapshot" and b.certified_at is not None
        )
    assert sb.certified_at is not None
    return sb.certified_at, sb.height


def _run_handoff_burst(
    protocol: str,
    *,
    duration_s: float,
    delay_mode: DelayKind = "aws8",
    n: int = 4,
    minlen: int = 10,
    seed: int = 0,
) -> tuple[HandoffRow, ScheduledNetwork, TraceCollector, float, float]:
    probe = Config(protocol, n=n, minlen=minlen, delta=0.1, seed=seed, delay_mode=delay_mode)
    _, delta = make_delay(probe)
    tau = 3.0 * delta
    cfg = Config(
        protocol,
        n=n,
        minlen=minlen,
        delta=delta,
        tau=tau,
        slow=3.0 * tau,
        cap=64.0 * tau,
        capacity=100,
        seed=seed,
        delay_mode=delay_mode,
    )
    burst_start, _ = _probe_epoch1_snapshot_cert(cfg)
    burst_end = burst_start + duration_s
    rules = alternating_burst_rules(burst_start, burst_end, n=n, committee_pools=2)
    engine, network, collector, watchdog = _build_engine(
        cfg,
        gst=burst_end,
        rules=rules,
        max_views=max(200, int(duration_s / max(delta, 0.05)) + 150),
        max_silence=max(50.0 * tau, 30.0),
    )
    engine.run_until(
        lambda: any(h.epoch == 1 and h.first_new_final_at is not None for h in collector.handoff_rows()),
        limit=burst_end + 120.0,
    )
    watchdog.check_end(engine.now)
    handoff = next(h for h in collector.handoff_rows() if h.epoch == 1)
    return handoff, network, collector, burst_start, burst_end


@pytest.mark.parametrize("delay_mode", ["aws8", "constant"])
def test_alternating_burst_torch_vs_b1(delay_mode: DelayKind) -> None:
    """During a sustained burst at epoch 1 snapshot, finality stalls until GST and recovers
    cleanly (V2 invariants + V5 watchdog); Torch finalises surviving stretch + attempt payload
    while B1 leaves all blocks above the snapshot empty."""
    duration_s = 10.0
    h_torch, net_torch, col_torch, start_t, end_t = _run_handoff_burst(
        "torch", duration_s=duration_s, delay_mode=delay_mode
    )
    h_b1, net_b1, col_b1, start_b1, end_b1 = _run_handoff_burst(
        "b1", duration_s=duration_s, delay_mode=delay_mode
    )

    assert net_torch.delayed_count > 0
    assert net_b1.delayed_count > 0

    # Finality lagged across the burst window: neither snapshot's descendants nor epoch 2's first
    # block were finalised before GST.
    assert h_torch.first_new_final_at is not None and h_torch.first_new_final_at >= end_t
    assert h_b1.first_new_final_at is not None and h_b1.first_new_final_at >= end_b1
    assert h_torch.certified_attempt_final_at is not None and h_torch.certified_attempt_final_at >= end_t
    assert h_b1.certified_attempt_final_at is not None and h_b1.certified_attempt_final_at >= end_b1

    for b in col_torch.block_rows():
        if b.src == 1 and b.height > h_torch.snapshot_height and b.final_at is not None:
            assert b.final_at >= end_t
    for b in col_b1.block_rows():
        if b.src == 1 and b.height > h_b1.snapshot_height and b.final_at is not None:
            assert b.final_at >= end_b1

    # Both protocols produced surviving stretch blocks during the burst.
    assert h_torch.surviving_stretch_blocks >= 2
    assert h_b1.surviving_stretch_blocks == h_torch.surviving_stretch_blocks
    assert h_torch.orphaned_stretch_blocks >= 2

    # Torch finalises payload for every surviving stretch block plus the certified attempt;
    # B1 leaves all of those blocks empty.
    assert h_torch.empty_final_blocks == 0
    assert h_torch.handoff_finalised_payload == (h_torch.surviving_stretch_blocks + 1) * 100
    assert h_b1.handoff_finalised_payload == 0
    assert h_b1.empty_final_blocks == h_b1.surviving_stretch_blocks + 1

    # Post-GST recovery completes rapidly once GST arrives.
    assert h_torch.first_new_final_at - start_t >= duration_s
    assert h_torch.first_new_final_at - end_t < 2.0
    assert h_b1.first_new_final_at - end_b1 < 2.0


def test_alternating_burst_b0_stalls_and_recovers() -> None:
    """Static FHS (`b0`) also stalls finality during the burst and recovers cleanly after GST."""
    probe = Config("b0", n=4, minlen=10, seed=0, delay_mode="aws8")
    _, delta = make_delay(probe)
    tau = 3.0 * delta
    cfg = Config("b0", n=4, minlen=10, delta=delta, tau=tau, slow=3.0 * tau, cap=64.0 * tau, delay_mode="aws8")

    burst_start, snap_h = _probe_epoch1_snapshot_cert(cfg)
    duration_s = 10.0
    burst_end = burst_start + duration_s
    rules = alternating_burst_rules(burst_start, burst_end, n=4, committee_pools=1)
    engine, network, collector, watchdog = _build_engine(
        cfg, gst=burst_end, rules=rules, max_views=250, max_silence=30.0
    )
    engine.run_until(
        lambda: engine.now >= burst_end and collector.finalised_height() >= snap_h + 6,
        limit=burst_end + 60.0,
    )
    watchdog.check_end(engine.now)

    assert network.delayed_count > 0
    blocks = collector.block_rows()
    above_snap = [b for b in blocks if b.height > snap_h and b.on_final_chain]
    assert above_snap
    # No block above the virtual snapshot finalised before GST.
    assert all(b.final_at is not None and b.final_at >= burst_end for b in above_snap)
    # Surviving blocks proposed during the burst carry full payload.
    during_burst = [b for b in above_snap if burst_start <= b.proposed_at < burst_end]
    assert len(during_burst) >= 2
    assert all(b.payload == 100 for b in during_burst)


def test_alternating_burst_zero_duration_returns_no_rules() -> None:
    assert alternating_burst_rules(5.0, 5.0, n=4) == ()
    with pytest.raises(ValueError, match="burst_end"):
        alternating_burst_rules(5.0, 4.0, n=4)
