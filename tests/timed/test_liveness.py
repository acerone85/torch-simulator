"""Liveness after GST (M3 / V5): 1 000 consecutive handoffs with disjoint rotation.

Tests the quorum-gated intent synchroniser (sync.IntentSynchroniser) and the online liveness
watchdog (observer.Watchdog). Also checks that the watchdog raises LivenessStall on a stalled
run (fabricated with the un-synchronised backoff mode that livelocks under p = 0.2).
"""

from __future__ import annotations

import pytest

from torchsim.chain import GENESIS
from torchsim.run import Config, build
from torchsim.sim.faults import Form
from torchsim.sim.observer import Blocks, Invariants, LivenessStall, Watchdog


def _run_handoffs(
    protocol: str,
    *,
    n: int,
    minlen: int,
    handoffs: int,
    p: float,
    failure: Form = "withhold",
    jitter: bool = True,
    seed: int = 0,
    max_views: int = 200,
    max_silence: float = 5000.0,
) -> tuple[Blocks, Watchdog]:
    config = Config(
        protocol,
        n=n,
        minlen=minlen,
        p=p,
        failure=failure,
        jitter=jitter,
        seed=seed,
        until=1e9,
    )
    blocks = Blocks(GENESIS, config.rules)
    invariants = Invariants(GENESIS, config.rules)
    watchdog = Watchdog(GENESIS, config.rules, max_views=max_views, max_silence=max_silence)
    engine = build(config, (blocks, invariants, watchdog))
    if protocol == "b0":
        target_blocks = handoffs * minlen
        engine.run_until(lambda: len(blocks.final()) >= target_blocks, limit=1e7)
    else:
        engine.run_until(lambda: watchdog.max_epoch_final >= handoffs, limit=1e7)
    watchdog.check_end(engine.now)
    return blocks, watchdog


@pytest.mark.parametrize("protocol", ["torch", "b1"])
def test_thousand_consecutive_handoffs_at_p_zero(protocol: str) -> None:
    blocks, _ = _run_handoffs(protocol, n=4, minlen=4, handoffs=1000, p=0.0, jitter=True, seed=0)
    final = blocks.final()
    assert final[-1].src >= 1000
    assert sum(1 for r in final if r.attempt) >= 1000


@pytest.mark.parametrize("protocol", ["torch", "b1"])
@pytest.mark.parametrize("failure", ["withhold", "mute"])
def test_thousand_consecutive_handoffs_at_p_zero_point_two(protocol: str, failure: Form) -> None:
    blocks, _ = _run_handoffs(
        protocol, n=4, minlen=4, handoffs=1000, p=0.2, failure=failure, jitter=True, seed=4
    )
    final = blocks.final()
    assert final[-1].src >= 1000
    assert sum(1 for r in final if r.attempt) >= 1000


@pytest.mark.parametrize("protocol", ["b0", "torch", "b1"])
@pytest.mark.parametrize("failure", ["withhold", "mute"])
def test_liveness_at_n_16_under_failures(protocol: str, failure: Form) -> None:
    blocks, _ = _run_handoffs(
        protocol, n=16, minlen=4, handoffs=50, p=0.2, failure=failure, jitter=True, seed=0
    )
    final = blocks.final()
    if protocol == "b0":
        assert len(final) >= 200
    else:
        assert final[-1].src >= 50


def test_watchdog_catches_livelock_under_unsynchronised_backoff() -> None:
    """Private backoff timers without quorum gating livelock on seed=4; the watchdog must
    detect the stall and dump recent history."""
    config = Config(
        "torch", n=4, minlen=4, p=0.2, failure="withhold", jitter=False, seed=4, until=5000.0, sync="backoff"
    )
    blocks = Blocks(GENESIS, config.rules)
    watchdog = Watchdog(GENESIS, config.rules, max_views=50, max_silence=500.0)
    engine = build(config, (blocks, watchdog))
    with pytest.raises(LivenessStall) as exc:
        engine.run(config.until)
        watchdog.check_end(engine.now)
    assert exc.value.history


def test_intent_synchroniser_handles_short_timer_without_stalling() -> None:
    """Even when tau starts below the view time (1.5 delta < 2 delta), backoff inside the
    intent synchroniser recovers and progresses steadily."""
    config = Config("torch", n=4, minlen=4, tau=1.5, until=250.0, sync="intent")
    blocks = Blocks(GENESIS, config.rules)
    invariants = Invariants(GENESIS, config.rules)
    watchdog = Watchdog(GENESIS, config.rules, max_views=50, max_silence=100.0)
    engine = build(config, (blocks, invariants, watchdog))
    engine.run(config.until)
    watchdog.check_end(engine.now)
    assert blocks.final()[-1].src >= 10


def test_unknown_protocol_rejected_by_config_rules() -> None:
    with pytest.raises(ValueError, match="unknown protocol"):
        _ = Config("bogus", n=4, minlen=4).rules
