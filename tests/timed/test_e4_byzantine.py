"""Byzantine and crashed-leader placement fault tests (Experiment E4 / Milestone M6).

Verifies:
1. `SilentFault` emits no outputs, respects the BFT bound (`<= f` per committee), and preserves
   all online safety invariants (V2) on honest validators.
2. Under the worst-case incoming collector attack at `n = 4, M = 4` (1 Byzantine incoming
   validator at `leader(attempt_view + 1)`), `t-1c` fails to activate epoch 1 on the first
   attempt (forcing retries, or stalling permanently when phase-locked), while `torch` with
   boundary fanout activates all honest incoming members on the very first attempt.
3. Under random `f`-faulty placement at `n = 4` and `n = 16`, `torch`, `t-1c`, and `b1`
   complete handoffs cleanly without violating V2 invariants (and `torch`/`b1` never stall on
   any random `f`-faulty placement).
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from torchsim.chain import GENESIS
from torchsim.gamma import Committee, PoolGamma
from torchsim.node import Input, Node, Output, Start, Timeout, torch_node
from torchsim.rules import Rules
from torchsim.run import Config, make_delay, make_gamma
from torchsim.sim.byzantine import (
    SilentFault,
    TargetedFault,
    check_bft_bound,
    collector_aligned_faulty,
    incoming_collector_faulty,
    random_faulty,
    run_with_byzantine,
    worst_case_faulty,
)
from torchsim.sim.observer import LivenessStall
from torchsim.sync import IntentSynchroniser, Process
from torchsim.torch import Activated
from torchsim.types import ValidatorId


class _ActivationRecorder:
    """Records `(node, time)` for every `Activated(epoch)` output emitted during a run."""

    def __init__(self) -> None:
        self.activations: dict[int, dict[ValidatorId, float]] = {}

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        for out in outputs:
            if isinstance(out, Activated):
                self.activations.setdefault(out.epoch, {}).setdefault(node, now)


def _pools(n: int) -> tuple[Committee, ...]:
    cfg = Config("torch", n=n, minlen=max(4, n))
    gamma = make_gamma(cfg)
    assert isinstance(gamma, PoolGamma)
    return gamma.pools


# ---------------------------------------------------------------------------- SilentFault & BFT bound


def test_silent_fault_emits_nothing_and_bft_bound_enforced() -> None:
    pools = _pools(4)
    gamma = PoolGamma(pools)
    node = torch_node(0, GENESIS, Rules(minlen=4), gamma)
    silent = SilentFault(node)

    assert silent.me == 0
    assert silent.handle(0.0, Start()) == []
    assert silent.handle(1.0, Timeout(0, 1)) == []

    # More than f = 1 faulty validator in pool 0 must be rejected.
    over_bound = frozenset({0, 1})
    with pytest.raises(ValueError, match="exceeds BFT bound"):
        check_bft_bound(pools, over_bound)

    cfg = Config("torch", n=4, minlen=4)
    with pytest.raises(ValueError, match="exceeds BFT bound"):
        run_with_byzantine(cfg, over_bound, target_handoffs=2)


@pytest.mark.parametrize("n", [4, 7, 10, 16])
def test_placement_helpers_respect_bft_bound(n: int) -> None:
    pools = _pools(n)
    minlen = max(4, n)
    placements = [
        worst_case_faulty(pools, attempt_view=minlen - 1, minlen=minlen),
        incoming_collector_faulty(pools, attempt_view=minlen - 1),
        collector_aligned_faulty(pools, minlen=minlen),
        random_faulty(pools, seed=42),
    ]
    for faulty in placements:
        check_bft_bound(pools, faulty)
        for pool in pools:
            assert sum(1 for m in pool.members if m in faulty) <= pool.f


@pytest.mark.parametrize("protocol", ["torch", "t-1c", "b1"])
@pytest.mark.parametrize("n", [4, 16])
def test_silent_fault_worst_placement_preserves_v2_invariants(protocol: str, n: int) -> None:
    minlen = n
    probe = Config(protocol, n=n, minlen=minlen, delay_mode="aws8", seed=0)
    _, delta = make_delay(probe)
    tau = 8.0 * delta
    cfg = Config(
        protocol,
        n=n,
        minlen=minlen,
        delta=delta,
        tau=tau,
        slow=3.0 * tau,
        cap=64.0 * tau,
        delay_mode="aws8",
        seed=0,
    )
    gamma = make_gamma(cfg)
    assert isinstance(gamma, PoolGamma)
    faulty = worst_case_faulty(gamma.pools, attempt_view=minlen - 1, minlen=minlen)

    blocks, handoffs, sim_time, steps = run_with_byzantine(
        cfg, faulty, target_handoffs=4, warmup_handoffs=1, max_views=200
    )
    assert sim_time > 0.0
    assert steps > 0
    assert blocks

    measured = [h for h in handoffs if 1 <= h.epoch < 5]
    assert len(measured) == 4
    for h in measured:
        assert h.first_new_final_at is not None
        if protocol == "b1":
            assert h.empty_final_blocks >= 1
        elif protocol == "torch":
            assert h.empty_final_blocks == 0


# ---------------------------------------------------------------------------- Worst-case collector attack


def test_single_collector_attack_n4_m4_torch_activates_first_attempt_t1c_retries() -> None:
    """At n = 4, M = 4 with 1 Byzantine incoming validator at leader(attempt_view + 1):
    - `torch` fans out votes to all incoming members, activating all 3 honest members on the
      very first attempt (view 3) and completing the handoff cleanly.
    - `t-1c` sends attempt votes only to the Byzantine collector, fails to activate epoch 1 on
      the first attempt, and must time out and retry.
    """
    pools = _pools(4)
    attempt_view = 3
    faulty = incoming_collector_faulty(pools, attempt_view=attempt_view)
    collector_id = pools[1].leader(attempt_view + 1)
    assert faulty == frozenset({collector_id})
    honest_incoming = set(pools[1].members) - faulty
    assert len(honest_incoming) == 3

    torch_act = _ActivationRecorder()
    t1c_act = _ActivationRecorder()

    _, torch_ho, _, _ = run_with_byzantine(
        Config("torch", n=4, minlen=4),
        faulty,
        target_handoffs=3,
        warmup_handoffs=0,
        max_views=100,
        observers=(torch_act,),
    )
    _, t1c_ho, _, _ = run_with_byzantine(
        Config("t-1c", n=4, minlen=4),
        faulty,
        target_handoffs=3,
        warmup_handoffs=0,
        max_views=100,
        observers=(t1c_act,),
    )

    h0_torch = torch_ho[0]
    h0_t1c = t1c_ho[0]

    # Torch activates all honest incoming members on the very first attempt (view 3),
    # immediately upon receiving the fanned-out votes before any epoch-1 proposal exists.
    assert h0_torch.attempts_proposed == 1
    assert h0_torch.certified_attempt_view == attempt_view
    incoming_activated = set(torch_act.activations[1]) & set(pools[1].members)
    assert incoming_activated == honest_incoming
    assert h0_torch.first_new_proposed_at is not None
    assert all(
        torch_act.activations[1][m] < h0_torch.first_new_proposed_at for m in honest_incoming
    )
    assert h0_torch.first_new_view == attempt_view + 2  # view 4 times out (collector silent), view 5 succeeds
    assert h0_torch.first_new_final_at is not None

    # T-1c fails to activate epoch 1 on attempt 1 and must time out and retry.
    assert h0_t1c.attempts_proposed >= 2
    assert h0_t1c.certified_attempt_view is not None
    assert h0_t1c.certified_attempt_view > attempt_view
    assert h0_t1c.activation_first_at is not None
    assert h0_torch.activation_first_at is not None
    assert h0_t1c.activation_first_at > h0_torch.activation_first_at + 8.0


def test_targeted_withholding_collector_n4_m4() -> None:
    """`TargetedFault(withhold_collector=True)` models a Byzantine collector that behaves
    honestly in ordinary views yet withholds its attempt QC/proposal: `t-1c` must retry while
    `torch` activates all honest incoming members on the first attempt."""
    pools = _pools(4)
    attempt_view = 3
    faulty = incoming_collector_faulty(pools, attempt_view=attempt_view)

    def make_withholder(node: Node) -> Process:
        inner = TargetedFault(node, withhold_collector=True)
        return IntentSynchroniser(inner, node, tau=8.0, slow=24.0, beta=2.0, cap=512.0)

    _, torch_ho, _, _ = run_with_byzantine(
        Config("torch", n=4, minlen=4),
        faulty,
        target_handoffs=2,
        warmup_handoffs=0,
        max_views=100,
        fault_factory=make_withholder,
    )
    _, t1c_ho, _, _ = run_with_byzantine(
        Config("t-1c", n=4, minlen=4),
        faulty,
        target_handoffs=2,
        warmup_handoffs=0,
        max_views=100,
        fault_factory=make_withholder,
    )

    assert torch_ho[0].attempts_proposed == 1
    assert torch_ho[0].certified_attempt_view == attempt_view
    assert t1c_ho[0].attempts_proposed >= 2
    assert t1c_ho[0].certified_attempt_view is not None
    assert t1c_ho[0].certified_attempt_view > attempt_view


@pytest.mark.parametrize("n,minlen", [(4, 4), (16, 16)])
def test_phase_locked_collector_stalls_t1c_while_torch_and_b1_complete(n: int, minlen: int) -> None:
    """Under `collector_aligned_faulty` (<= f silent validators per committee), every attempt
    of `t-1c` lands on a Byzantine collector and `t-1c` stalls permanently, while `torch` and
    `b1` activate on attempt 1 and complete every handoff cleanly."""
    pools = _pools(n)
    faulty = collector_aligned_faulty(pools, minlen=minlen)
    check_bft_bound(pools, faulty)

    with pytest.raises(LivenessStall):
        run_with_byzantine(
            Config("t-1c", n=n, minlen=minlen),
            faulty,
            target_handoffs=3,
            warmup_handoffs=1,
            max_views=80,
        )

    for proto in ("torch", "b1"):
        _, handoffs, _, _ = run_with_byzantine(
            Config(proto, n=n, minlen=minlen),
            faulty,
            target_handoffs=4,
            warmup_handoffs=1,
            max_views=80,
        )
        measured = [h for h in handoffs if 1 <= h.epoch < 5]
        assert len(measured) == 4
        for h in measured:
            assert h.attempts_proposed == 1
            assert h.first_new_final_at is not None


def test_targeted_fault_selective_message_dropping() -> None:
    """`TargetedFault` selectively drops proposals/NewViews/boundary proposals without
    breaking honest V2 invariants."""
    pools = _pools(4)
    faulty = worst_case_faulty(pools, attempt_view=3, minlen=4)

    def make_boundary_dropper(node: Node) -> Process:
        inner = TargetedFault(node, withhold_boundary_proposals=True)
        return IntentSynchroniser(inner, node, tau=8.0, slow=24.0, beta=2.0, cap=512.0)

    _, handoffs, _, _ = run_with_byzantine(
        Config("torch", n=4, minlen=4),
        faulty,
        target_handoffs=3,
        warmup_handoffs=1,
        max_views=100,
        fault_factory=make_boundary_dropper,
    )
    measured = [h for h in handoffs if 1 <= h.epoch < 4]
    assert len(measured) == 3
    assert all(h.first_new_final_at is not None for h in measured)


# ---------------------------------------------------------------------------- Random f-faulty placement


@pytest.mark.parametrize("protocol", ["torch", "t-1c", "b1"])
@pytest.mark.parametrize("n,seed", [(4, 0), (4, 1), (16, 0), (16, 1)])
def test_random_f_faulty_placement_completes_with_v2_invariants(
    protocol: str, n: int, seed: int
) -> None:
    """Random `f`-faulty placement at `n = 4` and `n = 16` completes handoffs cleanly for
    `torch`, `t-1c`, and `b1` without violating any V2 invariant on honest nodes."""
    minlen = n
    probe = Config(protocol, n=n, minlen=minlen, delay_mode="aws8", seed=seed)
    _, delta = make_delay(probe)
    tau = 8.0 * delta
    cfg = Config(
        protocol,
        n=n,
        minlen=minlen,
        delta=delta,
        tau=tau,
        slow=3.0 * tau,
        cap=64.0 * tau,
        delay_mode="aws8",
        seed=seed,
    )
    gamma = make_gamma(cfg)
    assert isinstance(gamma, PoolGamma)
    faulty = random_faulty(gamma.pools, seed=seed)
    for pool in gamma.pools:
        assert sum(1 for m in pool.members if m in faulty) == pool.f

    _, handoffs, _, _ = run_with_byzantine(
        cfg, faulty, target_handoffs=4, warmup_handoffs=1, max_views=150
    )
    measured = [h for h in handoffs if 1 <= h.epoch < 5]
    assert len(measured) == 4
    assert all(h.first_new_final_at is not None for h in measured)


@pytest.mark.parametrize("protocol", ["torch", "b1"])
def test_torch_and_b1_never_stall_across_random_n4_placements(protocol: str) -> None:
    """Across 10 random `f = 1` placements at `n = 4, M = 4` (including seeds that phase-lock
    `t-1c`), `torch` and `b1` complete every handoff without stalling."""
    pools = _pools(4)
    for seed in range(10):
        faulty = random_faulty(pools, seed=seed)
        _, handoffs, _, _ = run_with_byzantine(
            Config(protocol, n=4, minlen=4, seed=seed),
            faulty,
            target_handoffs=3,
            warmup_handoffs=1,
            max_views=100,
        )
        measured = [h for h in handoffs if 1 <= h.epoch < 4]
        assert len(measured) == 3
        assert all(h.first_new_final_at is not None for h in measured)
