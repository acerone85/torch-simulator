"""Payload spacing, transaction selection, cancellation and unpaced drains."""
import math
import pytest

from torchsim.chain import GENESIS
from torchsim.finality_gated import FinalityGatedTree
from torchsim.fhs import BuildAt
from torchsim.node import Start, Timeout, static_node
from torchsim.gamma import Committee
from torchsim.rules import Rules
from torchsim.run import Config, build, make_gamma
from torchsim.sim.finality_gated_traces import FinalityGatedTraceCollector
from torchsim.sim.observer import Invariants
from torchsim.sim.traces import TraceCollector
from torchsim.sim.workload import Workload
from torchsim.types import Broadcast


@pytest.mark.parametrize('evidence', [False, True])
@pytest.mark.parametrize('protocol', ['b0', 'b1', 'torch', 'finality-gated'])
def test_payload_spacing_selects_transactions_at_completion_and_drains_bypass(protocol: str, evidence: bool) -> None:
    cfg = Config(protocol, n=4, minlen=4, delta=.01, tau=1, rate=100, capacity=100,
                 payload_interval=.2)
    collector = (FinalityGatedTraceCollector(cfg.rules, make_gamma(cfg)) if protocol == 'finality-gated'
                 else TraceCollector(GENESIS, cfg.rules, gamma=make_gamma(cfg)))
    collector.qc_evidence_finality = evidence
    engine = build(cfg, (collector, Invariants(GENESIS, cfg.rules)))
    engine.run_until(lambda: collector.finalised_height() >= 30, limit=30)
    rows = collector.block_rows()
    assert rows and collector.finalised_height() >= 30
    by_digest = {b.digest: b for b in rows}
    tree = collector._tree
    first = rows[0]
    assert first.proposed_at == pytest.approx(.2)
    assert first.payload == 20  # Includes arrivals while waiting, not a pre-built empty block.
    for b in rows:
        parent = tree.parent(b.digest)
        assert parent is not None
        block = tree.block(b.digest)
        if b.kind == 'drain':
            assert b.payload == 0
            assert block.payload_at == tree.block(parent).payload_at
            assert b.proposed_at - by_digest[parent].proposed_at < .2
        else:
            assert block.payload_at == b.proposed_at
            assert b.proposed_at + 1e-12 >= tree.block(parent).payload_at + .2
    if protocol == 'finality-gated':
        assert isinstance(tree, FinalityGatedTree)
        assert len(tree.roots) >= 2
        for root in tree.virtual:
            parent = tree.parent(root)
            assert parent is not None
            assert tree.block(root).payload_at == tree.block(parent).payload_at


def test_pending_proposal_is_cancelled_on_timeout_and_duplicate_completion_ignored() -> None:
    committee = Committee((0, 1, 2, 3))
    node = static_node(committee.leader(1), committee, rules=Rules(math.inf, payload_interval=.2),
                       payload=Workload(100, 100).payload)
    outputs = node.handle(0, Start())
    pending = next(o for o in outputs if isinstance(o, BuildAt))
    assert not any(isinstance(o, Broadcast) for o in outputs)
    node.handle(.1, Timeout(0, 1))
    assert node.handle(.2, pending.ready) == []
    assert node.handle(.2, pending.ready) == []


def test_completion_broadcasts_at_most_once() -> None:
    committee = Committee((0, 1, 2, 3))
    node = static_node(committee.leader(1), committee, rules=Rules(math.inf, payload_interval=.2))
    pending = next(o for o in node.handle(0, Start()) if isinstance(o, BuildAt))
    assert sum(isinstance(o, Broadcast) for o in node.handle(.2, pending.ready)) == 1
    assert node.handle(.2, pending.ready) == []


def test_qc_endpoint_precedes_wait_for_next_payload_without_changing_protocol_finality() -> None:
    cfg = Config('b0', n=4, delta=.01, tau=1, payload_interval=.2)
    legacy = TraceCollector(GENESIS, cfg.rules)
    evidence = TraceCollector(GENESIS, cfg.rules)
    evidence.qc_evidence_finality = True
    engine = build(cfg, (legacy, evidence, Invariants(GENESIS, cfg.rules)))
    engine.run(1.2)
    old, new = legacy.block_rows()[0], evidence.block_rows()[0]
    assert old.final_at is not None and new.final_at is not None
    assert new.final_at == pytest.approx(.42)
    assert old.final_at == pytest.approx(.6)


@pytest.mark.parametrize('interval', [-.1, math.inf, math.nan])
def test_invalid_interval_rejected(interval: float) -> None:
    with pytest.raises(ValueError):
        Rules(4, payload_interval=interval)


def test_burst_evidence_does_not_follow_discarded_drain_suffix() -> None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
    from run_finality_gated_comparison import Case, run_case
    result = run_case(Case('burst_capacity', 'finality-gated', 0, n=4, minlen=4,
                          duration_s=10, payload_interval=.2, qc_evidence_finality=True))
    assert result.empty_blocks_per_handoff > 1
    assert result.payload_blocks_above_boundary == 0
