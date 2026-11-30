"""Finality-gated proof verification, collector routing, drains and epoch-start recovery."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from collections.abc import Sequence

import pytest

from torchsim.chain import GENESIS
from torchsim.finality_gated import FinalityGatedNode, FinalityGatedRouter, FinalityGatedTree, finality_gated_node
from torchsim.node import Deliver, Dropped, Input, Node, Output
from torchsim.run import Config, build, make_gamma
from torchsim.sim.finality_gated_traces import FinalityGatedTraceCollector
from torchsim.sim.faults import FailedLeader
from torchsim.sim.observer import Invariants
from torchsim.sync import IntentSynchroniser
from torchsim.types import QC, AggQC, Broadcast, EpochChange, EpochInstalled, NewView, Propose, Send, Vote


class Wire:
    def __init__(self) -> None:
        self.rows: list[tuple[float, int, Output]] = []

    def step(self, now: float, node: int, inp: Input, outputs: Sequence[Output]) -> None:
        self.rows.extend((now, node, o) for o in outputs)


def run(*, rate: float = float('inf'), handoffs: int = 5, failed_epoch: int = -1,
        failed_view: int = -1, form: str = 'withhold') -> tuple[Config, FinalityGatedTraceCollector, Wire, list[FinalityGatedNode]]:
    cfg = Config('finality-gated', n=4, minlen=4, delta=0.1, tau=0.8, slow=2.4)
    cfg = replace(cfg, rate=rate)
    collector = FinalityGatedTraceCollector(cfg.rules, make_gamma(cfg))
    wire, invariant = Wire(), Invariants(GENESIS, cfg.rules)
    engine = build(cfg, (collector, wire, invariant))
    nodes: list[FinalityGatedNode] = []

    class Failure(FailedLeader):
        def _failed(self, epoch: int, view: int) -> bool:
            return epoch == failed_epoch and view == failed_view

    for me, process in list(engine.nodes.items()):
        assert isinstance(process, IntentSynchroniser)
        node = process.node
        assert isinstance(node, FinalityGatedNode)
        nodes.append(node)
        if failed_epoch >= 0:
            fault = Failure(node, lambda view: False, 'mute' if form == 'mute' else 'withhold')
            engine.nodes[me] = IntentSynchroniser(fault, node, tau=cfg.tau, slow=2.4, cap=cfg.cap)
    engine.run_until(lambda: collector.completed_handoffs() >= handoffs, limit=500.0)
    assert collector.completed_handoffs() >= handoffs
    return cfg, collector, wire, nodes


def test_old_collectors_broadcast_proofs_and_votes_never_fan_out() -> None:
    _, collector, wire, nodes = run()
    tree = collector.tree
    assert isinstance(tree, FinalityGatedTree)
    proofs = [(at, sender, o.msg) for at, sender, o in wire.rows if isinstance(o, Broadcast) and isinstance(o.msg, EpochChange)]
    assert proofs
    for at, sender, proof in proofs:
        committee = nodes[0].committees.of_source(proof.boundary)
        assert committee is not None
        assert sender == committee.leader(proof.collector_view)
        assert len(proof.chain) == 2
        assert tree.is_boundary(proof.boundary)
        # Every remote incoming validator receives the separately broadcast proof later.
        incoming = [t for t, me, o in wire.rows if isinstance(o, EpochInstalled) and o.proof.epoch == proof.epoch and me not in committee]
        assert incoming and min(incoming) >= at + 0.1 - 1e-12
    for _, _, o in wire.rows:
        if isinstance(o, Send) and isinstance(o.msg, Vote):
            committee = make_gamma(Config("finality-gated", n=4, minlen=4)).fixed(tree.src(o.msg.digest))
            assert committee is not None and o.to == committee.leader(o.msg.view + 1)
    assert all(h.empty_final_blocks == 1 for h in collector.handoff_rows())


@pytest.mark.parametrize('rate', [0.0, float('inf')])
def test_fixed_execution_heights_include_empty_payloads_but_exclude_drains(rate: float) -> None:
    _, collector, _, nodes = run(rate=rate)
    tree = collector.tree
    assert isinstance(tree, FinalityGatedTree)
    for b in collector.block_rows():
        parent = tree.parent(b.digest)
        assert parent is not None
        if b.kind == 'drain':
            assert b.payload == 0
            assert tree.execution_height(b.digest) == tree.execution_height(parent) == (b.src + 1) * 4
        else:
            assert tree.execution_height(b.digest) == tree.execution_height(parent) + 1
    for epoch, root in tree.roots.items():
        assert tree.execution_height(root) == epoch * 4


def test_failed_first_incoming_proposer_recovers_with_new_committee_newviews() -> None:
    _, collector, wire, _ = run(failed_epoch=1, failed_view=1)
    first = next(b for b in collector.block_rows() if b.src == 1 and b.kind == 'first' and b.on_final_chain)
    assert first.view == 2
    root_newviews = [o.msg for _, me, o in wire.rows if isinstance(o, Send) and isinstance(o.msg, NewView) and o.msg.view == 1 and not o.msg.qc.signers and me >= 4]
    assert len(root_newviews) == 4
    assert all(nv.qc.view == 0 for nv in root_newviews)


@pytest.mark.parametrize('form', ['withhold', 'mute'])
def test_failed_outgoing_proof_collector_recovers(form: str) -> None:
    _, collector, _, _ = run(failed_epoch=0, failed_view=6, form=form)
    assert collector.proofs[0].collector_view > 6


def test_proof_reordering_and_insufficient_signatures_cannot_bootstrap() -> None:
    cfg, collector, wire, _ = run(handoffs=1)
    proof = collector.proofs[0]
    recipient = finality_gated_node(4, cfg.rules, make_gamma(cfg), payload=lambda *args: 0)
    recipient.handle(0, Deliver(proof))
    assert isinstance(recipient.router, FinalityGatedRouter) and recipient.router.epoch == 0
    proposals = [o.msg for _, _, o in wire.rows if isinstance(o, Broadcast) and isinstance(o.msg, Propose) and o.msg.block.tgt == 0]
    bad = replace(proof, qc=replace(proof.qc, signers=frozenset()))
    other = finality_gated_node(5, cfg.rules, make_gamma(cfg), payload=lambda *args: 0)
    for proposal in proposals:
        recipient.handle(1, Deliver(proposal))
        other.handle(1, Deliver(proposal))
    assert recipient.router.epoch == 1
    rejected = other.handle(2, Deliver(bad))
    assert any(isinstance(o, Dropped) for o in rejected)
    assert isinstance(other.router, FinalityGatedRouter) and other.router.epoch == 0
    other.handle(3, Deliver(proof))
    assert other.router.epoch == 1


def test_epoch_start_block_identity_does_not_depend_on_terminal_signer_subset() -> None:
    cfg, collector, wire, _ = run(handoffs=1)
    proof = collector.proofs[0]
    roots = []
    for me, signers in [(4, frozenset([0, 1, 2])), (5, frozenset([0, 1, 2, 3]))]:
        node = finality_gated_node(me, cfg.rules, make_gamma(cfg), payload=lambda *args: 0)
        for _, _, o in wire.rows:
            if isinstance(o, Broadcast) and isinstance(o.msg, Propose) and o.msg.block.tgt == 0:
                node.handle(0, Deliver(o.msg))
        node.handle(1, Deliver(replace(proof, qc=replace(proof.qc, signers=signers))))
        assert isinstance(node.tree, FinalityGatedTree)
        roots.append(node.tree.roots[1])
    assert roots[0] == roots[1]


def test_drain_cannot_carry_payload() -> None:
    _, collector, _, nodes = run(handoffs=1)
    tree = collector.tree
    assert isinstance(tree, FinalityGatedTree)
    drain = next(b for b in collector.block_rows() if b.kind == 'drain')
    forged = replace(tree.block(drain.digest), payload=1)
    tree.add(forged)
    assert not tree.tags_valid(forged.digest)


def test_nonconsecutive_certified_drain_is_not_an_epoch_finality_proof() -> None:
    cfg, collector, wire, _ = run(handoffs=1)
    proof = collector.proofs[0]
    child = proof.chain[-1]
    assert isinstance(child.justif, QC)
    agg = AggQC(child.view + 1, tuple(NewView(child.view + 1, child.justif, sender) for sender in range(3)))
    view = agg.view + 1
    committee = make_gamma(cfg).fixed(0)
    assert committee is not None
    bad_child = replace(child, view=view, proposer=committee.leader(view), justif=agg)
    bad = replace(proof, chain=(proof.chain[0], bad_child), qc=QC(bad_child.digest, view, frozenset(range(3))))
    node = finality_gated_node(4, cfg.rules, make_gamma(cfg), payload=lambda *args: 0)
    for _, _, o in wire.rows:
        if isinstance(o, Broadcast) and isinstance(o.msg, Propose) and o.msg.block.tgt == 0:
            node.handle(0, Deliver(o.msg))
    assert any(isinstance(o, Dropped) for o in node.handle(1, Deliver(bad)))
    assert isinstance(node.router, FinalityGatedRouter) and node.router.epoch == 0


def test_epoch_start_block_binds_incoming_committee() -> None:
    from torchsim.gamma import Committee, PoolGamma
    cfg, collector, wire, _ = run(handoffs=1)
    proof = collector.proofs[0]
    roots = []
    for first in (4, 8):
        gamma = PoolGamma((Committee(tuple(range(4))), Committee(tuple(range(first, first+4)))))
        node = finality_gated_node(first, cfg.rules, gamma, payload=lambda *args: 0)
        for _, _, o in wire.rows:
            if isinstance(o, Broadcast) and isinstance(o.msg, Propose) and o.msg.block.tgt == 0:
                node.handle(0, Deliver(o.msg))
        node.handle(1, Deliver(proof))
        assert isinstance(node.tree, FinalityGatedTree)
        roots.append(node.tree.roots[1])
    assert roots[0] != roots[1]


def test_sustained_lag_uses_as_many_drains_as_needed() -> None:
    from torchsim.run import make_delay
    from torchsim.sim.scheduler import ScheduledNetwork, alternating_burst_rules
    cfg = Config('finality-gated', n=4, minlen=4, delta=0.1, tau=0.3, cap=19.2)
    collector = FinalityGatedTraceCollector(cfg.rules, make_gamma(cfg))
    delay, delta = make_delay(cfg)
    network = ScheduledNetwork(delay, delta=delta)

    class ArmBurst:
        armed = False

        def step(self, now: float, node: int, inp: Input, outputs: Sequence[Output]) -> None:
            from torchsim.node import FormedQC
            for output in outputs:
                if isinstance(output, FormedQC) and not self.armed and collector.tree.is_boundary(output.qc.digest):
                    self.armed = True
                    network.gst = now + 5
                    network.rules = alternating_burst_rules(now, now+5, n=4, committee_pools=2)

    engine = build(cfg, (network, collector, ArmBurst(), Invariants(GENESIS, cfg.rules)))
    engine.network = network
    engine.run_until(lambda: collector.completed_handoffs() >= 1, limit=30)
    assert collector.completed_handoffs() >= 1
    proof = collector.proofs[0]
    assert len(proof.chain) > 2
    assert all(collector.tree.execution_height(b.digest) == 4 for b in proof.chain)
    assert all(b.payload == 0 for b in proof.chain[1:])


def test_four_protocol_comparison_runner(tmp_path: Path) -> None:
    import csv
    import json
    import subprocess
    import sys
    from pathlib import Path
    sim = Path(__file__).resolve().parents[2]
    config = tmp_path/'comparison.toml'
    text = (sim/'experiments/finality_gated_comparison.toml').read_text()
    text = text.replace('seeds = 3', 'seeds = 1').replace('workers = 4', 'workers = 1')
    text = text.replace('capacity = 100', 'capacity = 10').replace('n = 64', 'n = 4').replace('n = 16', 'n = 4')
    text = text.replace('minlen = 100', 'minlen = 10').replace('minlen = 20', 'minlen = 10')
    text = text.replace('measured = 10', 'measured = 2').replace('measured = 20', 'measured = 2')
    text = text.replace('[0.3, 0.85, 0.9]', '[0.3]').replace('[0.3, 0.85]', '[0.3]')
    text = text.replace('[0.2, 0.3]', '[0.2]').replace('["withhold", "mute"]', '["withhold"]')
    text = text.replace('[0.0, 10.0, 30.0]', '[0.0]').replace('duration_s = 10.0', 'duration_s = 0.0')
    config.write_text(text)
    out = tmp_path/'results'
    subprocess.run([sys.executable, str(sim/'experiments/run_finality_gated_comparison.py'),
                    '--config',str(config),'--out',str(out)],cwd=sim,check=True,capture_output=True)
    rows = list(csv.DictReader((out/'runs.csv').open()))
    assert len(rows) == 20
    assert {r['protocol'] for r in rows} == {'b0','b1','torch','finality-gated'}
    assert all(r['queue_cleared']=='True' for r in rows if r['regime']=='burst_load')
    assert len(list(csv.DictReader((out/'queue_clearance.csv').open()))) == 4
    assert json.loads((out/'metadata.json').read_text())['total_runs'] == 20
