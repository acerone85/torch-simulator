"""The invariant checker of §9 raises on a violation, so a run it accepts means something.

Each test shows the checker a fabricated violation: blocks and certificates that honest nodes
cannot produce. The checker must stop at them; the property tests then show that honest runs
never do.
"""

from __future__ import annotations

import pytest

from torchsim.chain import GENESIS
from torchsim.fhs import Finalised
from torchsim.gamma import Committee, TableGamma
from torchsim.node import Direct, FormedQC, Node, Output, Start, static_node, torch_node
from torchsim.rules import Rules
from torchsim.sim.observer import InvariantViolation, Invariants
from torchsim.types import QC, Block, Broadcast, Digest, Propose, ValidatorId

RULES = Rules(minlen=3)
GQC = QC(GENESIS.block.digest, 0, frozenset())


def checker(*nodes: Node) -> Invariants:
    inv = Invariants(GENESIS, RULES)
    inv.attach(nodes)
    return inv


def block(view: int, justif: QC, proposer: ValidatorId = 0, tgt: int = 0, estart: int = 0) -> Block:
    return Block(view=view, proposer=proposer, justif=justif, payload=0, tgt=tgt, estart=estart)


def show(inv: Invariants, *outputs: Output) -> None:
    inv.step(0.0, 0, Start(), outputs)


def qc(b: Block, signers: tuple[ValidatorId, ...] = (0, 1, 2)) -> QC:
    return QC(b.digest, b.view, frozenset(signers))


def test_two_blocks_certified_in_one_view_of_one_epoch_stop_the_run() -> None:
    inv = checker()
    one, two = block(1, GQC, proposer=0), block(1, GQC, proposer=1)
    show(inv, Broadcast(Propose(one)), Broadcast(Propose(two)))
    show(inv, FormedQC(qc(one)))
    with pytest.raises(InvariantViolation, match="two blocks certified in epoch 0, view 1"):
        show(inv, FormedQC(qc(two)))


def test_incomparable_finalised_blocks_stop_the_run() -> None:
    inv = checker()
    one, two = block(1, GQC), block(2, GQC, proposer=1)  # siblings at height 1
    child = block(2, qc(one))  # extends `one`
    show(inv, Broadcast(Propose(one)), Broadcast(Propose(two)), Broadcast(Propose(child)))
    show(inv, Finalised(0, one.digest))
    show(inv, Finalised(0, child.digest))  # comparable: an ancestor was already final
    with pytest.raises(InvariantViolation, match="not chain-comparable"):
        show(inv, Finalised(0, two.digest))


def test_certified_attempts_on_different_snapshots_stop_the_run() -> None:
    # M = 3: epoch 0 starts at height 0, its snapshot sits at height 1, and a block at
    # height 2 extending its parent at the consecutive view is an attempt.
    inv = checker()
    a1 = block(1, GQC)
    a2 = block(2, qc(a1), tgt=1)  # attempt on snapshot a1
    r1 = block(4, GQC, proposer=1)
    r2 = block(5, qc(r1), proposer=1, tgt=1)  # attempt on snapshot r1
    show(inv, Broadcast(Propose(a1)), Broadcast(Propose(a2)))
    show(inv, Broadcast(Propose(r1)), Broadcast(Propose(r2)))
    show(inv, FormedQC(qc(a2)))
    with pytest.raises(InvariantViolation, match="different snapshots"):
        show(inv, FormedQC(qc(r2)))


def test_instances_of_one_epoch_on_different_committees_stop_the_run() -> None:
    # Two nodes whose Gamma names different committees for epoch 0. Honest nodes of one run
    # share Gamma, so this cannot happen; the checker must still see it.
    ours = Committee((0, 1, 2, 3))
    theirs = Committee((4, 5, 6, 7))
    a = torch_node(0, GENESIS, RULES, TableGamma({0: ours}, {}))
    b = torch_node(1, GENESIS, RULES, TableGamma({0: theirs}, {}))
    inv = checker(a, b)
    inv.step(0.0, 0, Start(), a.handle(0.0, Start()))
    with pytest.raises(InvariantViolation, match="another committee"):
        inv.step(0.0, 1, Start(), b.handle(0.0, Start()))


def test_a_view_behind_the_high_qc_stops_the_run() -> None:
    # Lemma 7 is checked against the node's own instances after each of its steps.
    node = static_node(0, Committee((0, 1, 2, 3)))
    inv = checker(node)
    inv.step(0.0, 0, Start(), node.handle(0.0, Start()))  # holds after an honest step

    assert isinstance(node.router, Direct)
    node.router.instance.cur_view = 0  # behind view(highQC) + 1 = 1
    with pytest.raises(InvariantViolation, match="curView 0"):
        inv.step(0.0, 0, Start(), [])


def test_a_fabricated_digest_is_distinct() -> None:
    # The helper blocks above rely on distinct digests; make sure two differ.
    digests: set[Digest] = {block(1, GQC).digest, block(1, GQC, proposer=1).digest}
    assert len(digests) == 2
