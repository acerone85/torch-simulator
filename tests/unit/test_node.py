"""The node shell: admission, parking and the checks on a proposal."""

from __future__ import annotations

from dataclasses import replace

from tests.static import C, block, qc
from torchsim.fhs import EnteredView
from torchsim.node import Deliver, Dropped, Node, Output, Parked, static_node
from torchsim.types import QC, NewView, Propose, Send, Vote


def _sends(outputs: list[Output]) -> list[Send]:
    return [o for o in outputs if isinstance(o, Send)]


def _two_blocks() -> tuple[Node, Propose, Propose]:
    """A node at validator 3, and the proposals of B1 and B2 built on a tree of their own."""
    source = static_node(0, C).tree
    b1 = block(source, 1, source.root_qc())
    source.add(b1)
    b2 = block(source, 2, qc(source, b1.digest))
    return static_node(3, C), Propose(b1), Propose(b2)


def test_a_proposal_waits_for_the_block_it_extends() -> None:
    node, p1, p2 = _two_blocks()

    assert node.handle(0.0, Deliver(p2)) == [Parked(p2, p1.block.digest)]
    assert p2.block.digest not in node.tree

    out = node.handle(0.0, Deliver(p1))
    assert p1.block.digest in node.tree and p2.block.digest in node.tree
    assert _sends(out) == [
        Send(C.leader(2), Vote(1, p1.block.digest, 3)),
        Send(C.leader(3), Vote(2, p2.block.digest, 3)),
    ]


def test_a_repeated_proposal_is_ignored() -> None:
    node, p1, _ = _two_blocks()
    assert node.handle(0.0, Deliver(p1)) != []
    assert node.handle(0.0, Deliver(p1)) == []


def test_a_proposal_from_another_validator_than_the_leader_is_dropped() -> None:
    node, p1, _ = _two_blocks()
    forged = Propose(replace(p1.block, proposer=2))
    assert node.handle(0.0, Deliver(forged)) == [Dropped(forged, "not from the leader of its view")]
    assert forged.block.digest not in node.tree


def test_a_proposal_on_an_invalid_qc_is_dropped() -> None:
    node, p1, p2 = _two_blocks()
    node.handle(0.0, Deliver(p1))
    weak = Propose(replace(p2.block, justif=QC(p1.block.digest, 1, frozenset({0, 1}))))
    assert node.handle(0.0, Deliver(weak)) == [Dropped(weak, "invalid justification")]
    assert weak.block.digest not in node.tree


def test_a_newview_waits_for_the_block_of_its_qc() -> None:
    node, p1, _ = _two_blocks()
    nv = NewView(1, QC(p1.block.digest, 1, frozenset({0, 1, 2})), 0)

    assert node.handle(0.0, Deliver(nv)) == [Parked(nv, p1.block.digest)]
    # With the block, the node votes for it and then takes the QC of the parked NewView,
    # which moves it to view 2.
    assert node.handle(0.0, Deliver(p1)) == [
        Send(C.leader(2), Vote(1, p1.block.digest, 3)),
        EnteredView(0, 2, timeout=False),
    ]


def test_a_newview_from_outside_the_committee_is_dropped() -> None:
    node, _, _ = _two_blocks()
    nv = NewView(1, node.tree.root_qc(), 9)
    assert node.handle(0.0, Deliver(nv)) == [Dropped(nv, "invalid NewView")]
