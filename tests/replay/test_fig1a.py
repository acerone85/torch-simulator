"""Figure 1(a): the good case.

Epoch 2 starts at height 10 with M = 4. Every proposal succeeds. B13 is the earliest possible
attempt; its votes reach every member of C_3, each of which forms the QC. N3, which leads view
24, proposes the first block of epoch 3 on it. The QC of B15, carried by B16, completes the
instance of epoch 2.

    view  leader  block  on    tags (src, tgt, estart)
    20    V3      B10    A9    2, 2, 10
    21    V0      B11    B10   2, 2, 10
    22    V1      B12    B11   2, 2, 10     snapshot
    23    V2      B13    B12   2, 3, 10     attempt
    24    N3      B14    B13   3, 3, 14
    25    N0      B15    B14   3, 3, 14
    26    N1      B16    B15   3, 3, 14
"""

from __future__ import annotations

from tests.fig1 import ANCHOR, C2, C3, GAMMA, N0, N1, N3, RUN_A, V0, V1, V2, V3, M, N, V
from tests.replay.figure import votes_for
from torchsim.fhs import EnteredView, Finalised
from torchsim.node import Dropped, FormedAggQC, Parked, torch_node
from torchsim.rules import Rules
from torchsim.sim.script import Script
from torchsim.torch import Activated, Completed
from torchsim.types import QC, Block, NewView, Vote

ALL = (*V, *N)


def _steps(s: Script, kind: type, epoch: int) -> dict[int, int]:
    """For each node that produced the note `kind(epoch)`, the step at which it did."""
    return {e.node: e.step for e in s.log if e.output == kind(epoch)}


def test_figure_1a() -> None:
    s = Script([torch_node(v, ANCHOR, Rules(minlen=M), GAMMA) for v in ALL])
    tree = s.nodes[V0].tree
    a9 = tree.root

    def final() -> list[object]:
        return [s.finalised(v) for v in ALL]

    # Every node activates the instance of epoch 2 on the anchor's QC, the members of C_3 too.
    s.start()
    assert set(_steps(s, Activated, 2)) == set(ALL)

    # Views 20 to 22: churn blocks of epoch 2. A block goes to every node, its votes to the
    # next leader.
    b10 = s.proposed("B10", view=20, by=V3)
    assert b10.justif == tree.root_qc()
    s.deliver_proposal(b10.digest, to=ALL)
    s.deliver_votes(b10.digest, frm=V, to=[V0])

    b11 = s.proposed("B11", view=21, by=V0)
    assert b11.justif == s.qc(V0, b10.digest)
    s.deliver_proposal(b11.digest, to=ALL)
    # A9 ->qc B10 -> B11 is a witness, but its target, the snapshot of epoch 1, is below A9.
    assert final() == [None] * 8
    s.deliver_votes(b11.digest, frm=V, to=[V1])

    b12 = s.proposed("B12", view=22, by=V1)
    s.deliver_proposal(b12.digest, to=ALL)
    assert final() == [b10.digest] * 8
    s.deliver_votes(b12.digest, frm=V, to=[V2])
    assert s.qc_formers(b12.digest) == {V2}

    # View 23: B13 extends B12 at the consecutive view, past the minimum length. It is the
    # earliest possible attempt.
    b13 = s.proposed("B13", view=23, by=V2)
    assert (b13.tgt, tree.src(b12.digest)) == (3, 2)
    s.deliver_proposal(b13.digest, to=ALL)
    assert tree.is_attempt(b13.digest)
    assert final() == [b11.digest] * 8
    # Until now the members of C_3 have run the instance of epoch 2 and sent nothing.
    assert all(s.sent(Vote, n) == [] for n in N)
    assert set(_steps(s, Activated, 3)) == set()

    # Boundary fanout: each of the four voters sends its vote to each member of C_3.
    assert len(votes_for(s, b13)) == 16
    assert {(p.frm, p.to) for p in s.pool if isinstance(p.msg, Vote) and p.msg.digest == b13.digest} == {
        (v, n) for v in V for n in N
    }
    s.deliver_votes(b13.digest, frm=V, to=N)
    # Every incoming member forms the QC and activates the instance of epoch 3 on it.
    assert s.qc_formers(b13.digest) == set(N)
    q13 = s.qc(N3, b13.digest)
    assert q13 == QC(b13.digest, 23, frozenset({V0, V1, V2}))
    assert set(_steps(s, Activated, 3)) == set(N)

    # View 24: only N3, the designated leader, proposes on the QC. It holds its own block
    # already, and with it the boundary witness.
    b14 = s.proposed("B14", view=24, by=N3)
    assert b14.justif == q13
    assert [b for b in s.blocks.values() if b.view == 24] == [b14]
    assert final() == [*[b11.digest] * 7, b12.digest]
    s.deliver_proposal(b14.digest, to=ALL)
    # The members of C_2 activate the instance of epoch 3 on the proposal.
    assert set(_steps(s, Activated, 3)) == set(ALL)
    # B12 ->qc B13 -> B14 is the boundary witness. The instance of epoch 3 finalises B12, the
    # snapshot, at every node.
    assert all(Finalised(3, b12.digest) in s.outputs(Finalised, v) for v in ALL)
    assert final() == [b12.digest] * 8
    # Only C_3 votes for B14, and to the next leader alone.
    assert s.voters(b14.digest) == set(N)
    assert len(votes_for(s, b14)) == 4
    s.deliver_votes(b14.digest, frm=N, to=[N0])

    # View 25. B13 ->qc B14 -> B15 is a witness for B13, truncated at the snapshot.
    b15 = s.proposed("B15", view=25, by=N0)
    s.deliver_proposal(b15.digest, to=ALL)
    assert final() == [b12.digest] * 8
    assert s.outputs(Completed) == []
    s.deliver_votes(b15.digest, frm=N, to=[N1])

    # View 26. B16 carries the QC of B15, the second block of epoch 3: the stop condition
    # completes the instance of epoch 2. B14 ->qc B15 -> B16 finalises B14, and B13 with it.
    b16 = s.proposed("B16", view=26, by=N1)
    assert b16.justif == s.qc(N1, b15.digest)
    s.deliver_proposal(b16.digest, to=ALL)
    completed = _steps(s, Completed, 2)
    assert set(completed) == set(ALL)
    assert final() == [b14.digest] * 8
    assert tree.ancestor_at(b14.digest, 13) == b13.digest

    # The blocks are those of the figure.
    blocks = [b10, b11, b12, b13, b14, b15, b16]
    assert list(s.blocks.values()) == blocks
    for block, row in zip(blocks, RUN_A, strict=True):
        d = block.digest
        assert s.label(d) == row.name
        assert (tree.height(d), block.view, tree.src(d), block.tgt, block.estart) == (
            row.height,
            row.view,
            row.src,
            row.tgt,
            row.estart,
        )
        assert tree.tags_valid(d)
    assert [tree.parent(b.digest) for b in blocks] == [a9, *(b.digest for b in blocks[:-1])]
    assert [b.proposer for b in blocks] == [*(C2.leader(v) for v in range(20, 24)), *(C3.leader(v) for v in range(24, 27))]

    # The handoff adds no round. Every node passes through views 20 to 26, one instance
    # taking over from the other, and no timer fires.
    views = [(2, 20), (2, 21), (2, 22), (2, 23), (3, 24), (3, 25), (3, 26)]
    assert all([(n.epoch, n.view) for n in s.outputs(EnteredView, v)] == views for v in ALL)
    assert not any(n.timeout for n in s.outputs(EnteredView))
    assert s.sent(NewView) == [] and s.outputs(FormedAggQC) == []
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []
    # The two committees never send in each other's epoch.
    assert {v.sender for v in s.sent(Vote) if tree.src(v.digest) == 2} == set(V)
    assert {v.sender for v in s.sent(Vote) if tree.src(v.digest) == 3} == set(N)
    # Every proposal went to every node when it was made: the driver added no delivery.
    assert s.supplied == []
    # Nothing is left in flight but the votes for B16 and votes that arrived after a quorum.
    assert all(isinstance(p.msg, Vote) for p in s.pool)
