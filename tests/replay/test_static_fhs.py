"""A hand-written schedule for static FHS with four validators, f = 1.

Views 1 to 3 are good. The proposal of view 4 is delayed, three validators time out twice, and
the leader of view 5 recovers on an AggQC: it proposes a sibling of the block of view 3. Views
6 and 7 are good again and finalise the sibling. The delayed messages arrive last and change
nothing.

    view  leader  block  on   justification
    1     V0      B1     B0   QC
    2     V1      B2     B1   QC
    3     V2      B3     B2   QC
    4     V3      D4     B3   QC       delayed
    5     V0      B3'    B2   AggQC    NewViews of V0, V1, V2 for view 4, each carrying Q2
    6     V1      B4     B3'  QC
    7     V2      B5     B4   QC
"""

from __future__ import annotations

from tests.static import C
from torchsim.fhs import EnteredView
from torchsim.node import Dropped, FormedAggQC, Parked, static_node
from torchsim.sim.script import Script
from torchsim.types import QC, AggQC, Block, NewView, Propose, Vote

V0, V1, V2, V3 = V = C.members


def _good_view(s: Script, block: Block, voters: tuple[int, ...]) -> None:
    """Deliver the proposal to the voters and their votes to the next leader."""
    s.deliver_proposal(block.digest, to=voters)
    s.deliver_votes(block.digest, frm=voters, to=[C.leader(block.view + 1)])


def test_static_fhs_with_one_aggqc_recovery() -> None:
    s = Script([static_node(v, C) for v in V])
    genesis = s.nodes[V0].tree.root
    tree = s.nodes[V3].tree  # V3 receives every block

    # View 1. The genesis QC makes V0 propose.
    s.start()
    b1 = s.proposed("B1", view=1, by=V0)
    assert b1.justif == tree.root_qc()
    _good_view(s, b1, (V0, V1, V2))
    assert s.qc_formers(b1.digest) == {V1}

    # View 2.
    b2 = s.proposed("B2", view=2, by=V1)
    assert b2.justif == s.qc(V1, b1.digest) == QC(b1.digest, 1, frozenset({V0, V1, V2}))
    _good_view(s, b2, (V0, V1, V2))

    # View 3. Its proposal completes genesis ->qc B1 ->qc B2 -> B3 and finalises B1.
    b3 = s.proposed("B3", view=3, by=V2)
    q2 = s.qc(V2, b2.digest)
    assert b3.justif == q2
    assert [s.finalised(v) for v in V] == [genesis, genesis, b1.digest, None]
    s.deliver_proposal(b3.digest, to=V)
    assert [s.finalised(v) for v in V] == [b1.digest] * 4

    # View 4. V3 forms Q3 and proposes D4, which reaches nobody else.
    s.deliver_votes(b3.digest, frm=(V0, V1), to=[V3])
    d4 = s.proposed("D4", view=4, by=V3)
    assert d4.justif == s.qc(V3, b3.digest)
    assert s.finalised(V3) == b2.digest

    # V0, V1 and V2 time out of views 3 and 4. They have not seen Q3, so their NewViews carry
    # Q2. Those for view 3 are withheld; those for view 4 go to V0, the leader of view 5.
    s.timeout((V0, V1, V2), 3)
    s.timeout((V0, V1, V2), 4)
    assert s.sent(NewView) == [NewView(view, q2, v) for view in (3, 4) for v in (V0, V1, V2)]
    assert s.outputs(FormedAggQC) == []
    s.deliver_newviews(4, frm=(V1, V2), to=V0)

    # View 5. V0 proposes B3' on B2, justified by the AggQC.
    agg = s.aggqc(V0, 4)
    assert agg == AggQC(4, tuple(NewView(4, q2, v) for v in (V0, V1, V2)))
    b3r = s.proposed("B3'", view=5, by=V0)
    assert b3r.justif == agg
    s.deliver_proposal(b3r.digest, to=V)
    assert tree.parent(b3r.digest) == b2.digest
    assert tree.height(b3r.digest) == tree.height(b3.digest) == 3
    # Every validator votes for it, V3 included, although V3 voted for D4 on the other branch.
    assert s.voters(d4.digest) == {V3}
    assert s.voters(b3r.digest) == set(V)
    s.deliver_votes(b3r.digest, frm=(V0, V2), to=[V1])

    # View 6. B4 extends B3', but B2 -> B3' skips views, so nothing new is final.
    b4 = s.proposed("B4", view=6, by=V1)
    assert b4.justif == s.qc(V1, b3r.digest)
    s.deliver_proposal(b4.digest, to=V)
    assert [s.finalised(v) for v in V] == [b1.digest, b1.digest, b1.digest, b2.digest]
    s.deliver_votes(b4.digest, frm=(V0, V1), to=[V2])

    # View 7. B3' ->qc B4 -> B5 finalises B3'.
    b5 = s.proposed("B5", view=7, by=V2)
    assert b5.justif == s.qc(V2, b4.digest)
    s.deliver_proposal(b5.digest, to=V)
    assert [s.finalised(v) for v in V] == [b3r.digest] * 4

    # The delayed messages arrive: D4, the NewViews for view 3, the votes nobody waited for.
    # The votes for B5 stay back, or view 8 would start.
    proposals, votes = len(s.sent(Propose)), len(s.sent(Vote))
    s.release_pooled(lambda p: not (isinstance(p.msg, Vote) and p.msg.digest == b5.digest))
    assert {p.msg for p in s.pool} == {Vote(7, b5.digest, v) for v in (V0, V1, V2)}
    assert (len(s.sent(Propose)), len(s.sent(Vote))) == (proposals, votes)
    assert all(d4.digest in s.nodes[v].tree for v in V)
    assert s.voters(d4.digest) == {V3}
    assert s.qc_formers(d4.digest) == set()
    assert [s.finalised(v) for v in V] == [b3r.digest] * 4
    # V3 led view 4 and now holds a quorum of NewViews for view 3. It forms the AggQC and,
    # being in a later view, does not propose on it.
    assert s.aggqc(V3, 3).view == 3

    # The run as a whole.
    assert [(b.view, b.proposer) for b in s.blocks.values()] == [(v, C.leader(v)) for v in range(1, 8)]
    certified = {b.digest for b in s.blocks.values() if s.qc_formers(b.digest)}
    assert certified == {b.digest for b in (b1, b2, b3, b3r, b4)}
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []
    # Every validator passed through views 1 to 7. Only V0, V1 and V2 left a view on a timer:
    # V3 entered view 4 on Q3 and view 5 on the proposal of B3'.
    assert all([n.view for n in s.outputs(EnteredView, v)] == [1, 2, 3, 4, 5, 6, 7] for v in V)
    timed_out = {(e.node, e.output.view) for e in s.log if isinstance(e.output, EnteredView) and e.output.timeout}
    assert timed_out == {(v, view) for v in (V0, V1, V2) for view in (4, 5)}
