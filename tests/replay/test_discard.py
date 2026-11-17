"""A second attempt certified late: the source-epoch discard of Algorithm 2.

This schedule is not in the paper. It is run (c) of Figure 1 with one change: the first attempt
B13 reaches the whole incoming committee, not N3 alone, and epoch 3 builds on it while nothing
of epoch 3 reaches an old member. C_2 times out and retries as in run (c), and its second
attempt B14' is certified too. Every validator is honest; the schedule is made by delay alone.

    view  epoch  leader  block  on     received / delivery
    20-22 2      V3..V1  B10-12        as in run (a), within C_2
    23    2      V2      B13    B12    attempt; votes of each V_i to N0..N3
    24    3      N3      B14    B13    N0..N3 vote, to N0
    25    3      N0      B15    B14    to N0..N3; their votes are delayed
    25    2      V0      B13'   B12    on NewViews for 24 from V0, V1, V2, all carrying Q12
    26    2      V1      B14'   B13'   attempt; votes of each V_i to N0..N3
    26    3      N1      B16    B15    N0..N3 vote, to N2
    27    3      N2      B17    B16    to all old and incoming members

When the votes for B14' arrive, every incoming member holds Q14, of source epoch 3, and forms
Q14', of source epoch 2 and view 26. N2 leads view 27 of epoch 3. Algorithm 1 has the leader of
view v + 1 propose on a QC of view v, and Q14' is one. Without the discard N2 would spend its
proposal of view 27 on B14', which no member holding Q14 may vote for, and would have none left
for Q16. With the discard nothing happens, and N2 proposes B17 on Q16.

The epochs overlap in views: 25 and 26 each have a block of epoch 2 and a block of epoch 3.
"""

from __future__ import annotations

from tests.fig1 import C2, C3, N0, N1, N2, N3, V0, V1, V2, V3, N, Row, V
from tests.replay.figure import check_blocks, committees, high_qc, script, steps, votes_for
from torchsim.fhs import EnteredView
from torchsim.gamma import TableGamma
from torchsim.node import Dropped, FormedQC, Parked
from torchsim.torch import Activated, Completed
from torchsim.types import AggQC, NewView, Vote

ALL = (*V, *N)

# B12, of view 22, names C_3. Epoch 3 starts at height 14, so its snapshot is B16, of view 26,
# and B17 is its attempt; the votes for B17 need a committee to go to.
GAMMA = TableGamma({2: C2}, {(3, 22): C3, (4, 26): C2})

RUN = (
    Row("B10", 10, 20, "A9", 2, 2, 10),
    Row("B11", 11, 21, "B10", 2, 2, 10),
    Row("B12", 12, 22, "B11", 2, 2, 10),
    Row("B13", 13, 23, "B12", 2, 3, 10),
    Row("B14", 14, 24, "B13", 3, 3, 14),
    Row("B15", 15, 25, "B14", 3, 3, 14),
    Row("B13'", 13, 25, "B12", 2, 2, 10, ((V0, "B12"), (V1, "B12"), (V2, "B12"))),
    Row("B14'", 14, 26, "B13'", 2, 3, 10),
    Row("B16", 16, 26, "B15", 3, 3, 14),
    Row("B17", 17, 27, "B16", 3, 4, 14),
)


def test_a_late_attempt_does_not_take_the_leaders_proposal() -> None:
    s = script(ALL, GAMMA)

    def final(nodes: tuple[int, ...]) -> list[str | None]:
        return [None if (d := s.finalised(v)) is None else s.label(d) for v in nodes]

    # Views 20 to 22, within C_2.
    s.start()
    b10 = s.proposed("B10", view=20, by=V3)
    s.deliver_proposal(b10.digest, to=V)
    s.deliver_votes(b10.digest, frm=V, to=[V0])
    b11 = s.proposed("B11", view=21, by=V0)
    s.deliver_proposal(b11.digest, to=V)
    s.deliver_votes(b11.digest, frm=V, to=[V1])
    b12 = s.proposed("B12", view=22, by=V1)
    s.deliver_proposal(b12.digest, to=V)
    s.deliver_votes(b12.digest, frm=V, to=[V2])

    # View 23. The first attempt reaches the whole incoming committee.
    b13 = s.proposed("B13", view=23, by=V2)
    s.deliver_proposal(b13.digest, to=V)
    s.deliver_votes(b13.digest, frm=V, to=N)
    assert s.qc_formers(b13.digest) == set(N)
    assert steps(s, Activated(3)) == set(N)

    # Views 24 and 25 of epoch 3. Every incoming member votes for B14 and receives B15, which
    # carries Q14. The votes for B15 are delayed.
    b14 = s.proposed("B14", view=24, by=N3)
    s.deliver_proposal(b14.digest, to=N)
    s.deliver_votes(b14.digest, frm=N, to=[N0])
    b15 = s.proposed("B15", view=25, by=N0)
    assert b15.justif == s.qc(N0, b14.digest)
    s.deliver_proposal(b15.digest, to=N)
    assert s.voters(b15.digest) == set(N)
    assert [high_qc(s, n, 3) for n in N] == ["B14"] * 4
    assert [s.view(n, epoch=3) for n in N] == [25] * 4

    # Nothing of epoch 3 has reached an old member. C_2 times out of views 23 and 24 and
    # recovers as in run (c): B13' at view 25, and the second attempt B14' at view 26.
    assert steps(s, Activated(3)) == set(N)
    q12 = s.qc(V2, b12.digest)
    s.timeout(V, 23, epoch=2)
    s.timeout(V, 24, epoch=2)
    s.deliver_newviews(24, frm=(V1, V2), to=V0)
    b13r = s.proposed("B13'", view=25, by=V0)
    assert b13r.justif == AggQC(24, tuple(NewView(24, q12, v) for v in (V0, V1, V2)))
    s.deliver_proposal(b13r.digest, to=V)
    s.deliver_votes(b13r.digest, frm=V, to=[V1])
    b14r = s.proposed("B14'", view=26, by=V1)
    assert b14r.tgt == 3
    s.deliver_proposal(b14r.digest, to=V)
    assert s.voters(b14r.digest) == set(V) and len(votes_for(s, b14r)) == 16

    # The votes for B14' reach the incoming committee, and each member forms Q14'. It is a QC
    # of view 26 for epoch 3, and N2 leads view 27 there. Its source epoch is 2, below that of
    # Q14, so the overlay discards it: no instance of epoch 3 moves, and N2 proposes nothing.
    def entered() -> list[EnteredView]:
        return [n for n in s.outputs(EnteredView) if n.epoch == 3]

    made, before = len(s.blocks), entered()
    s.deliver_votes(b14r.digest, frm=V, to=N)
    assert s.qc_formers(b14r.digest) == set(N)
    q14r = s.qc(N2, b14r.digest)
    assert (q14r.view, s.nodes[N2].tree.src(b14r.digest), b14r.tgt) == (26, 2, 3)
    assert (len(s.blocks), entered()) == (made, before)
    assert [high_qc(s, n, 3) for n in N] == ["B14"] * 4
    assert [s.view(n, epoch=3) for n in N] == [25] * 4

    # View 26 of epoch 3. B16 carries Q15, the QC of the second block of epoch 3, which
    # completes the instance of epoch 2 at the incoming members.
    s.deliver_votes(b15.digest, frm=N, to=[N1])
    b16 = s.proposed("B16", view=26, by=N1)
    s.deliver_proposal(b16.digest, to=N)
    assert steps(s, Completed(2)) == set(N)
    assert final(N) == ["B14"] * 4
    s.deliver_votes(b16.digest, frm=N, to=[N2])

    # View 27. N2 still has its proposal: B17, on Q16. It goes to every old and incoming
    # member, and completes B15 ->qc B16 -> B17.
    b17 = s.proposed("B17", view=27, by=N2)
    assert b17.justif == s.qc(N2, b16.digest)
    assert [b for b in s.blocks.values() if b.proposer == N2] == [b17]
    s.deliver_proposal(b17.digest, to=ALL)
    assert steps(s, Completed(2)) == set(ALL)
    assert final(ALL) == ["B15"] * 8

    # Everything delayed arrives but the votes for B17, the attempt of epoch 3. No block is
    # proposed and no vote is cast. B14' stays a certified attempt with no child.
    blocks, votes = len(s.blocks), len(s.sent(Vote))
    s.release_pooled(lambda p: not (isinstance(p.msg, Vote) and p.msg.digest == b17.digest))
    assert (len(s.blocks), len(s.sent(Vote))) == (blocks, votes)
    assert final(ALL) == ["B15"] * 8
    assert [high_qc(s, n, 3) for n in ALL] == ["B16"] * 8
    # Only the incoming members ever formed Q14': the votes for an attempt go to them alone.
    assert {e.node for e in s.log if e.output == FormedQC(q14r)} == set(N)

    # Both attempts extend the snapshot B12, and every node runs epoch 3 with C_3.
    assert committees(s, 2) == {C2} and committees(s, 3) == {C3}
    check_blocks(s, RUN)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []
    assert {(n.sender, n.view) for n in s.sent(NewView)} == {(v, view) for v in V for view in (23, 24)}
