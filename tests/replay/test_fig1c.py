"""Figure 1(c) and Appendix A.2: the old-committee retry.

The votes for the first attempt B13 reach N3 alone. N3 activates epoch 3 and proposes B14',
which reaches nobody. C_2 times out and recovers through its own AggQC: B13' is a churn sibling
of B13, and its child B14 is the second attempt. Both attempts extend the snapshot B12, so both
hand over to C_3.

    view  leader  block  on    received / delivery
    20-22 V3..V1  B10-12       as in run (a), within C_2
    23    V2      B13    B12   attempt; votes of each V_i to N0..N3, delivered only to N3
    24    N3      B14'   B13   delayed
    25    V0      B13'   B12   on NewViews for 24 from V0, V1, V2, all carrying Q12
    26    V1      B14    B13'  attempt; votes of each V_i to N0..N3
    27    N2      B15    B14   N0..N3 vote, to N3
    28    N3      B16    B15   N0..N3 vote, to N0
    29    N0      B17    B16   to all old and incoming members

The table sends an incoming member votes and no blocks. The replay delivers, with the votes for
an attempt, the chain up to that attempt, and to the old members B15 and B16 with B17. It
asserts the list.
"""

from __future__ import annotations

from tests.fig1 import C2, C3, GAMMA, N0, N1, N2, N3, RUN_C, V0, V1, V2, V3, N, V
from tests.replay.figure import (
    Added,
    check_blocks,
    committees,
    high_qc,
    instance,
    script,
    steps,
    votes_for,
)
from torchsim.fhs import Finalised
from torchsim.node import Dropped, Parked
from torchsim.torch import Activated, Completed
from torchsim.types import AggQC, NewView, Propose, Vote

ALL = (*V, *N)


def test_figure_1c() -> None:
    s = script(ALL, GAMMA)
    added = Added(s)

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

    # View 23. The first attempt: its votes go to every member of C_3 and reach N3 alone.
    b13 = s.proposed("B13", view=23, by=V2)
    s.deliver_proposal(b13.digest, to=V)
    assert len(votes_for(s, b13)) == 16
    s.deliver_votes(b13.digest, frm=V, to=[N3])
    assert s.qc_formers(b13.digest) == {N3}
    assert added() == [(N3, b, "votes for B13") for b in ("B10", "B11", "B12", "B13")]
    assert steps(s, Activated(3)) == {N3}

    # View 24. N3 proposes B14' on Q13 and votes for it; the proposal reaches nobody else.
    # It completes B12 ->qc B13 -> B14' and finalises the snapshot at N3.
    b14l = s.proposed("B14'", view=24, by=N3)
    assert b14l.justif == s.qc(N3, b13.digest)
    assert s.voters(b14l.digest) == {N3}
    assert final(ALL) == ["B11"] * 4 + [None] * 3 + ["B12"]
    assert Finalised(3, b12.digest) in s.outputs(Finalised, N3)

    # The old members time out of views 23 and 24. Q13 is eligible for epoch 3, so no old
    # instance stores it, and every NewView carries Q12.
    q12 = s.qc(V2, b12.digest)
    s.timeout(V, 23, epoch=2)  # these NewViews, to V3, are delayed
    s.timeout(V, 24, epoch=2)
    assert s.sent(NewView) == [NewView(view, q12, v) for view in (23, 24) for v in V]
    s.deliver_newviews(24, frm=(V1, V2), to=V0)

    # View 25. V0 proposes B13' on B12: a churn block, because view 25 does not follow 22.
    agg = s.aggqc(V0, 24)
    assert agg == AggQC(24, tuple(NewView(24, q12, v) for v in (V0, V1, V2)))
    b13r = s.proposed("B13'", view=25, by=V0)
    assert b13r.justif == agg and b13r.tgt == 2
    s.deliver_proposal(b13r.digest, to=V)
    assert s.voters(b13r.digest) == set(V)
    s.deliver_votes(b13r.digest, frm=V, to=[V1])

    # View 26. B14 follows B13' at the consecutive view: the second attempt. It extends the
    # same snapshot, so its votes go to the same committee.
    b14 = s.proposed("B14", view=26, by=V1)
    assert b14.tgt == 3
    s.deliver_proposal(b14.digest, to=V)
    assert {v.sender for v in votes_for(s, b14)} == set(V) and len(votes_for(s, b14)) == 16
    assert {p.to for p in s.pool if isinstance(p.msg, Vote) and p.msg.digest == b14.digest} == set(N)
    assert final(V) == ["B11"] * 4  # B12 -> B13' skips views, so B13' ->qc B14 is no witness yet

    # Until Q14 arrives, N3 holds only the cross-epoch Q13. It is in view 24 and has voted
    # there; its timer does not fire.
    n3 = instance(s, N3, 3)
    assert n3 is not None
    assert (high_qc(s, N3, 3), n3.cur_view, n3.last_voted) == ("B13", 24, 24)

    # View 27. Every incoming member forms Q14, which activates epoch 3 at N0, N1, N2 and
    # updates it at N3. N2 proposes B15.
    s.deliver_votes(b14.digest, frm=V, to=N)
    assert s.qc_formers(b14.digest) == set(N)
    assert added() == [
        *[(n, b, "votes for B14") for n in (N0, N1, N2) for b in ("B10", "B11", "B12", "B13'", "B14")],
        *[(N3, b, "votes for B14") for b in ("B13'", "B14")],
    ]
    assert steps(s, Activated(3)) == set(N)
    assert [high_qc(s, n, 3) for n in N] == ["B14"] * 4
    assert [s.view(n, epoch=3) for n in N] == [27] * 4
    b15 = s.proposed("B15", view=27, by=N2)
    assert b15.justif == s.qc(N2, b14.digest)
    s.deliver_proposal(b15.digest, to=N)
    # N3 votes too: Q14 has the source epoch of its Q13, and view 27 is above its last vote.
    assert s.voters(b15.digest) == set(N)
    # B13' ->qc B14 -> B15 finalises the snapshot B12 at the other incoming members.
    assert final(N) == ["B12"] * 4
    s.deliver_votes(b15.digest, frm=N, to=[N3])

    # View 28.
    b16 = s.proposed("B16", view=28, by=N3)
    s.deliver_proposal(b16.digest, to=N)
    assert final(N) == ["B12"] * 4  # B14 ->qc B15 -> B16, truncated at the snapshot
    assert s.outputs(Completed) == []
    s.deliver_votes(b16.digest, frm=N, to=[N0])

    # View 29. B17 goes to every old and incoming member. It carries the QC of B16, the second
    # block of epoch 3, and completes B15 ->qc B16 -> B17.
    b17 = s.proposed("B17", view=29, by=N0)
    assert steps(s, Completed(2)) == {N0}  # N0 formed the QC of B16
    s.deliver_proposal(b17.digest, to=ALL)
    assert steps(s, Completed(2)) == set(ALL)
    assert final(ALL) == ["B15"] * 8
    assert added() == [(v, b, "B17") for v in V for b in ("B15", "B16")]

    # The delayed messages arrive: the votes for B13 at N0, N1 and N2, the proposal of B14',
    # the NewViews for view 23. The votes for B17 stay back, or view 30 would start.
    before = [high_qc(s, n, 3) for n in N]
    assert before == ["B16"] * 4
    proposals, votes = len(s.sent(Propose)), len(s.sent(Vote))
    s.release_pooled(lambda p: not (isinstance(p.msg, Vote) and p.msg.digest == b17.digest))
    assert (len(s.sent(Propose)), len(s.sent(Vote))) == (proposals, votes)
    # N0, N1 and N2 now form Q13 as well. It cannot lower highQC of epoch 3.
    assert s.qc_formers(b13.digest) == set(N)
    assert [high_qc(s, n, 3) for n in N] == before
    # B14' gets no further vote.
    assert all(b14l.digest in s.nodes[v].tree for v in ALL)
    assert s.voters(b14l.digest) == {N3} and s.qc_formers(b14l.digest) == set()
    assert final(ALL) == ["B15"] * 8

    # No incoming member ever voted in epoch 2.
    assert all(s.voters(b.digest) == set(V) for b in (b10, b11, b12, b13, b13r, b14))

    # Both attempts extend the snapshot B12, so every node runs epoch 3 with the same committee.
    assert committees(s, 2) == {C2} and committees(s, 3) == {C3}

    check_blocks(s, RUN_C)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []
    # Only the old instances ever timed out.
    assert {(n.sender, n.view) for n in s.sent(NewView)} == {(v, view) for v in V for view in (23, 24)}
