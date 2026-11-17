"""Figure 1(b), Appendix A.3 and A.1: the fork, the handoff, and the incoming committee's
recovery.

The fork is made by delay alone. At each even view the collector forms a QC nobody else
learns, and its proposal reaches nobody. At each odd view the leader recovers from three
NewViews that leave out the holder of the newest QC, and so extends the other branch.

    view  leader  block  on     received / delivery
    21    V0      B11    B10    votes for B10; V0, V1, V2, V3 vote, to V1
    22    V1      D12    B11    delayed
    23    V2      B11'   B10    NewViews for 22 from V2, V3, V0; they vote, to V3
    24    V3      D12'   B11'   delayed
    25    V0      B12    B11    NewViews for 24 from V1, V2, V0; they vote, to V1
    26    V1      D13    B12    delayed
    27    V2      B12'   B11'   NewViews for 26 from V2, V3, V0; they vote, to V3
    28    V3      D13'   B12'   delayed
    29    V0      B13    B12    NewViews for 28 from V1, V2, V0; they vote, to V1
    30    V1      D14    B13    delayed
    31    V2      B13'   B12'   NewViews for 30 from V2, V3, V0; they vote, to V3
    32    V3      D14'   B13'   delayed
    33    V0      B14    B13    NewViews for 32 from V1, V2, V0; they vote, to V1
    34    V1      B15    B14    attempt; votes of each V_i to N0..N3
    35    N2      B16'   B15    N0..N3 vote, to N3
    36    N3      D17    B16'   delayed
    37    N0      B16    B15    NewViews for 36 from N0, N1, N2; they vote, to N1; N3 refuses
    38    N1      B17    B16    N0..N3 vote, to N2
    39    N2      B18    B17    to all old and incoming members

The tables give the voters of each block and say that every unlisted delivery is delayed. Read
strictly, that leaves five votes impossible: the voter has never been sent a block it needs.
The replay delivers those blocks with the proposal that needs them and asserts the list.

    row   to   block  why
    v29   V1   B11'   the AggQC of B13 carries Q11', and V1 cannot verify or rank it without B11'
    v31   V3   B12    the AggQC of B13' carries Q12
    v33   V1   B12'   the AggQC of B14 carries Q12'
    v34   V3   B13    an ancestor of B15, sent to V1, V2 and V0 only
    v34   V3   B14    the parent of B15, likewise

None of them changes the recipient's highQC or draws a vote. V3 is taken to view 34 by timeouts
before B14 reaches it, so that B14 has the three voters of its row. The incoming members
likewise receive the chain up to B15 with the votes for it, and the old members B16 and B17
with B18.

The appendix does not say which committee the snapshot B12' of the other branch names. The
replay runs under both choices and is the same in each: no attempt on that branch is certified.
"""

from __future__ import annotations

import pytest

from tests.fig1 import C2, C3, GAMMA_B, N0, N1, N2, N3, RIVAL, RUN_B, V0, V1, V2, V3, N, V, leader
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
from torchsim.node import Dropped, FormedAggQC, Parked
from torchsim.sim.script import Pending
from torchsim.torch import Activated, Completed
from torchsim.types import Block, NewView, Propose, ValidatorId, Vote

MEMBERS = (*V, *N)


@pytest.mark.parametrize("rival", GAMMA_B)
def test_figure_1b(rival: str) -> None:
    # `others` are the members of the committee B12' names that are not in the run already.
    others = RIVAL if rival == "another committee" else ()
    everyone = (*MEMBERS, *others)
    s = script(everyone, GAMMA_B[rival])
    added = Added(s)
    recoveries: list[tuple[Block, tuple[ValidatorId, ...]]] = []

    def final(nodes: tuple[ValidatorId, ...]) -> list[str | None]:
        return [None if (d := s.finalised(v)) is None else s.label(d) for v in nodes]

    def fanout(block: Block) -> set[ValidatorId]:
        """Where the pooled votes for `block` are addressed."""
        return {p.to for p in s.pool if isinstance(p.msg, Vote) and p.msg.digest == block.digest}

    def recovery(name: str, view: int, senders: tuple[ValidatorId, ...]) -> Block:
        """An odd view. The senders reach `view` by timing out, and their NewViews for the
        view before reach its leader, one of them. It proposes `name` on the AggQC; the
        senders vote, and the next leader collects."""
        by = leader(2, view)
        s.advance(senders, view, epoch=2)
        s.deliver_newviews(view - 1, frm=senders, to=by)
        block = s.proposed(name, view=view, by=by)
        assert block.justif == s.aggqc(by, view - 1)
        s.deliver_proposal(block.digest, to=senders)
        assert s.voters(block.digest) == set(senders)
        s.deliver_votes(block.digest, frm=senders, to=[leader(2, view + 1)])
        recoveries.append((block, senders))
        return block

    def delayed(name: str, view: int, on: Block) -> Block:
        """An even view. The collector alone forms the QC of `on` and proposes `name`, which
        reaches nobody: its only vote is the proposer's."""
        by = leader(2, view)
        assert s.qc_formers(on.digest) == {by}
        block = s.proposed(name, view=view, by=by)
        assert block.justif == s.qc(by, on.digest)
        assert s.voters(block.digest) == {by}
        return block

    # --- The fork (Appendix A.3). The prefix holds B10, proposed at view 20.
    s.start()
    b10 = s.proposed("B10", view=20, by=V3)
    s.deliver_proposal(b10.digest, to=V)
    s.deliver_votes(b10.digest, frm=V, to=[V0])
    b11 = s.proposed("B11", view=21, by=V0)
    s.deliver_proposal(b11.digest, to=V)
    s.deliver_votes(b11.digest, frm=V, to=[V1])

    d12 = delayed("D12", 22, b11)
    b11r = recovery("B11'", 23, (V2, V3, V0))  # leaves out V1, which holds Q11
    d12r = delayed("D12'", 24, b11r)
    b12 = recovery("B12", 25, (V1, V2, V0))  # leaves out V3, which holds Q11'
    d13 = delayed("D13", 26, b12)
    b12r = recovery("B12'", 27, (V2, V3, V0))
    d13r = delayed("D13'", 28, b12r)
    b13 = recovery("B13", 29, (V1, V2, V0))
    d14 = delayed("D14", 30, b13)
    b13r = recovery("B13'", 31, (V2, V3, V0))
    d14r = delayed("D14'", 32, b13r)
    b14 = recovery("B14", 33, (V1, V2, V0))

    # The delayed proposals from height 13 on are transition attempts. The two branches have
    # the snapshot blocks B12 and B12', so their votes go to different committees.
    assert [d.tgt for d in (d12, d12r, d13, d13r, d14, d14r)] == [2, 2, 3, 3, 3, 3]
    assert fanout(d13) == fanout(d14) == set(N)
    assert fanout(d13r) == fanout(d14r) == set(others or N)
    # The recovery blocks at height 13 and 14 skip views, so they are churn blocks.
    assert [b.tgt for b in (b13, b13r, b14)] == [2, 2, 2]
    # Each validator still holds the QC of its own branch's tip.
    assert [high_qc(s, v, 2) for v in V] == ["B13", "B14", "B13", "B13'"]
    # Twelve views after B10, the old committee has finalised nothing above it.
    assert final(V) == ["B10"] * 4
    assert steps(s, Activated(3)) == set()
    # Three voters were sent a block of the other branch that no row sends them: the AggQC of
    # the proposal carries its QC.
    assert added() == [(V1, "B11'", "B13"), (V3, "B12", "B13'"), (V1, "B12'", "B14")]

    # --- The handoff (Appendix A.1), on the branch through B12.

    # View 34. B15 follows B14 at the consecutive view: the transition attempt. V3 led view 32
    # and is still there; it reaches view 34 by timing out, and its NewViews are delayed.
    b15 = s.proposed("B15", view=34, by=V1)
    assert b15.justif == s.qc(V1, b14.digest) and b15.tgt == 3
    s.advance([V3], 34, epoch=2)
    s.deliver_proposal(b15.digest, to=V)
    # V3 has been sent neither B13 nor B14. It needs both to check B15 and to find C_3, where
    # its vote goes. B14 arrives below V3's view and gets no vote from it.
    assert added() == [(V3, "B13", "B15"), (V3, "B14", "B15")]
    assert s.voters(b14.digest) == {V1, V2, V0}
    assert s.voters(b15.digest) == set(V) and len(votes_for(s, b15)) == 16
    assert fanout(b15) == set(N)
    assert final(V) == ["B10"] * 4

    # View 35. Every incoming member forms Q15, which activates epoch 3. N2 proposes B16',
    # which completes B14 ->qc B15 -> B16' and finalises the snapshot B12.
    s.deliver_votes(b15.digest, frm=V, to=N)
    assert s.qc_formers(b15.digest) == set(N)
    # An incoming member has been sent nothing so far. To count a vote for B15 it needs the
    # chain up to B15 and the blocks of the QCs that chain carries, B11' and B12' among them.
    needed = ("B10", "B11", "B11'", "B12", "B12'", "B13", "B14", "B15")
    assert sorted(added()) == sorted((n, b, "votes for B15") for n in N for b in needed)
    assert steps(s, Activated(3)) == set(N)
    b16l = s.proposed("B16'", view=35, by=N2)
    s.deliver_proposal(b16l.digest, to=N)
    assert s.voters(b16l.digest) == set(N)
    assert final(N) == ["B12"] * 4
    s.deliver_votes(b16l.digest, frm=N, to=[N3])

    # View 36. Only N3 learns Q16'. Its proposal D17 is delayed.
    d17 = s.proposed("D17", view=36, by=N3)
    assert s.qc_formers(b16l.digest) == {N3}
    assert d17.justif == s.qc(N3, b16l.digest)
    assert [high_qc(s, n, 3) for n in N] == ["B15", "B15", "B15", "B16'"]

    # N0, N1 and N2 time out of view 35, then of view 36. N3's NewView for 36 is delayed.
    q15, q16l = s.qc(N0, b15.digest), s.qc(N3, b16l.digest)
    s.timeout((N0, N1, N2), 35, epoch=3)
    s.timeout((N0, N1, N2), 36, epoch=3)
    s.timeout([N3], 36, epoch=3)
    assert [nv for nv in s.sent(NewView) if nv.view >= 35] == [
        *[NewView(35, q15, n) for n in (N0, N1, N2)],
        *[NewView(36, q15, n) for n in (N0, N1, N2)],
        NewView(36, q16l, N3),
    ]
    s.deliver_newviews(36, frm=(N1, N2), to=N0)

    # View 37. N0 proposes B16 on Q15, a sibling of B16'. N3 refuses to vote: the proposal's
    # QC has source epoch 2 and N3 holds a QC of source epoch 3.
    b16 = s.proposed("B16", view=37, by=N0)
    assert b16.justif == s.aggqc(N0, 36)
    s.deliver_proposal(b16.digest, to=N)
    n3 = instance(s, N3, 3)
    assert n3 is not None and (n3.cur_view, n3.last_voted) == (37, 36)
    assert s.voters(b16.digest) == {N0, N1, N2}
    s.deliver_votes(b16.digest, frm=(N0, N1, N2), to=[N1])

    # View 38. B17 carries Q16, which every incoming member adopts: N3 votes again.
    b17 = s.proposed("B17", view=38, by=N1)
    s.deliver_proposal(b17.digest, to=N)
    assert s.voters(b17.digest) == set(N)
    assert [high_qc(s, n, 3) for n in N] == ["B16"] * 4

    # D17 and the delayed NewViews of epoch 3 arrive. Q16' cannot replace Q16, and D17 gets
    # no further vote. N3 forms an AggQC for view 35 from NewViews carrying Q15; the overlay
    # discards it, its QC having a lower source epoch than N3's highQC.
    def late(p: Pending) -> bool:
        match p.msg:
            case Propose(block):
                return block.digest == d17.digest and p.to in N
            case NewView(view):
                return view >= 35
            case _:
                return False

    blocks, votes = len(s.blocks), len(s.sent(Vote))
    s.release_pooled(late)
    assert all(d17.digest in s.nodes[n].tree for n in N)
    assert [a.agg.view for a in s.outputs(FormedAggQC, N3)] == [35]
    assert (len(s.blocks), len(s.sent(Vote))) == (blocks, votes)
    assert s.voters(d17.digest) == {N3}
    assert [high_qc(s, n, 3) for n in N] == ["B16"] * 4
    assert final(N) == ["B12"] * 4

    # View 39. B18 goes to every old and incoming member. It completes B16 ->qc B17 -> B18,
    # and it carries the QC of B17, the second block of epoch 3 on this branch.
    assert s.outputs(Completed) == []
    s.deliver_votes(b17.digest, frm=N, to=[N2])
    b18 = s.proposed("B18", view=39, by=N2)
    assert steps(s, Completed(2)) == {N2}  # N2 formed the QC of B17
    s.deliver_proposal(b18.digest, to=MEMBERS)
    assert steps(s, Completed(2)) == set(MEMBERS)
    assert final(MEMBERS) == ["B16"] * 8
    # The old members have been sent nothing of epoch 3: B18 comes with B16 and B17.
    assert added() == [(v, b, "B18") for v in V for b in ("B16", "B17")]

    # Everything delayed arrives, at the committee of the other branch too. The votes for B18
    # stay back, or view 40 would start. No block is proposed, no vote is cast, no delayed
    # proposal is certified, and nothing more is finalised.
    blocks, votes = len(s.blocks), len(s.sent(Vote))
    s.release_pooled(lambda p: not (isinstance(p.msg, Vote) and p.msg.digest == b18.digest))
    assert (len(s.blocks), len(s.sent(Vote))) == (blocks, votes)
    for d in (d12, d12r, d13, d13r, d14, d14r, d17):
        assert s.qc_formers(d.digest) == set()
    assert final(everyone) == ["B16"] * len(everyone)
    assert steps(s, Activated(3)) == set(everyone)
    # Each recovery block has the voters of its row and no other.
    assert all(s.voters(block.digest) == set(senders) for block, senders in recoveries)
    # Whatever B12' names, every node runs epoch 3 with the committee read from B12: no node
    # ever holds a certified attempt on the other branch.
    assert committees(s, 2) == {C2} and committees(s, 3) == {C3}

    check_blocks(s, RUN_B)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []
