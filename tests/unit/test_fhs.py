"""Algorithm 1: SafeProposal, TryFinalise, the state machine and the aggregator."""

from __future__ import annotations

from dataclasses import replace

from tests.static import C, aggqc, block, committees, extend, instance, qc, tree
from torchsim.fhs import (
    Aggregator,
    EnteredView,
    Update,
    safe_proposal,
    try_finalise,
)
from torchsim.types import QC, AggQC, Broadcast, NewView, Propose, Send, Vote

# --- SafeProposal


def test_safe_proposal_on_the_qc_of_the_preceding_view() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    b2 = extend(t, b1, 2)
    assert safe_proposal(instance(t, 3, cur_view=2), b2)


def test_a_proposal_on_a_qc_must_be_at_the_next_view() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    b3 = extend(t, b1, 3)
    assert not safe_proposal(instance(t, 3, cur_view=3), b3)


def test_safe_proposal_on_an_aggqc() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    b3 = t.add(block(t, 3, aggqc(t, 2, (b1, b1, t.root))))
    assert t.parent(b3) == b1
    assert safe_proposal(instance(t, 3, cur_view=3), b3)


def test_a_proposal_on_an_aggqc_must_be_above_the_view_of_its_greatest_qc() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    b2 = extend(t, b1, 2)
    # An AggQC for view 1 that carries a QC of view 2: the block is at view 2, on B2.
    rival = t.add(block(t, 2, aggqc(t, 1, (b2, b1, b1)), payload=1))
    assert t.parent(rival) == b2
    assert not safe_proposal(instance(t, 3, cur_view=2), rival)


def test_no_vote_below_the_current_view_or_twice_in_a_view() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    b2 = extend(t, b1, 2)
    assert not safe_proposal(instance(t, 3, cur_view=3), b2)

    voted = instance(t, 3, cur_view=2)
    voted.last_voted = 2
    assert not safe_proposal(voted, b2)


# --- TryFinalise


def test_try_finalise_needs_a_qc_link_then_a_link() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    b2 = extend(t, b1, 2)
    b3 = extend(t, b2, 3)
    inst = instance(t, 0)
    assert try_finalise(inst, b3) == b1
    assert try_finalise(inst, b2) == t.root
    assert try_finalise(inst, b1) is None  # the root has no parent

    # B1 ->qc B2 -> B5: the second link may skip views.
    b5 = t.add(block(t, 5, aggqc(t, 4, (b2, b2, b1))))
    assert try_finalise(inst, b5) == b1

    # B1 -> B4 -> B5': the first link skips views, so nothing is final.
    b4 = t.add(block(t, 4, aggqc(t, 3, (b1, b1, b1))))
    b5r = extend(t, b4, 5)
    assert try_finalise(inst, b5r) is None


# --- the state machine


def test_the_leader_proposes_once_in_a_view() -> None:
    t = tree()
    leader, other = instance(t, 0), instance(t, 1)

    (out,) = leader.on_event(0.0, t.root_qc())
    assert isinstance(out, Broadcast) and isinstance(out.msg, Propose)
    b1 = out.msg.block
    assert (b1.view, b1.proposer, b1.justif, b1.tgt, b1.estart) == (1, 0, t.root_qc(), 0, 0)

    assert leader.on_event(0.0, t.root_qc()) == []
    assert other.on_event(0.0, t.root_qc()) == []


def test_a_voter_votes_once_and_sends_the_vote_to_the_next_leader() -> None:
    t = tree()
    first = block(t, 1, t.root_qc())
    second = replace(first, payload=1)  # the leader equivocates
    t.add(first)
    t.add(second)
    inst = instance(t, 3)

    assert inst.on_event(0.0, Propose(first)) == [Send(C.leader(2), Vote(1, first.digest, 3))]
    assert (inst.cur_view, inst.last_voted) == (1, 1)
    assert inst.on_event(0.0, Propose(second)) == []


def test_a_timeout_sends_the_high_qc_to_the_next_leader_and_leaves_the_view() -> None:
    t = tree()
    inst = instance(t, 2, cur_view=3)
    assert inst.on_timeout(2) == []
    assert inst.on_timeout(4) == []
    assert inst.on_timeout(3) == [
        Send(C.leader(4), NewView(3, t.root_qc(), 2)),
        EnteredView(0, 4, timeout=True),
    ]
    assert inst.cur_view == 4
    assert inst.on_timeout(3) == []


def test_an_update_advances_the_high_qc_and_the_view_but_draws_no_proposal() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    b2 = extend(t, b1, 2)
    inst = instance(t, C.leader(3))

    assert inst.on_event(0.0, Update(qc(t, b2))) == [EnteredView(0, 3, timeout=False)]
    assert inst.high_qc == qc(t, b2)

    # A smaller QC changes nothing.
    assert inst.on_event(0.0, Update(qc(t, b1))) == []
    assert (inst.high_qc, inst.cur_view) == (qc(t, b2), 3)


def test_a_certificate_for_a_view_already_left_draws_no_proposal() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    inst = instance(t, C.leader(2), cur_view=5)
    assert inst.on_event(0.0, qc(t, b1)) == []
    assert inst.cur_view == 5


# --- the aggregator


def _aggregator(me: int) -> tuple[Aggregator, int]:
    """An aggregator at `me` whose tree holds B1, proposed at view 1."""
    t = tree()
    b1 = extend(t, t.root, 1)
    return Aggregator(me, t, committees(t)), b1


def test_the_next_leader_forms_the_qc_at_the_quorum() -> None:
    agg, b1 = _aggregator(C.leader(2))
    assert agg.on_vote(Vote(1, b1, 3)) is None
    assert agg.on_vote(Vote(1, b1, 3)) is None  # a repeated vote
    assert agg.on_vote(Vote(1, b1, 9)) is None  # not a member
    assert agg.on_vote(Vote(2, b1, 2)) is None  # the wrong view
    assert agg.on_vote(Vote(1, b1, 0)) is None
    assert agg.on_vote(Vote(1, b1, 1)) == QC(b1, 1, frozenset({3, 0, 1}))
    assert agg.on_vote(Vote(1, b1, 2)) is None  # formed once


def test_only_the_next_leader_collects_votes() -> None:
    agg, b1 = _aggregator(C.leader(3))
    assert [agg.on_vote(Vote(1, b1, s)) for s in C.members] == [None] * 4


def test_votes_that_arrive_before_the_block_are_counted_when_it_arrives() -> None:
    t = tree()
    agg = Aggregator(C.leader(2), t, committees(t))
    b1 = block(t, 1, t.root_qc())
    assert [agg.on_vote(Vote(1, b1.digest, s)) for s in (0, 1, 2, 3)] == [None] * 4
    t.add(b1)
    assert agg.on_block(b1.digest) == QC(b1.digest, 1, frozenset({0, 1, 2}))
    assert agg.on_block(b1.digest) is None


def test_qc_verification() -> None:
    agg, b1 = _aggregator(0)
    assert agg.valid_qc(QC(b1, 1, frozenset({0, 1, 2})))
    assert agg.valid_qc(QC(b1, 1, frozenset({0, 1, 2, 3})))
    assert not agg.valid_qc(QC(b1, 1, frozenset({0, 1})))  # below the quorum
    assert not agg.valid_qc(QC(b1, 1, frozenset({0, 1, 9})))  # a signer outside the committee
    assert not agg.valid_qc(QC(b1, 2, frozenset({0, 1, 2})))  # not the block's view
    assert not agg.valid_qc(QC(12345, 1, frozenset({0, 1, 2})))  # a block the node lacks


def test_the_anchor_qc_is_valid_by_convention() -> None:
    t = tree()
    agg = Aggregator(0, t, committees(t))
    assert agg.valid_qc(t.root_qc())
    assert not agg.valid_qc(QC(t.root, 1, frozenset()))


def test_the_next_leader_forms_the_aggqc_at_the_quorum() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    agg = Aggregator(C.leader(4), t, committees(t))
    nvs = [NewView(3, qc(t, b1), 1), NewView(3, t.root_qc(), 0), NewView(3, qc(t, b1), 2)]

    assert agg.on_newview(nvs[0]) is None
    assert agg.on_newview(nvs[0]) is None
    assert agg.on_newview(NewView(2, qc(t, b1), 3)) is None  # another view, another leader
    assert agg.on_newview(nvs[1]) is None
    formed = agg.on_newview(nvs[2])
    assert formed == AggQC(3, tuple(nvs))
    assert agg.on_newview(NewView(3, qc(t, b1), 3)) is None  # formed once
    assert t.qc_of(formed) == qc(t, b1)

    other = Aggregator(C.leader(3), t, committees(t))
    assert [other.on_newview(nv) for nv in nvs] == [None] * 3


def test_aggregator_reconsiders_aggqc_when_a_later_newview_carries_a_higher_qc() -> None:
    """Appendix D, Lemma lem:sync-recovery-proposal: a later NewView with a higher QC
    produces a new AggQC selecting the 2f + 1 greatest carried QCs."""
    t = tree()
    b1 = extend(t, t.root, 1)
    agg = Aggregator(C.leader(4), t, committees(t))
    # First quorum carries only the root QC.
    assert agg.on_newview(NewView(3, t.root_qc(), 0)) is None
    assert agg.on_newview(NewView(3, t.root_qc(), 1)) is None
    first = agg.on_newview(NewView(3, t.root_qc(), 2))
    assert first is not None and t.qc_of(first) == t.root_qc()
    # Fourth NewView carries the higher QC for B1: aggregator reconsiders and emits a new AggQC.
    better = agg.on_newview(NewView(3, qc(t, b1), 3))
    assert better is not None and t.qc_of(better) == qc(t, b1)
    assert len(better.newviews) == C.quorum


def test_aggqc_verification() -> None:
    t = tree()
    b1 = extend(t, t.root, 1)
    agg = Aggregator(0, t, committees(t))
    good = aggqc(t, 3, (b1, b1, t.root))
    a, b, c = good.newviews

    assert agg.valid_aggqc(good)
    assert agg.valid_justif(good)
    assert not agg.valid_aggqc(AggQC(3, (a, b)))  # below the quorum
    assert not agg.valid_aggqc(AggQC(3, (a, b, replace(c, sender=a.sender))))  # a sender twice
    assert not agg.valid_aggqc(AggQC(3, (a, b, replace(c, view=2))))  # a NewView for another view
    assert not agg.valid_aggqc(AggQC(3, (a, b, replace(c, sender=9))))  # a sender outside
    weak = replace(c, qc=QC(b1, 1, frozenset({0, 1})))
    assert not agg.valid_aggqc(AggQC(3, (a, b, weak)))  # an invalid QC inside
