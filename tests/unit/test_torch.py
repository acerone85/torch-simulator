"""Algorithm 3 and the overlay of Algorithm 2, on the trees of Figure 1."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.fig1 import ANCHOR_NAME, C2, C3, GAMMA, N0, N1, N2, N3, RUN_A, RUN_C, V0, V1, V2, V3, Built, N, Row
from torchsim import torch
from torchsim.fhs import NEVER, EnteredView, Finalised, Instance, Update
from torchsim.gamma import Committees
from torchsim.node import no_payload
from torchsim.torch import Activated, Completed, Overlay
from torchsim.types import Broadcast, NewView, Propose, Send, ValidatorId, Vote


def instance(built: Built, epoch: int, *, high_qc: str, cur_view: int) -> Instance:
    return Instance(
        me=V0,
        epoch=epoch,
        tree=built.tree,
        leader={2: C2, 3: C3}[epoch].leader,
        safe_proposal=torch.safe_proposal,
        try_finalise=torch.try_finalise,
        payload=no_payload,
        high_qc=built.qc(high_qc),
        cur_view=cur_view,
    )


def overlay(built: Built, me: ValidatorId) -> Overlay:
    return Overlay(me, built.tree, Committees(built.tree, GAMMA), no_payload)


def proposal(built: Built, name: str) -> Propose:
    return Propose(built.tree.block(built.digest[name]))


# --- SafeProposal


def test_safe_proposal_checks_the_tags() -> None:
    built = Built(RUN_A[:3])
    b13 = RUN_A[3]
    claims_churn = built.admit(replace(b13, tgt=2))
    assert not torch.safe_proposal(instance(built, 2, high_qc="B12", cur_view=23), claims_churn)
    assert torch.safe_proposal(instance(built, 2, high_qc="B12", cur_view=23), built.admit(b13))


def test_safe_proposal_needs_a_block_of_the_instances_epoch() -> None:
    built = Built(RUN_A)
    b13 = built.digest["B13"]  # source epoch 2
    assert torch.safe_proposal(instance(built, 2, high_qc="B12", cur_view=23), b13)
    assert not torch.safe_proposal(instance(built, 3, high_qc="B12", cur_view=23), b13)


def test_epoch_locking() -> None:
    built = Built(RUN_C)
    b15 = built.digest["B15"]  # a first block of epoch 3 at view 27, on the attempt B14
    # An instance that knows only QCs of epoch 2 accepts it.
    assert torch.safe_proposal(instance(built, 3, high_qc="B13", cur_view=24), b15)
    # One that has seen a QC of epoch 3 refuses every candidate on an attempt of epoch 2,
    # although the QC of B14 has the later view.
    assert not torch.safe_proposal(instance(built, 3, high_qc="B14'", cur_view=25), b15)


# --- TryFinalise


@pytest.mark.parametrize(
    ("rows", "witness_end", "target"),
    [
        (RUN_A, "B11", None),  # the snapshot of epoch 1 lies below the anchor
        (RUN_A, "B12", "B10"),
        (RUN_A, "B13", "B11"),
        (RUN_A, "B14", "B12"),  # the boundary witness finalises the snapshot
        (RUN_A, "B15", "B12"),  # B13 ->qc B14 -> B15, truncated at the snapshot
        (RUN_A, "B16", "B14"),
        (RUN_C, "B14", None),  # B12 -> B13' skips views
        (RUN_C, "B15", "B12"),  # B13' ->qc B14 -> B15, truncated
        (RUN_C, "B16", "B12"),  # B14 ->qc B15 -> B16, truncated
        (RUN_C, "B17", "B15"),
    ],
)
def test_try_finalise_truncates_at_the_snapshot(rows: tuple[Row, ...], witness_end: str, target: str | None) -> None:
    built = Built(rows)
    found = torch.try_finalise(instance(built, 2, high_qc="B10", cur_view=21), built.digest[witness_end])
    assert found == (built.digest[target] if target else None)


# --- the overlay: activation


def test_the_anchor_qc_activates_the_instance_of_its_target_epoch() -> None:
    built = Built(RUN_A[:1])
    assert overlay(built, N1).start(0.0) == [Activated(2), EnteredView(2, 20, timeout=False)]
    # V3 leads view 20 and proposes B10.
    assert overlay(built, V3).start(0.0) == [
        Activated(2),
        EnteredView(2, 20, timeout=False),
        Broadcast(proposal(built, "B10")),
    ]


def test_the_first_event_of_an_epoch_activates_its_instance() -> None:
    built = Built(RUN_A)
    o = overlay(built, N1)
    o.start(0.0)
    assert o.instance(3) is None
    assert o.route(1.0, built.qc("B13")) == [Activated(3), EnteredView(3, 24, timeout=False)]
    inst = o.instance(3)
    assert inst is not None
    assert (inst.high_qc, inst.cur_view, inst.last_voted, inst.last_finalised) == (built.qc("B13"), 24, NEVER, None)
    assert [inst.leader(v) for v in (24, 25, 26)] == [N3, N0, N1]
    assert o.instance(2) is not None  # both instances are Active


# --- the overlay: the stop condition


def test_the_qc_of_the_second_block_of_an_epoch_completes_the_preceding_one() -> None:
    built = Built(RUN_A)
    o = overlay(built, V0)
    o.start(0.0)
    o.route(1.0, built.qc("B13"))
    assert Completed(2) not in o.route(2.0, built.qc("B14"))  # the first block of epoch 3
    assert o.instance(2) is not None
    assert Completed(2) in o.route(3.0, built.qc("B15"))
    assert o.instance(2) is None

    # A Completed instance ignores its events and its timer.
    assert o.route(4.0, proposal(built, "B13")) == []
    assert o.timeout(2, 20) == []


def test_a_completed_epoch_never_starts() -> None:
    built = Built(RUN_A)
    o = overlay(built, V0)
    assert o.route(0.0, built.qc("B15")) == [Activated(3), EnteredView(3, 26, timeout=False)]
    assert o.route(1.0, built.qc("B12")) == []
    assert o.instance(2) is None


# --- the overlay: the source-epoch discard


def test_a_certificate_of_an_older_source_epoch_is_discarded() -> None:
    built = Built(RUN_C)
    b15 = Broadcast(proposal(built, "B15"))  # N2 leads view 27 and would propose it on Q14

    # N2 knows only the QC of the first attempt: Q14, of the second attempt, makes it propose.
    o = overlay(built, N2)
    o.route(0.0, built.qc("B13"))
    assert b15 in o.route(1.0, built.qc("B14"))

    # N2 has seen a QC of epoch 3: Q14 is discarded.
    o = overlay(built, N2)
    o.route(0.0, built.qc("B13"))
    o.route(1.0, built.qc("B14'"))
    assert o.route(2.0, built.qc("B14")) == []
    # The discard applies to certificates only. A proposal on Q14 still reaches the
    # instance, which finalises on it and, being locked, does not vote.
    assert o.route(3.0, Update(built.qc("B14"))) == []
    assert o.route(4.0, proposal(built, "B15")) == [Finalised(3, built.digest["B12"])]


# --- the overlay: the membership filter


def test_a_validator_outside_the_committee_runs_the_instance_and_sends_nothing() -> None:
    built = Built(RUN_A[:1])
    o = overlay(built, N0)
    o.start(0.0)
    assert o.route(1.0, proposal(built, "B10")) == []
    inst = o.instance(2)
    assert inst is not None and inst.last_voted == 20  # it voted; the vote was dropped
    assert o.timeout(2, 20) == [EnteredView(2, 21, timeout=True)]

    member = overlay(built, V1)
    member.start(0.0)
    vote = Send(V0, Vote(20, built.digest["B10"], V1))
    assert member.route(1.0, proposal(built, "B10")) == [vote]
    assert member.timeout(2, 20) == [
        Send(V0, NewView(20, built.qc(ANCHOR_NAME), V1)),  # it has not seen the QC of B10
        EnteredView(2, 21, timeout=True),
    ]


# --- the overlay: vote routing


def test_a_vote_for_a_churn_block_goes_to_the_next_leader() -> None:
    built = Built(RUN_A)
    o = overlay(built, V1)
    o.start(0.0)
    out = o.route(1.0, proposal(built, "B12"))
    assert [x for x in out if isinstance(x, Send)] == [Send(V2, Vote(22, built.digest["B12"], V1))]


def test_a_vote_for_an_attempt_goes_to_every_incoming_member() -> None:
    built = Built(RUN_A)
    o = overlay(built, V0)
    o.start(0.0)
    vote = Vote(23, built.digest["B13"], V0)
    assert o.route(1.0, proposal(built, "B13")) == [
        EnteredView(2, 23, timeout=False),
        Finalised(2, built.digest["B11"]),
        *(Send(n, vote) for n in N),
    ]
    assert o.last_finalised == built.digest["B11"]


def test_last_finalised_is_the_highest_over_the_instances() -> None:
    built = Built(RUN_A)
    o = overlay(built, V0)
    o.start(0.0)
    o.route(1.0, proposal(built, "B13"))  # the instance of epoch 2 finalises B11
    assert Finalised(3, built.digest["B12"]) in o.route(2.0, proposal(built, "B14"))
    assert o.last_finalised == built.digest["B12"]
    o.route(3.0, proposal(built, "B12"))  # the instance of epoch 2 finalises B10, which is lower
    assert o.last_finalised == built.digest["B12"]
