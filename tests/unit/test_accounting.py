"""Tests for message and byte accounting (`torchsim.sim.accounting`)."""

from __future__ import annotations

import pytest

from torchsim.chain import GENESIS, Tree
from torchsim.gamma import Committee, PoolGamma
from torchsim.rules import Rules
from torchsim.sim.accounting import MessageAccountant, MessageRow, SizeModel
from torchsim.types import QC, AggQC, Block, Intent, NewView, Propose, Vote


def test_size_model_formulas() -> None:
    sm = SizeModel()

    # Bitmap rounding: ceil(n / 8).
    assert sm.bitmap_bytes(1) == 1
    assert sm.bitmap_bytes(4) == 1
    assert sm.bitmap_bytes(8) == 1
    assert sm.bitmap_bytes(9) == 2
    assert sm.bitmap_bytes(16) == 2
    assert sm.bitmap_bytes(256) == 32

    # QC size: digest(32) + view(8) + agg_sig(64) + bitmap(n).
    assert sm.qc_bytes(4) == 32 + 8 + 64 + 1
    assert sm.qc_bytes(16) == 32 + 8 + 64 + 2
    assert sm.qc_bytes(256) == 32 + 8 + 64 + 32

    # AggQC size: view(8) + agg_sig(64) + bitmap(n) + k * (digest(32) + view(8) + bitmap(n)).
    gqc = QC(GENESIS.block.digest, 0, frozenset({0, 1, 2}))
    nvs = tuple(NewView(view=5, qc=gqc, sender=i) for i in range(3))
    agg = AggQC(view=5, newviews=nvs)
    bm4 = sm.bitmap_bytes(4)
    expected_agg = 8 + 64 + bm4 + 3 * (32 + 8 + bm4)
    assert sm.aggqc_bytes(agg, 4) == expected_agg

    # Block sizes: anchor (no justif), QC-justified with payload, AggQC-justified with payload.
    assert sm.block_bytes(GENESIS.block, 4) == 96
    b_qc = Block(view=1, proposer=0, justif=gqc, payload=10, tgt=0, estart=0)
    assert sm.block_bytes(b_qc, 4) == 96 + sm.qc_bytes(4) + 10 * 256
    b_agg = Block(view=6, proposer=1, justif=agg, payload=3, tgt=0, estart=0)
    assert sm.block_bytes(b_agg, 4) == 96 + expected_agg + 3 * 256

    # Message sizes across all four Message variants.
    assert sm.message_bytes(Propose(b_qc), 4) == sm.block_bytes(b_qc, 4)
    assert sm.message_bytes(Vote(1, b_qc.digest, 0), 4) == sm.vote_bytes
    assert sm.message_bytes(NewView(2, gqc, 0), 4) == sm.newview_overhead + sm.qc_bytes(4)
    assert sm.message_bytes(Intent(0, 2, 0), 4) == sm.intent_bytes


def test_accountant_separates_propose_disseminate_and_tracks_attempt_fanout() -> None:
    # Two disjoint committees of size n = 4, M = 3.
    # Epoch 0: pool0 = (0, 1, 2, 3), Epoch 1: pool1 = (4, 5, 6, 7).
    # Height 1 (view 1) is the snapshot churn block (src=0, tgt=0, attempt=False).
    # Height 2 (view 2) extending height 1 at consecutive view is an attempt (src=0, tgt=1, attempt=True).
    n = 4
    pool0 = Committee((0, 1, 2, 3))
    pool1 = Committee((4, 5, 6, 7))
    all_nodes = pool0.members + pool1.members
    rules = Rules(minlen=3)
    gamma = PoolGamma((pool0, pool1))
    sm = SizeModel()
    acc = MessageAccountant(GENESIS, rules, gamma, committee_size=n, size_model=sm)

    # Helper tree to derive exact protocol tags.
    ref = Tree(GENESIS, rules)
    gqc = ref.root_qc()

    # --- View 1: churn block B1 (height 1, snapshot of epoch 0) ---
    t1 = ref.derive_tags(GENESIS.block.digest, view=1)
    b1 = Block(view=1, proposer=pool0.leader(1), justif=gqc, payload=5, tgt=t1.tgt, estart=t1.estart)
    ref.add(b1)
    assert not ref.is_attempt(b1.digest)

    # Proposer broadcasts Propose(B1) to all 2n validators.
    for dst in all_nodes:
        acc.record(b1.proposer, dst, Propose(b1))

    # All n members of pool0 vote for B1 and send to next leader in pool0 (O(n) votes).
    next_leader_v2 = pool0.leader(2)
    for voter in pool0.members:
        acc.record(voter, next_leader_v2, Vote(view=1, digest=b1.digest, sender=voter))

    # --- View 2: transition attempt B2 (height 2, src=0, tgt=1) ---
    qc1 = QC(b1.digest, b1.view, frozenset(pool0.members[:3]))
    t2 = ref.derive_tags(b1.digest, view=2)
    b2 = Block(view=2, proposer=next_leader_v2, justif=qc1, payload=4, tgt=t2.tgt, estart=t2.estart)
    ref.add(b2)
    assert ref.is_attempt(b2.digest)

    # Proposer broadcasts Propose(B2) to all 2n validators.
    for dst in all_nodes:
        acc.record(b2.proposer, dst, Propose(b2))

    # Boundary fanout: all n members of pool0 send Vote(B2) to EVERY member of pool1 (O(n^2) votes).
    # Each incoming member in pool1 receives exactly n inbound votes.
    for voter in pool0.members:
        for incoming in pool1.members:
            acc.record(voter, incoming, Vote(view=2, digest=b2.digest, sender=voter))

    # Also record a NewView and an Intent in view 3.
    nv = NewView(view=3, qc=qc1, sender=0)
    acc.record(0, 1, nv)
    acc.record(2, 1, NewView(view=3, qc=qc1, sender=2))
    intent = Intent(epoch=0, view=3, sender=0)
    for dst in pool0.members:
        acc.record(0, dst, intent)

    b1_bytes = sm.block_bytes(b1, n)
    b2_bytes = sm.block_bytes(b2, n)
    nv_bytes = sm.message_bytes(nv, n)
    intent_bytes = sm.intent_bytes

    rows = acc.rows()
    by_key = {(r.view, r.msg_type, r.attempt): r for r in rows}

    # Rows are sorted deterministically by (view, msg_type, attempt).
    assert rows == sorted(rows, key=lambda r: (r.view, r.msg_type, r.attempt))

    # View 1 (churn): Propose goes to pool0 (n), Disseminate goes to pool1 (n), Vote goes to 1 leader (n).
    assert by_key[1, "Propose", False] == MessageRow(
        view=1,
        msg_type="Propose",
        attempt=False,
        count=n,
        bytes=n * b1_bytes,
        peak_inbound_msgs=1,
        peak_inbound_bytes=b1_bytes,
    )
    assert by_key[1, "Disseminate", False] == MessageRow(
        view=1,
        msg_type="Disseminate",
        attempt=False,
        count=n,
        bytes=n * b1_bytes,
        peak_inbound_msgs=1,
        peak_inbound_bytes=b1_bytes,
    )
    assert by_key[1, "Vote", False] == MessageRow(
        view=1,
        msg_type="Vote",
        attempt=False,
        count=n,
        bytes=n * sm.vote_bytes,
        peak_inbound_msgs=n,
        peak_inbound_bytes=n * sm.vote_bytes,
    )

    # View 2 (attempt): Propose and Disseminate tagged attempt=True; Vote fanout is n^2 total
    # with peak_inbound_msgs = n per incoming member (NOT n^2).
    assert by_key[2, "Propose", True] == MessageRow(
        view=2,
        msg_type="Propose",
        attempt=True,
        count=n,
        bytes=n * b2_bytes,
        peak_inbound_msgs=1,
        peak_inbound_bytes=b2_bytes,
    )
    assert by_key[2, "Disseminate", True] == MessageRow(
        view=2,
        msg_type="Disseminate",
        attempt=True,
        count=n,
        bytes=n * b2_bytes,
        peak_inbound_msgs=1,
        peak_inbound_bytes=b2_bytes,
    )
    assert by_key[2, "Vote", True] == MessageRow(
        view=2,
        msg_type="Vote",
        attempt=True,
        count=n * n,
        bytes=n * n * sm.vote_bytes,
        peak_inbound_msgs=n,
        peak_inbound_bytes=n * sm.vote_bytes,
    )

    # View 3: NewView and Intent both tagged attempt=False.
    assert by_key[3, "NewView", False] == MessageRow(
        view=3,
        msg_type="NewView",
        attempt=False,
        count=2,
        bytes=2 * nv_bytes,
        peak_inbound_msgs=2,
        peak_inbound_bytes=2 * nv_bytes,
    )
    assert by_key[3, "Intent", False] == MessageRow(
        view=3,
        msg_type="Intent",
        attempt=False,
        count=n,
        bytes=n * intent_bytes,
        peak_inbound_msgs=1,
        peak_inbound_bytes=intent_bytes,
    )

    # Peak inbound per view combines all message types received by any single dst in that view:
    # - View 1: next_leader_v2 received 1 Propose + n Votes.
    # - View 2: each member of pool1 received 1 Disseminate + n Votes.
    # - View 3: validator 1 received 2 NewViews + 1 Intent.
    peaks = acc.peak_inbound_per_view()
    assert peaks == {
        1: (1 + n, b1_bytes + n * sm.vote_bytes),
        2: (1 + n, b2_bytes + n * sm.vote_bytes),
        3: (3, 2 * nv_bytes + intent_bytes),
    }

    # Summary totals across all types plus attempt_votes / ordinary_votes split.
    assert acc.summary() == {
        "Propose": 2 * n,
        "Disseminate": 2 * n,
        "Vote": n + n * n,
        "NewView": 2,
        "Intent": n,
        "attempt_votes": n * n,
        "ordinary_votes": n,
    }


def test_accountant_handles_unadmitted_blocks_and_unknown_votes() -> None:
    pool0 = Committee((0, 1, 2, 3))
    rules = Rules(minlen=3)
    gamma = PoolGamma((pool0,))
    acc = MessageAccountant(GENESIS, rules, gamma, committee_size=4)

    # A block referencing an unknown parent digest cannot be admitted to the tree yet;
    # record() should fall back to Propose with attempt=False rather than raising UnknownBlock.
    orphan_qc = QC(digest=999999, view=5, signers=frozenset({0, 1, 2}))
    orphan = Block(view=6, proposer=0, justif=orphan_qc, payload=1, tgt=0, estart=0)
    acc.record(0, 7, Propose(orphan))
    acc.record(0, 1, Vote(view=6, digest=orphan.digest, sender=0))

    rows = acc.rows()
    assert [(r.view, r.msg_type, r.attempt, r.count) for r in rows] == [
        (6, "Propose", False, 1),
        (6, "Vote", False, 1),
    ]
    assert acc.summary()["ordinary_votes"] == 1
    assert acc.summary()["attempt_votes"] == 0


def test_accountant_rejects_non_positive_committee_size() -> None:
    pool0 = Committee((0, 1, 2, 3))
    with pytest.raises(ValueError, match="committee_size"):
        MessageAccountant(GENESIS, Rules(minlen=3), PoolGamma((pool0,)), committee_size=0)
