"""Scripted replays of all seven single-mechanism ablations (a)-(g).

Each test runs honest validators on the real Torch protocol (`Node`, `Overlay`, `Instance`,
`Aggregator`) under the scripted driver (`Script`). Honest blocks, votes and NewViews are
never fabricated; `Script.inject` is used only for Byzantine validators, and only with
certificates built from honest signatures actually sent to them (plus their own where a
Byzantine signer participates).

Ablations covered:
  (a) Derivation snapshot shifted one height up (`snapshot_offset=1`) -> safety violation.
  (b) Epoch locking disabled (`epoch_locking=False`) -> safety violation.
  (c) Mixed-source witnesses under intact Torch (`Rules(minlen=4)`) -> safety preserved.
  (d) Finality truncation disabled (`truncation=False`) -> safety violation.
  (e) Stop condition on first block (`stop_offset=0`) -> premature completion without
      any honest incoming own-source QC.
  (f) View-only QC order (`view_only_qc_order=True`) -> repeating first-block livelock.
  (g) Boundary fanout disabled (`boundary_fanout=False`) -> phase-locked starvation.

Each failure ablation also includes a control check under intact Torch rules confirming
that the failure disappears when the mechanism is enabled.
"""

from __future__ import annotations

from collections.abc import Iterable

from tests.replay.figure import high_qc, instance, steps
from torchsim.chain import Anchor, Tree, anchor
from torchsim.fhs import Finalised, qc_witness
from torchsim.gamma import Committee, Gamma, TableGamma
from torchsim.node import Dropped, Parked, torch_node
from torchsim.rules import Rules
from torchsim.sim.script import Script
from torchsim.torch import Activated, Completed
from torchsim.types import QC, Block, Digest, NewView, Propose, ValidatorId, Vote

O: tuple[ValidatorId, ...] = (0, 1, 2, 3)
N: tuple[ValidatorId, ...] = (4, 5, 6, 7)
O0, O1, O2, O3 = O
N0, N1, N2, N3 = N
ALL: tuple[ValidatorId, ...] = (*O, *N)
M = 4

# Common anchor for ablations (a)-(f): height 9, view 19, src=1, tgt=2, estart=6.
# B10 starts epoch 2 at height 10, view 20, estart=10, M=4, snapshot height=12.
ANCHOR_AF = anchor(height=9, view=19, src=1, tgt=2, estart=6)

# Anchor for ablation (g): height 9, view 38, src=1, tgt=2, estart=6.
# B10 starts epoch 2 at height 10, view 39, estart=10, M=4, snapshot height=12.
ANCHOR_G = anchor(height=9, view=38, src=1, tgt=2, estart=6)

# Standard old committee for ablations (a)-(e):
# leaders for v20..v28 are O1, O2, O3, O0, O1, O2, O3, O0, O1.
C2_STANDARD = Committee(O, leader_offset=2)


def _script(root: Anchor, rules: Rules, gamma: Gamma, nodes: tuple[ValidatorId, ...] = ALL) -> Script:
    s = Script([torch_node(v, root, rules, gamma) for v in nodes])
    s.names[root.block.digest] = f"A{root.height}"
    return s


def _reference_tree(s: Script, root: Anchor, rules: Rules) -> Tree:
    """Build a combined tree containing every block proposed or injected in the run."""
    tree = Tree(root, rules)
    for block in s.blocks.values():
        tree.add(block)
    return tree


def _comparable(tree: Tree, a: Digest, b: Digest) -> bool:
    """True iff `a` and `b` lie on the same branch (one is an ancestor of the other)."""
    ha, hb = tree.height(a), tree.height(b)
    if ha >= hb:
        return tree.ancestor_at(a, hb) == b
    return tree.ancestor_at(b, ha) == a


def _received_vote_signers(s: Script, digest: Digest, to: ValidatorId) -> set[ValidatorId]:
    """Senders whose vote for `digest` was sent to `to` (waiting in pool or delivered)."""
    return {
        p.frm
        for p in s.pool
        if p.to == to and isinstance(p.msg, Vote) and p.msg.digest == digest
    }


def _vote_recipients(s: Script, digest: Digest) -> set[ValidatorId]:
    """Distinct recipients of pooled votes for `digest`."""
    return {p.to for p in s.pool if isinstance(p.msg, Vote) and p.msg.digest == digest}


def _finalised_digests(s: Script, node: ValidatorId) -> list[Digest]:
    """Every block digest for which `node` emitted a Finalised note, in order."""
    return [f.digest for f in s.outputs(Finalised, node)]


def _run_standard_prefix(s: Script, old_voters: Iterable[ValidatorId] = O) -> tuple[Block, Block, Block]:
    """Run B10 (v20, O1), B11 (v21, O2), B12 (v22, O3), certifying B12 at O0."""
    voters = tuple(old_voters)
    s.start()
    b10 = s.proposed("B10", view=20, by=O1)
    s.deliver_proposal(b10.digest, to=voters)
    s.deliver_votes(b10.digest, frm=voters, to=[O2])

    b11 = s.proposed("B11", view=21, by=O2)
    s.deliver_proposal(b11.digest, to=voters)
    s.deliver_votes(b11.digest, frm=voters, to=[O3])

    b12 = s.proposed("B12", view=22, by=O3)
    s.deliver_proposal(b12.digest, to=voters)
    s.deliver_votes(b12.digest, frm=voters, to=[O0])
    assert s.qc_formers(b12.digest) == {O0}
    return b10, b11, b12


def _retry_attempt_o1_o2(
    s: Script, b13: Block, *, churn_name: str = "B13'", retry_name: str = "B14'"
) -> tuple[Block, Block]:
    """From view 23 (where O0..O3 voted for attempt B13), O times out of v23, O1 proposes
    churn at v24 on AggQC(23) carrying Q(B12), and O2 proposes retry attempt at v25."""
    s.timeout(O, 23, epoch=2)
    s.deliver_newviews(23, frm=(O0, O2), to=O1)
    churn = s.proposed(churn_name, view=24, by=O1)
    assert churn.justif == s.aggqc(O1, 23) and churn.tgt == 2
    s.deliver_proposal(churn.digest, to=O)
    s.deliver_votes(churn.digest, frm=O, to=[O2])

    retry = s.proposed(retry_name, view=25, by=O2)
    assert retry.justif == s.qc(O2, churn.digest) and retry.tgt == 3
    s.deliver_proposal(retry.digest, to=O)
    assert s.voters(retry.digest) == set(O)
    return churn, retry


# ---------------------------------------------------------------------------
# Ablation (a): Derivation snapshot shifted one height up (snapshot_offset=1)
# ---------------------------------------------------------------------------


def test_ablation_a_snapshot_offset_breaks_safety() -> None:
    """Ablation (a): deriving C_{e+1} at height estart + M - 1 (snapshot_offset=1) while
    finality truncation stays at height estart + M - 2 lets two conflicting branches above
    the truncated snapshot derive disjoint incoming committees and finalise conflicting blocks,
    even when all 8 validators are honest."""
    c3_upper = Committee(N, leader_offset=3)  # v24..v26: N0, N1, N2
    c3_lower = Committee(O, leader_offset=2)  # v26..v28: O3, O0, O1
    rules = Rules(minlen=M, snapshot_offset=1)
    # Under snapshot_offset=1, epoch 1's derivation snapshot is height 9 (anchor A9, view 19),
    # and epoch 2's is height 13: B13 (view 23) -> N on the upper branch, and B13' (view 24) -> O
    # on the lower branch.
    gamma = TableGamma({2: C2_STANDARD}, {(2, 19): C2_STANDARD, (3, 23): c3_upper, (3, 24): c3_lower})
    s = _script(ANCHOR_AF, rules, gamma)

    _b10, _b11, _b12 = _run_standard_prefix(s)

    # Upper attempt B13 (v23, O0) reads itself (height 13, view 23) and names C3 = N.
    b13 = s.proposed("B13", view=23, by=O0)
    assert b13.tgt == 3
    s.deliver_proposal(b13.digest, to=O)
    assert _vote_recipients(s, b13.digest) == set(N)

    # Lower branch: O times out of v23, recovers with churn B13' (v24, height 13), and
    # proposes retry attempt B14' (v25, height 14) which reads B13' (view 24) and names C3' = O.
    _b13p, b14p = _retry_attempt_o1_o2(s, b13)
    assert _vote_recipients(s, b14p.digest) == set(O)

    # Upper branch certifies B14 (v24, N0), B15 (v25, N1), B16 (v26, N2) -> N finalises B14.
    s.deliver_votes(b13.digest, frm=O, to=N)
    assert s.qc_formers(b13.digest) == set(N)
    b14 = s.proposed("B14", view=24, by=N0)
    s.deliver_proposal(b14.digest, to=N)
    s.deliver_votes(b14.digest, frm=N, to=[N1])
    b15 = s.proposed("B15", view=25, by=N1)
    s.deliver_proposal(b15.digest, to=N)
    s.deliver_votes(b15.digest, frm=N, to=[N2])
    b16 = s.proposed("B16", view=26, by=N2)
    s.deliver_proposal(b16.digest, to=N)

    # Lower branch certifies B15' (v26, O3), B16' (v27, O0), B17' (v28, O1) -> O finalises B15'.
    s.deliver_votes(b14p.digest, frm=O, to=O)
    assert s.qc_formers(b14p.digest) == set(O)
    b15p = s.proposed("B15'", view=26, by=O3)
    s.deliver_proposal(b15p.digest, to=O)
    s.deliver_votes(b15p.digest, frm=O, to=[O0])
    b16p = s.proposed("B16'", view=27, by=O0)
    s.deliver_proposal(b16p.digest, to=O)
    s.deliver_votes(b16p.digest, frm=O, to=[O1])
    b17p = s.proposed("B17'", view=28, by=O1)
    s.deliver_proposal(b17p.digest, to=O)

    # Safety violation: honest N finalised B14 while honest O finalised conflicting B15'.
    assert [s.finalised(n) for n in N] == [b14.digest] * 4
    assert [s.finalised(o) for o in O] == [b15p.digest] * 4
    ref = _reference_tree(s, ANCHOR_AF, rules)
    assert not _comparable(ref, b14.digest, b15p.digest)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


def test_ablation_a_control_intact_snapshot_derives_same_committee() -> None:
    """Control for ablation (a): with snapshot_offset=0, both B13 and B14' read snapshot B12
    (height 12, view 22) and derive the same incoming committee C3."""
    c3 = Committee(N, leader_offset=3)
    rules = Rules(minlen=M, snapshot_offset=0)
    gamma = TableGamma({2: C2_STANDARD}, {(3, 22): c3})
    s = _script(ANCHOR_AF, rules, gamma)

    _run_standard_prefix(s)
    b13 = s.proposed("B13", view=23, by=O0)
    s.deliver_proposal(b13.digest, to=O)
    _b13p, b14p = _retry_attempt_o1_o2(s, b13)

    # Both attempts resolve C_tgt to the same committee C3 (all votes fan out to N).
    for o in O:
        assert s.nodes[o].committees.of_target(b13.digest) == c3
        assert s.nodes[o].committees.of_target(b14p.digest) == c3
    assert _vote_recipients(s, b13.digest) == set(N)
    assert _vote_recipients(s, b14p.digest) == set(N)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


# ---------------------------------------------------------------------------
# Ablation (b): Without epoch locking (epoch_locking=False)
# ---------------------------------------------------------------------------


def _run_ablation_b_prefix(
    rules: Rules,
) -> tuple[Script, Block, Block, Block, Block, Block, Block]:
    """Run ablations (b)/(d) setup up through N3 equivocating at v26 with B15' and B16."""
    c3 = Committee(N, leader_offset=2)  # v24..v28: N1, N2, N3(Byz), N0, N1
    gamma = TableGamma({2: C2_STANDARD}, {(3, 22): c3})
    s = _script(ANCHOR_AF, rules, gamma)

    _b10, _b11, _b12 = _run_standard_prefix(s)

    # Attempt B13 (v23, O0) and retry B13' (v24, O1) -> B14' (v25, O2).
    b13 = s.proposed("B13", view=23, by=O0)
    s.deliver_proposal(b13.digest, to=O)
    _b13p, b14p = _retry_attempt_o1_o2(s, b13)

    # Incoming honest N0, N1, N2 build B14 (v24, N1) -> B15 (v25, N2) on Q(B13).
    honest_n = (N0, N1, N2)
    s.deliver_votes(b13.digest, frm=O, to=honest_n)
    b14 = s.proposed("B14", view=24, by=N1)
    s.deliver_proposal(b14.digest, to=honest_n)
    s.deliver_votes(b14.digest, frm=honest_n, to=[N2])

    b15 = s.proposed("B15", view=25, by=N2)
    s.deliver_proposal(b15.digest, to=honest_n)
    assert s.voters(b15.digest) == set(honest_n)
    assert [high_qc(s, n, 3) for n in honest_n] == ["B14"] * 3

    # Byzantine N3 received honest votes for B14' (from O) and for B15 (from N0, N1, N2).
    assert {O0, O1, O2} <= _received_vote_signers(s, b14p.digest, N3)
    assert {N0, N1, N2} == _received_vote_signers(s, b15.digest, N3)
    q14p = QC(b14p.digest, 25, frozenset({O0, O1, O2}))
    q15 = QC(b15.digest, 25, frozenset({N0, N1, N2}))

    # At view 26, Byzantine N3 equivocates: B15' on Q(B14') and uncertified B16 on Q(B15).
    b15p = Block(view=26, proposer=N3, justif=q14p, payload=0, tgt=3, estart=15)
    b16 = Block(view=26, proposer=N3, justif=q15, payload=0, tgt=3, estart=14)
    for to in honest_n:
        s.inject(N3, to, Propose(b15p), name="B15'")
        s.inject(N3, to, Propose(b16), name="B16")
    return s, b13, b14, b15, b14p, b15p, b16


def test_ablation_b_without_epoch_locking_breaks_safety() -> None:
    """Ablation (b): lifting epoch locking from SafeProposal lets honest incoming validators
    holding own-source Q(B14) vote for a Byzantine equivocating first block B15' justified by
    cross-epoch Q(B14'), certifying B15' and finalising conflicting blocks B14 and B15'."""
    rules = Rules(minlen=M, epoch_locking=False)
    s, _b13, b14, _b15, _b14p, b15p, b16 = _run_ablation_b_prefix(rules)
    honest_n = (N0, N1, N2)

    # Deliver B15' first: without epoch locking, honest N0, N1, N2 all vote for B15'
    # despite holding own-source Q(B14).
    s.deliver_proposal(b15p.digest, to=honest_n)
    assert s.voters(b15p.digest) == set(honest_n)

    # Deliver B16 next: processing B16 finalises B14 at N0, N1, N2 (no vote since lastVoted=26).
    s.deliver_proposal(b16.digest, to=honest_n)
    for n in honest_n:
        assert b14.digest in _finalised_digests(s, n)
    assert s.voters(b16.digest) == set()

    # Meanwhile votes for B15' reach N0 -> Q(B15') (view 26 > view 25 of Q(B15)) ->
    # B16' (v27, N0) -> B17' (v28, N1) -> honest N0, N1, N2 finalise B15'!
    s.deliver_votes(b15p.digest, frm=honest_n, to=[N0])
    b16p = s.proposed("B16'", view=27, by=N0)
    s.deliver_proposal(b16p.digest, to=honest_n)
    s.deliver_votes(b16p.digest, frm=honest_n, to=[N1])
    b17p = s.proposed("B17'", view=28, by=N1)
    s.deliver_proposal(b17p.digest, to=honest_n)

    # Safety violation: honest N0, N1, N2 finalised BOTH B14 and conflicting B15'.
    for n in honest_n:
        fin = _finalised_digests(s, n)
        assert b14.digest in fin and b15p.digest in fin
        assert s.finalised(n) == b15p.digest
    ref = _reference_tree(s, ANCHOR_AF, rules)
    assert not _comparable(ref, b14.digest, b15p.digest)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


def test_ablation_b_control_epoch_locking_rejects_regression() -> None:
    """Control for ablation (b): with epoch_locking=True, honest N0, N1, N2 holding own-source
    Q(B14) refuse to vote for cross-epoch-justified B15', so B15' receives 0 honest votes."""
    rules = Rules(minlen=M, epoch_locking=True)
    s, _b13, _b14, _b15, _b14p, b15p, _b16 = _run_ablation_b_prefix(rules)
    honest_n = (N0, N1, N2)

    s.deliver_proposal(b15p.digest, to=honest_n)
    assert s.voters(b15p.digest) == set()
    assert s.qc_formers(b15p.digest) == set()
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


# ---------------------------------------------------------------------------
# Ablation (c): Mixed-source witnesses under intact Torch (Rules(minlen=4))
# ---------------------------------------------------------------------------


def test_ablation_c_mixed_source_witnesses_truncate_to_snapshot() -> None:
    """Ablation (c): under intact Torch, Byzantine N3 can manufacture two conflicting
    mixed-source witnesses (B13 ->qc B14' -> B15' at N0, and B14'' ->qc B15'' -> B16'' at N1).
    Finality truncation collapses both witnesses to the common snapshot B12, preserving safety."""
    c3 = Committee(N, leader_schedule=(N1, N3, N2, N3), leader_offset=23)  # v24..v27: N1, N3, N2, N3
    rules = Rules(minlen=M)
    gamma = TableGamma({2: C2_STANDARD}, {(3, 22): c3})
    s = _script(ANCHOR_AF, rules, gamma)

    _b10, _b11, b12 = _run_standard_prefix(s)
    honest_n = (N0, N1, N2)

    # First attempt B13 (v23, O0) -> B14' (v24, N1) -> N0, N1, N2 vote for B14' to Byz N3.
    b13 = s.proposed("B13", view=23, by=O0)
    s.deliver_proposal(b13.digest, to=O)
    s.deliver_votes(b13.digest, frm=O, to=honest_n)

    b14p = s.proposed("B14'", view=24, by=N1)
    s.deliver_proposal(b14p.digest, to=honest_n)
    assert s.voters(b14p.digest) == set(honest_n)
    assert set(honest_n) == _received_vote_signers(s, b14p.digest, N3)

    # Byzantine N3 forms Q(B14') and sends uncertified B15' (v25) ONLY to N0.
    q14p = QC(b14p.digest, 24, frozenset(honest_n))
    b15p = Block(view=25, proposer=N3, justif=q14p, payload=0, tgt=3, estart=14)
    s.inject(N3, N0, Propose(b15p), name="B15'")
    s.deliver_proposal(b15p.digest, to=[N0])
    assert high_qc(s, N0, 3) == "B14'"
    assert s.voters(b15p.digest) == {N0}
    assert s.qc_formers(b15p.digest) == set()

    # Old committee retries: churn B13'' (v24, O1) -> retry attempt B14'' (v25, O2).
    b13pp, b14pp = _retry_attempt_o1_o2(s, b13, churn_name="B13''", retry_name="B14''")

    # Votes for B14'' reach N0, N1, N2: N0 discards Q(B14''); N1 and N2 adopt it, and N2
    # proposes B15'' (v26) on Q(B14'').
    s.deliver_votes(b14pp.digest, frm=O, to=honest_n)
    assert high_qc(s, N0, 3) == "B14'"
    assert [high_qc(s, n, 3) for n in (N1, N2)] == ["B14''", "B14''"]

    b15pp = s.proposed("B15''", view=26, by=N2)
    s.deliver_proposal(b15pp.digest, to=honest_n)
    # N0 refuses to vote for B15'' due to epoch locking; N1 and N2 vote (to Byz N3).
    assert s.voters(b15pp.digest) == {N1, N2}
    assert {N1, N2} == _received_vote_signers(s, b15pp.digest, N3)

    # Byzantine N3 adds its own signature to certify B15'' and sends uncertified B16'' (v27) to N1.
    q15pp = QC(b15pp.digest, 26, frozenset({N1, N2, N3}))
    b16pp = Block(view=27, proposer=N3, justif=q15pp, payload=0, tgt=3, estart=15)
    s.inject(N3, N1, Propose(b16pp), name="B16''")
    s.deliver_proposal(b16pp.digest, to=[N1])

    # Confirm both mixed-source witnesses exist and point to conflicting epoch-2 blocks.
    ref = _reference_tree(s, ANCHOR_AF, rules)
    assert qc_witness(ref, b15p.digest) == b13.digest
    assert qc_witness(ref, b16pp.digest) == b14pp.digest
    assert not _comparable(ref, b13.digest, b14pp.digest)
    assert not _comparable(ref, b13.digest, b13pp.digest)

    # Safety preserved: both mixed-source witnesses truncate to B12; neither B13 nor B13''/B14''
    # is finalised by any honest node.
    assert s.finalised(N0) == b12.digest
    assert s.finalised(N1) == b12.digest
    for node in (*O, *honest_n):
        fin = _finalised_digests(s, node)
        assert b13.digest not in fin
        assert b13pp.digest not in fin
        assert b14pp.digest not in fin
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


# ---------------------------------------------------------------------------
# Ablation (d): Without finality truncation (truncation=False)
# ---------------------------------------------------------------------------


def _run_ablation_d(rules: Rules) -> tuple[Script, Block, Block, Block, Block, Block, Block]:
    """Run ablation (d) with epoch locking ON and configurable finality truncation."""
    c3 = Committee(N, leader_offset=2)  # v24..v26: N1, N2, N3(Byz)
    gamma = TableGamma({2: C2_STANDARD}, {(3, 22): c3})
    s = _script(ANCHOR_AF, rules, gamma)

    _b10, _b11, b12 = _run_standard_prefix(s)
    honest_n = (N0, N1, N2)

    # Upper branch: B13 (v23, O0) -> B14 (v24, N1) -> B15 (v25, N2) -> Byz N3 sends B16 to N0.
    b13 = s.proposed("B13", view=23, by=O0)
    s.deliver_proposal(b13.digest, to=O)
    s.deliver_votes(b13.digest, frm=O, to=honest_n)

    b14 = s.proposed("B14", view=24, by=N1)
    s.deliver_proposal(b14.digest, to=honest_n)
    s.deliver_votes(b14.digest, frm=honest_n, to=[N2])

    b15 = s.proposed("B15", view=25, by=N2)
    s.deliver_proposal(b15.digest, to=honest_n)
    assert set(honest_n) == _received_vote_signers(s, b15.digest, N3)

    q15 = QC(b15.digest, 25, frozenset(honest_n))
    b16 = Block(view=26, proposer=N3, justif=q15, payload=0, tgt=3, estart=14)
    s.inject(N3, N0, Propose(b16), name="B16")
    s.deliver_proposal(b16.digest, to=[N0])

    # Lower branch: B13' (v24, O1) -> B14' (v25, O2). Byzantine N3 sends uncertified carrier X
    # on Q(B14') directly to O0 without needing a single incoming vote.
    b13p, b14p = _retry_attempt_o1_o2(s, b13)
    assert {O0, O1, O2} <= _received_vote_signers(s, b14p.digest, N3)

    q14p = QC(b14p.digest, 25, frozenset({O0, O1, O2}))
    carrier_x = Block(view=26, proposer=N3, justif=q14p, payload=0, tgt=3, estart=15)
    s.inject(N3, O0, Propose(carrier_x), name="X")
    s.deliver_proposal(carrier_x.digest, to=[O0])
    assert s.voters(carrier_x.digest) == set()
    return s, b12, b13, b14, b13p, b14p, carrier_x


def test_ablation_d_without_truncation_breaks_safety() -> None:
    """Ablation (d): disabling finality truncation while keeping epoch locking enabled lets
    Byzantine N3 send uncertified carrier X on Q(B14') to O0, finalising B13' via the
    mixed-source witness B13' ->qc B14' -> X, conflicting with N0's finalised B14 (ancestor B13)."""
    rules = Rules(minlen=M, epoch_locking=True, truncation=False)
    s, _b12, b13, b14, b13p, _b14p, _carrier_x = _run_ablation_d(rules)

    assert s.finalised(N0) == b14.digest
    assert s.finalised(O0) == b13p.digest
    ref = _reference_tree(s, ANCHOR_AF, rules)
    assert ref.ancestor_at(b14.digest, 13) == b13.digest
    assert not _comparable(ref, b14.digest, b13p.digest)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


def test_ablation_d_control_truncation_prevents_conflict() -> None:
    """Control for ablation (d): with truncation=True, O0 truncates witness B13' ->qc B14' -> X
    to the common snapshot B12, which is an ancestor of N0's finalised B14."""
    rules = Rules(minlen=M, epoch_locking=True, truncation=True)
    s, b12, _b13, b14, _b13p, _b14p, _carrier_x = _run_ablation_d(rules)

    assert s.finalised(N0) == b14.digest
    assert s.finalised(O0) == b12.digest
    ref = _reference_tree(s, ANCHOR_AF, rules)
    assert _comparable(ref, b14.digest, b12.digest)
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


# ---------------------------------------------------------------------------
# Ablation (e): First-block stop condition (stop_offset=0)
# ---------------------------------------------------------------------------


def _run_ablation_e(rules: Rules) -> tuple[Script, Block, Block]:
    """Run ablation (e): B13 -> B14 (v24, N0), votes to Byz N3, who sends NewView carrying
    Q(B14) only to O0..O3 while withholding Q(B14) from honest N0, N1, N2."""
    c3 = Committee(N, leader_schedule=(N0, N3, N1, N2), leader_offset=23)  # v24=N0, v25=N3(Byz)
    gamma = TableGamma({2: C2_STANDARD}, {(3, 22): c3})
    s = _script(ANCHOR_AF, rules, gamma)

    _run_standard_prefix(s)
    honest_n = (N0, N1, N2)

    b13 = s.proposed("B13", view=23, by=O0)
    s.deliver_proposal(b13.digest, to=O)
    s.deliver_votes(b13.digest, frm=O, to=honest_n)
    assert steps(s, Activated(3)) == set(honest_n)

    b14 = s.proposed("B14", view=24, by=N0)
    s.deliver_proposal(b14.digest, to=honest_n)
    assert s.voters(b14.digest) == set(honest_n)
    assert set(honest_n) == _received_vote_signers(s, b14.digest, N3)

    # Byzantine N3 forms Q(B14) and injects NewView(25, Q(B14), N3) ONLY to O0..O3.
    q14 = QC(b14.digest, 24, frozenset(honest_n))
    for o in O:
        s.inject(N3, o, NewView(25, q14, N3))
    s.deliver_newviews(25, frm=[N3], to=O0)
    s.deliver_newviews(25, frm=[N3], to=O1)
    s.deliver_newviews(25, frm=[N3], to=O2)
    s.deliver_newviews(25, frm=[N3], to=O3)
    return s, b13, b14


def test_ablation_e_first_block_stop_completes_before_incoming_own_source_qc() -> None:
    """Ablation (e): completing epoch e on a QC for the first block of epoch e+1
    (stop_offset=0) allows Byzantine N3 to stop every old member while zero honest incoming
    members hold an own-source QC."""
    s, b13, _b14 = _run_ablation_e(Rules(minlen=M, stop_offset=0))

    assert steps(s, Completed(2)) == set(O)
    for o in O:
        assert instance(s, o, 2) is None
    for n in (N0, N1, N2):
        inst = instance(s, n, 3)
        assert inst is not None
        assert inst.high_qc.digest == b13.digest
        assert s.nodes[n].tree.src(inst.high_qc.digest) == 2
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


def test_ablation_e_control_second_block_stop_keeps_old_epoch_active() -> None:
    """Control for ablation (e): under intact stop_offset=1, Q(B14) (first block of epoch 3)
    does not complete epoch 2 at any old member."""
    s, _b13, _b14 = _run_ablation_e(Rules(minlen=M, stop_offset=1))

    assert steps(s, Completed(2)) == set()
    for o in O:
        assert instance(s, o, 2) is not None
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


# ---------------------------------------------------------------------------
# Ablation (f): View-only QC order (view_only_qc_order=True)
# ---------------------------------------------------------------------------


def _run_ablation_f_cycle0(
    rules: Rules,
) -> tuple[Script, Block, Block, Block, Block, Block]:
    """Run prefix and cycle 0 of ablation (f) up through delivering votes for retry B14 to N."""
    # 9-view periodic schedules (O3 and N3 are Byzantine):
    #   C2 at v23..v31: (O0, O3, O1, O2, O3, O0, O1, O3, O2)  (v20=O1, v21=O3, v22=O2)
    #   C3 at v24..v32: (N0, N1, N3, N2, N0, N3, N1, N2, N3)
    c2 = Committee(O, leader_schedule=(O0, O3, O1, O2, O3, O0, O1, O3, O2), leader_offset=22)
    c3 = Committee(N, leader_schedule=(N0, N1, N3, N2, N0, N3, N1, N2, N3), leader_offset=23)
    gamma = TableGamma({2: c2}, {(3, 22): c3})
    s = _script(ANCHOR_AF, rules, gamma)

    honest_o = (O0, O1, O2)
    honest_n = (N0, N1, N2)

    # Prefix: B10 (v20, O1) -> B11 (v21, O3 acting normally via inject) -> B12 (v22, O2).
    s.start()
    b10 = s.proposed("B10", view=20, by=O1)
    s.deliver_proposal(b10.digest, to=honest_o)
    assert set(honest_o) == _received_vote_signers(s, b10.digest, O3)

    q10 = QC(b10.digest, 20, frozenset(honest_o))
    b11 = Block(view=21, proposer=O3, justif=q10, payload=0, tgt=2, estart=10)
    s.inject_broadcast(O3, Propose(b11), name="B11")
    s.deliver_proposal(b11.digest, to=honest_o)
    s.deliver_votes(b11.digest, frm=honest_o, to=[O2])

    b12 = s.proposed("B12", view=22, by=O2)
    s.deliver_proposal(b12.digest, to=honest_o)
    s.deliver_votes(b12.digest, frm=honest_o, to=[O0])

    # Cycle 0: B13 (v23, O0, attempt) -> B14'' (v24, N0, certified) -> D15 (v25, N1, votes dropped by N3).
    b13 = s.proposed("B13", view=23, by=O0)
    s.deliver_proposal(b13.digest, to=honest_o)
    s.deliver_votes(b13.digest, frm=honest_o, to=honest_n)

    b14pp = s.proposed("B14''", view=24, by=N0)
    s.deliver_proposal(b14pp.digest, to=honest_n)
    s.deliver_votes(b14pp.digest, frm=honest_n, to=[N1])

    d15 = s.proposed("D15", view=25, by=N1)
    s.deliver_proposal(d15.digest, to=honest_n)
    assert [high_qc(s, n, 3) for n in honest_n] == ["B14''"] * 3
    assert set(honest_n) == _received_vote_signers(s, d15.digest, N3)

    # Meanwhile O3 is silent at v24 -> O1 proposes churn B13' (v25) -> O2 proposes attempt B14 (v26).
    s.timeout(honest_o, 23, epoch=2)
    s.timeout(honest_o, 24, epoch=2)
    s.deliver_newviews(24, frm=(O0, O2), to=O1)
    b13p = s.proposed("B13'", view=25, by=O1)
    assert b13p.tgt == 2
    s.deliver_proposal(b13p.digest, to=honest_o)
    s.deliver_votes(b13p.digest, frm=honest_o, to=[O2])

    b14 = s.proposed("B14", view=26, by=O2)
    assert b14.tgt == 3
    s.deliver_proposal(b14.digest, to=honest_o)
    s.deliver_votes(b14.digest, frm=honest_o, to=honest_n)
    return s, b12, b14pp, d15, b14, b13p


def test_ablation_f_view_only_qc_order_causes_first_block_livelock() -> None:
    """Ablation (f): replacing (src, view) QC ordering with view-only ordering lets each
    higher-view old-committee retry QC replace the incoming committee's own-source highQC,
    trapping epoch 3 in an endless cycle of fresh first blocks with no second block certified."""
    rules = Rules(minlen=M, view_only_qc_order=True)
    s, b12, b14pp, d15, b14, _b13p = _run_ablation_f_cycle0(rules)
    honest_o = (O0, O1, O2)
    honest_n = (N0, N1, N2)

    # Q(B14) (view 26 > view 24) replaced Q(B14'') in every honest N member's highQC!
    assert [high_qc(s, n, 3) for n in honest_n] == ["B14"] * 3

    # Cycle 1: N2 proposes fresh first-block B15'' (v27) on Q(B14), certified by N0 ->
    # N0 proposes D16 (v28, votes dropped by Byz N3).
    b15pp = s.proposed("B15''", view=27, by=N2)
    assert b15pp.justif == s.qc(N2, b14.digest)
    s.deliver_proposal(b15pp.digest, to=honest_n)
    assert s.voters(b15pp.digest) == set(honest_n)
    s.deliver_votes(b15pp.digest, frm=honest_n, to=[N0])

    d16 = s.proposed("D16", view=28, by=N0)
    s.deliver_proposal(d16.digest, to=honest_n)
    assert [high_qc(s, n, 3) for n in honest_n] == ["B15''"] * 3
    assert set(honest_n) == _received_vote_signers(s, d16.digest, N3)

    # Meanwhile O3 is silent at v27 -> O0 proposes churn B14' (v28) -> O1 proposes attempt B15 (v29).
    s.timeout(honest_o, 26, epoch=2)
    s.timeout(honest_o, 27, epoch=2)
    s.deliver_newviews(27, frm=(O1, O2), to=O0)
    b14p = s.proposed("B14'", view=28, by=O0)
    assert b14p.tgt == 2
    s.deliver_proposal(b14p.digest, to=honest_o)
    s.deliver_votes(b14p.digest, frm=honest_o, to=[O1])

    b15 = s.proposed("B15", view=29, by=O1)
    assert b15.tgt == 3
    s.deliver_proposal(b15.digest, to=honest_o)
    s.deliver_votes(b15.digest, frm=honest_o, to=honest_n)

    # Q(B15) (view 29 > view 27) replaces Q(B15''), and N1 proposes fresh first-block B16'' (v30).
    assert [high_qc(s, n, 3) for n in honest_n] == ["B15"] * 3
    b16pp = s.proposed("B16''", view=30, by=N1)
    assert b16pp.justif == s.qc(N1, b15.digest)
    s.deliver_proposal(b16pp.digest, to=honest_n)
    s.deliver_votes(b16pp.digest, frm=honest_n, to=[N2])
    assert s.qc_formers(b16pp.digest) == {N2}

    # Liveness failure assertions: every certified epoch-3 block is a first block (height == estart),
    # no second block is ever certified, epoch 2 never completes, and finality is stuck at B12.
    ref = _reference_tree(s, ANCHOR_AF, rules)
    certified_e3 = [
        b
        for b in s.blocks.values()
        if ref.src(b.digest) == 3 and s.qc_formers(b.digest)
    ]
    assert {b.digest for b in certified_e3} == {b14pp.digest, b15pp.digest, b16pp.digest}
    for b in certified_e3:
        assert ref.height(b.digest) == b.estart
    assert s.qc_formers(d15.digest) == set()
    assert s.qc_formers(d16.digest) == set()
    assert s.outputs(Completed) == []
    assert [s.finalised(n) for n in honest_n] == [b12.digest] * 3
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


def test_ablation_f_control_source_epoch_order_blocks_regression() -> None:
    """Control for ablation (f): under intact (src, view) QC ordering and source-epoch
    discard, Q(B14) (src=2, view=26) is discarded below Q(B14'') (src=3, view=24), so N2
    never regresses to a fresh first block and recovers with a second block of epoch 3."""
    rules = Rules(minlen=M, view_only_qc_order=False)
    s, _b12, b14pp, _d15, b14, _b13p = _run_ablation_f_cycle0(rules)
    honest_n = (N0, N1, N2)

    # Every honest incoming member keeps own-source Q(B14'') and stays in view 25;
    # N2 does NOT propose a first block on Q(B14) at view 27.
    assert s.qc_formers(b14.digest) == set(honest_n)
    assert [high_qc(s, n, 3) for n in honest_n] == ["B14''"] * 3
    assert [s.view(n, epoch=3) for n in honest_n] == [25] * 3
    assert [b for b in s.blocks.values() if b.proposer == N2 and b.view == 27] == []

    # When N0, N1, N2 time out past v25 and v26, N2 proposes a SECOND block extending B14''.
    s.timeout(honest_n, 25, epoch=3)
    s.timeout(honest_n, 26, epoch=3)
    s.deliver_newviews(26, frm=(N0, N1), to=N2)
    b15_rec = s.proposed("B15_rec", view=27, by=N2)
    ref = _reference_tree(s, ANCHOR_AF, rules)
    assert ref.parent(b15_rec.digest) == b14pp.digest
    assert ref.height(b15_rec.digest) == b15_rec.estart + 1
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


# ---------------------------------------------------------------------------
# Ablation (g): Without boundary fanout (boundary_fanout=False)
# ---------------------------------------------------------------------------


def _run_ablation_g_to_b13(rules: Rules) -> tuple[Script, Block, Block]:
    """Run ablation (g) prefix B10 (v39, O0) -> B11 (v40, O1 Byz) -> B12 (v41, O2) ->
    attempt B13 (v42, O3), with honest O0, O2, O3 voting for B13."""
    # Aligned round-robin schedules: v39..v47 map to (0,1,2,3,0,1,2,3,0) in both committees.
    c2 = Committee(O, leader_offset=38)
    c3 = Committee(N, leader_offset=38)
    gamma = TableGamma({2: c2}, {(3, 41): c3})
    s = _script(ANCHOR_G, rules, gamma)

    honest_o = (O0, O2, O3)

    s.start()
    b10 = s.proposed("B10", view=39, by=O0)
    s.deliver_proposal(b10.digest, to=honest_o)
    assert set(honest_o) == _received_vote_signers(s, b10.digest, O1)

    q10 = QC(b10.digest, 39, frozenset(honest_o))
    b11 = Block(view=40, proposer=O1, justif=q10, payload=0, tgt=2, estart=10)
    s.inject_broadcast(O1, Propose(b11), name="B11")
    s.deliver_proposal(b11.digest, to=honest_o)
    s.deliver_votes(b11.digest, frm=honest_o, to=[O2])

    b12 = s.proposed("B12", view=41, by=O2)
    s.deliver_proposal(b12.digest, to=honest_o)
    s.deliver_votes(b12.digest, frm=honest_o, to=[O3])

    b13 = s.proposed("B13", view=42, by=O3)
    assert b13.tgt == 3
    s.deliver_proposal(b13.digest, to=honest_o)
    assert s.voters(b13.digest) == set(honest_o)
    return s, b12, b13


def test_ablation_g_without_boundary_fanout_causes_phase_locked_starvation() -> None:
    """Ablation (g): sending transition-attempt votes only to the single next incoming leader
    (boundary_fanout=False) allows aligned Byzantine leaders O1 and N0 to phase-lock every
    attempt's votes onto N0, starving honest incoming members N1, N2, N3 forever."""
    rules = Rules(minlen=M, boundary_fanout=False)
    s, _b12, b13 = _run_ablation_g_to_b13(rules)
    honest_o = (O0, O2, O3)
    honest_n = (N1, N2, N3)

    # Cycle 0: all honest votes for B13 (v42) go ONLY to Byzantine N0, who drops them.
    assert _vote_recipients(s, b13.digest) == {N0}
    assert set(honest_o) == _received_vote_signers(s, b13.digest, N0)

    # O0 proposes churn B13' (v43) on AggQC(42); votes go to Byz O1 (dropped).
    s.timeout(honest_o, 42, epoch=2)
    s.deliver_newviews(42, frm=(O2, O3), to=O0)
    b13p = s.proposed("B13'", view=43, by=O0)
    assert b13p.tgt == 2
    s.deliver_proposal(b13p.digest, to=honest_o)
    assert _vote_recipients(s, b13p.digest) == {O1}

    # O1 is silent at v44 -> O2 proposes churn B13'' (v45) -> O3 proposes retry attempt B14 (v46).
    s.timeout(honest_o, 43, epoch=2)
    s.timeout(honest_o, 44, epoch=2)
    s.deliver_newviews(44, frm=(O0, O3), to=O2)
    b13pp = s.proposed("B13''", view=45, by=O2)
    assert b13pp.tgt == 2
    s.deliver_proposal(b13pp.digest, to=honest_o)
    s.deliver_votes(b13pp.digest, frm=honest_o, to=[O3])

    b14 = s.proposed("B14", view=46, by=O3)
    assert b14.tgt == 3
    s.deliver_proposal(b14.digest, to=honest_o)

    # Cycle 1: honest votes for B14 (v46) AGAIN go ONLY to Byzantine N0!
    assert _vote_recipients(s, b14.digest) == {N0}
    assert set(honest_o) == _received_vote_signers(s, b14.digest, N0)

    # Phase-locked starvation: neither attempt is certified and zero honest incoming members
    # ever activate epoch 3.
    assert s.qc_formers(b13.digest) == set()
    assert s.qc_formers(b14.digest) == set()
    assert steps(s, Activated(3)) & set(honest_n) == set()
    assert steps(s, Activated(3)) == set()
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []


def test_ablation_g_control_boundary_fanout_activates_incoming_immediately() -> None:
    """Control for ablation (g): with boundary_fanout=True, honest old votes for B13 fan out
    to all of C3, so honest N1, N2, N3 form Q(B13), activate epoch 3 immediately, and recover
    past silent Byzantine N0 at view 44."""
    rules = Rules(minlen=M, boundary_fanout=True)
    s, _b12, b13 = _run_ablation_g_to_b13(rules)
    honest_o = (O0, O2, O3)
    honest_n = (N1, N2, N3)

    assert _vote_recipients(s, b13.digest) == set(N)
    s.deliver_votes(b13.digest, frm=honest_o, to=honest_n)
    assert s.qc_formers(b13.digest) == set(honest_n)
    assert steps(s, Activated(3)) == set(honest_n)

    # Even with Byzantine N0 silent at view 43, N1, N2, N3 time out and N1 proposes B14 at v44.
    s.timeout(honest_n, 43, epoch=3)
    s.deliver_newviews(43, frm=(N2, N3), to=N1)
    b14_in = s.proposed("B14_in", view=44, by=N1)
    ref = _reference_tree(s, ANCHOR_G, rules)
    assert ref.src(b14_in.digest) == 3
    assert ref.parent(b14_in.digest) == b13.digest
    assert s.outputs(Dropped) == [] and s.outputs(Parked) == []
