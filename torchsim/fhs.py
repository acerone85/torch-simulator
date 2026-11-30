"""Algorithm 1: Fast-HotStuff with a static committee.

The algorithm has two parts. The aggregator turns votes and NewViews into certificates; the
state machine consumes events, each of which carries a verified QC. Torch runs one state
machine per epoch and replaces the two predicates, so `Instance` takes them as parameters.

The order on QCs is the tree's `qc_key`. Under a single epoch it is the view order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final

from torchsim.chain import Tags, Tree, snapshot_height
from torchsim.gamma import Committee, Committees
from torchsim.types import (
    QC,
    AggQC,
    Block,
    Broadcast,
    Digest,
    Justification,
    NewView,
    Propose,
    Send,
    ValidatorId,
    Vote,
)

# ---------------------------------------------------------------------------- events, outputs


@dataclass(frozen=True, slots=True)
class Update:
    """Update(qc): the QC of a valid NewView, forwarded by the aggregator at once."""

    qc: QC


@dataclass(frozen=True, slots=True)
class BuildReady:
    """Local build deadline, delivered through normal fault and synchronizer wrappers."""

    epoch: int
    justification: Justification


@dataclass(frozen=True, slots=True)
class BuildAt:
    at: float
    ready: BuildReady


type Event = Propose | QC | AggQC | Update | BuildReady


def qc_of_event(tree: Tree, ev: Event) -> QC:
    """qc(ev): the QC itself, the greatest QC of an AggQC, or qc(justif(B))."""
    match ev:
        case BuildReady(_, j):
            return tree.qc_of(j)
        case Update(qc):
            return qc
        case Propose(block):
            assert block.justif is not None
            return tree.qc_of(block.justif)
        case _:
            return tree.qc_of(ev)


@dataclass(frozen=True, slots=True)
class EnteredView:
    """A note: the instance of `epoch` entered `view`. `timeout` says whether it left the
    preceding view on its timer; otherwise it entered on a certificate for that view."""

    epoch: int
    view: int
    timeout: bool


@dataclass(frozen=True, slots=True)
class Finalised:
    """A note: the instance of `epoch` advanced lastFinalised to this block.

    `by_view` carries the view of the completing proposal that triggered finalisation
    (excluded from equality so callers comparing `Finalised(epoch, digest)` need not supply it).
    """

    epoch: int
    digest: Digest
    by_view: int = field(default=-1, compare=False)


type Output = Send | Broadcast | EnteredView | Finalised | BuildAt

# The payload of a block proposed at a time, in a tree, on a parent, with the tags it will carry.
type Payload = Callable[[float, Tree, Digest, Tags], int]

# lastVoted before the first vote: below every view.
NEVER: Final = -1


# ---------------------------------------------------------------------------- the predicates


def qc_witness(tree: Tree, digest: Digest) -> Digest | None:
    """For B'' = `digest`, with B' = parent(B'') and B = parent(B'): the block B if
    B ->qc B' -> B'', else None."""
    b1 = tree.parent(digest)
    if b1 is None:
        return None
    b0 = tree.parent(b1)
    if b0 is None or not tree.qc_link(b0, b1):
        return None
    return b0


def safe_proposal(inst: Instance, digest: Digest) -> bool:
    """Algorithm 1, SafeProposal(B):
    view(B) = view(justif(B)) + 1
    and (justif(B) is an AggQC => view(B) > view(qc(justif(B))))
    and view(B) >= curView and view(B) > lastVoted."""
    block = inst.tree.block(digest)
    j = block.justif
    assert j is not None
    return (
        block.view == j.view + 1
        and (isinstance(j, QC) or block.view > inst.tree.qc_of(j).view)
        and block.view >= inst.cur_view
        and block.view > inst.last_voted
    )


def try_finalise(inst: Instance, digest: Digest) -> Digest | None:
    """Algorithm 1, TryFinalise(B''): if B ->qc B' -> B'', finalise B. Returns the block to
    finalise; the instance takes the maximum by height with lastFinalised."""
    return qc_witness(inst.tree, digest)


type SafeProposal = Callable[[Instance, Digest], bool]
type TryFinalise = Callable[[Instance, Digest], Digest | None]


# ---------------------------------------------------------------------------- state machine


class Instance:
    """The state machine of Algorithm 1 at validator `me`.

    It is parameterised by SafeProposal, TryFinalise and Leader. It does not own its timer:
    it reports each view it enters, and the driver calls `on_timeout` when the timer of that
    view expires. Proposals are built here and admitted to the tree by the node, when the
    proposer receives its own broadcast.
    """

    def __init__(
        self,
        *,
        me: ValidatorId,
        epoch: int,
        tree: Tree,
        leader: Callable[[int], ValidatorId],
        safe_proposal: SafeProposal,
        try_finalise: TryFinalise,
        payload: Payload,
        high_qc: QC,
        cur_view: int,
    ) -> None:
        self.me = me
        self.epoch = epoch
        self.tree = tree
        self.leader = leader
        self._safe_proposal = safe_proposal
        self._try_finalise = try_finalise
        self._payload = payload
        self.high_qc = high_qc
        self.cur_view = cur_view
        self.last_voted = NEVER
        self.last_finalised: Digest | None = None
        self._proposed: set[int] = set()
        self._pending: dict[int, Justification] = {}

    def on_event(self, now: float, ev: Event) -> list[Output]:
        """Algorithm 1: "upon event ev with qc(ev) verified". The node has verified the
        certificates in `ev` and holds every block they refer to."""
        out: list[Output] = []
        if isinstance(ev, BuildReady):
            view = ev.justification.view + 1
            pending = self._pending.pop(view, None) if ev.epoch == self.epoch else None
            if pending == ev.justification and view == self.cur_view:
                self._build(now, ev.justification, out)
            return out
        # highQC := max(highQC, qc(ev))
        qc = qc_of_event(self.tree, ev)
        if self.tree.qc_key(qc) > self.tree.qc_key(self.high_qc):
            self.high_qc = qc
        # curView := max(curView, view(highQC) + 1)
        self._enter(max(self.cur_view, self.high_qc.view + 1), False, out)
        match ev:
            case QC() | AggQC():
                self._on_justification(now, ev, out)
            case Propose(block):
                self._on_proposal(block, out)
            case Update():
                pass
        return out

    def on_timeout(self, view: int) -> list[Output]:
        """Algorithm 1: "upon the timer of curView expiring". A timer for a view the instance
        has left does nothing."""
        if view != self.cur_view:
            return []
        # send NewView(curView, highQC) to Leader(curView + 1); curView := curView + 1
        out: list[Output] = [Send(self.leader(view + 1), NewView(view, self.high_qc, self.me))]
        self._enter(view + 1, True, out)
        return out

    def _on_justification(self, now: float, j: Justification, out: list[Output]) -> None:
        """Case j in QC or AggQC, with view(j) + 1 >= curView and i = Leader(view(j) + 1)."""
        view = j.view + 1
        if view < self.cur_view or self.leader(view) != self.me:
            return
        # curView := view(j) + 1
        self._enter(view, False, out)
        # if i has not proposed in curView: broadcast Propose(B') with justif(B') = j
        if view in self._proposed:
            return
        self._proposed.add(view)
        parent = self.tree.qc_of(j).digest
        tags = self.tree.derive_tags(parent, view)
        interval = self.tree.rules.payload_interval
        deadline = self.tree.block(parent).payload_at + interval
        if interval > 0 and self._has_payload(parent, tags) and now < deadline:
            self._pending[view] = j
            out.append(BuildAt(deadline, BuildReady(self.epoch, j)))
            return
        self._build(now, j, out)

    def _has_payload(self, parent: Digest, tags: Tags) -> bool:
        # Structural classification: a payload block carrying zero transactions still paces.
        if self.tree.rules.handoff == "finality-gated":
            from torchsim.finality_gated import FinalityGatedTree
            assert isinstance(self.tree, FinalityGatedTree)
            return self.tree.execution_height(parent) != (self.epoch + 1) * self.tree.length
        return (self.tree.rules.payload_above_snapshot
                or self.tree.height(parent) + 1 <= snapshot_height(tags.estart, self.tree.rules.minlen))

    def _build(self, now: float, j: Justification, out: list[Output]) -> None:
        view = j.view + 1
        parent = self.tree.qc_of(j).digest
        tags = self.tree.derive_tags(parent, view)
        payload_at = 0.0
        if self.tree.rules.payload_interval > 0:
            payload_at = now if self._has_payload(parent, tags) else self.tree.block(parent).payload_at
        block = Block(
            view=view,
            proposer=self.me,
            justif=j,
            payload=self._payload(now, self.tree, parent, tags),
            tgt=tags.tgt,
            estart=tags.estart,
            payload_at=payload_at,
        )
        out.append(Broadcast(Propose(block)))

    def _on_proposal(self, block: Block, out: list[Output]) -> None:
        """Case Propose(B) with justif(B) verified."""
        # TryFinalise(B)
        target = self._try_finalise(self, block.digest)
        if target is not None:
            self._finalise(target, block.view, out)
        # if SafeProposal(B): curView := view(B); lastVoted := view(B);
        #                     send vote(B) to Leader(view(B) + 1)
        if self._safe_proposal(self, block.digest):
            self._enter(block.view, False, out)
            self.last_voted = block.view
            vote = Vote(block.view, block.digest, self.me)
            out.append(Send(self.leader(block.view + 1), vote))

    def _finalise(self, target: Digest, by_view: int, out: list[Output]) -> None:
        """lastFinalised := max_height(lastFinalised, target)."""
        last = self.last_finalised
        if last is None or self.tree.height(target) > self.tree.height(last):
            self.last_finalised = target
            out.append(Finalised(self.epoch, target, by_view))

    def _enter(self, view: int, timeout: bool, out: list[Output]) -> None:
        if view != self.cur_view:
            self.cur_view = view
            out.append(EnteredView(self.epoch, view, timeout))


# ---------------------------------------------------------------------------- aggregator


class Aggregator:
    """The aggregator of Algorithm 1, with the committee rules of Torch.

    One aggregator serves every instance of a node. A vote for B counts if its signer is in
    C_src(B), read on B's branch. A NewView is checked against the committee named by the
    target epoch of its QC, and only NewViews whose QCs share a target epoch are aggregated.
    With one committee these are the rules of static FHS.
    """

    def __init__(self, me: ValidatorId, tree: Tree, committees: Committees) -> None:
        self._me = me
        self._tree = tree
        self._committees = committees
        self._valid: set[QC] = set()
        # Votes for blocks this node does not hold yet, by digest.
        self._early: dict[Digest, list[Vote]] = {}
        # Signers of the valid votes counted so far, in arrival order, by digest.
        self._signers: dict[Digest, dict[ValidatorId, None]] = {}
        self._certified: set[Digest] = set()
        # NewViews by (target epoch of the carried QC, view), then by sender.
        self._newviews: dict[tuple[int, int], dict[ValidatorId, NewView]] = {}
        # Greatest carried-QC key already aggregated for (target epoch, view).
        self._best_agg: dict[tuple[int, int], tuple[int, int]] = {}

    # --- verification

    def valid_qc(self, qc: QC) -> bool:
        """A QC for a held block B is valid if it names view(B) and carries the signatures of
        a quorum of C_src(B). The anchor's QC is valid by convention."""
        if qc in self._valid:
            return True
        tree = self._tree
        if qc.digest == tree.root:
            return qc == tree.root_qc()
        if qc.digest not in tree or qc.view != tree.view(qc.digest):
            return False
        committee = self._committees.of_source(qc.digest)
        if committee is None:
            return False
        if len(qc.signers) < committee.quorum or not all(s in committee for s in qc.signers):
            return False
        self._valid.add(qc)
        return True

    def valid_newview(self, nv: NewView) -> bool:
        """A NewView is valid if its QC is valid and its sender is in the committee named by
        the target epoch of that QC."""
        if not self.valid_qc(nv.qc):
            return False
        committee = self._committees.of_target(nv.qc.digest)
        return committee is not None and nv.sender in committee

    def valid_aggqc(self, agg: AggQC) -> bool:
        """An AggQC for view v is valid if it carries valid NewViews for v from a quorum of
        distinct members of one committee, with QCs of one target epoch."""
        nvs = agg.newviews
        if not nvs or any(nv.view != agg.view for nv in nvs):
            return False
        if len({nv.sender for nv in nvs}) != len(nvs):
            return False
        if not all(self.valid_newview(nv) for nv in nvs):
            return False
        named = {(self._tree.tgt(nv.qc.digest), self._committees.of_target(nv.qc.digest)) for nv in nvs}
        if len(named) != 1:
            return False
        ((_, committee),) = named
        return committee is not None and len(nvs) >= committee.quorum

    def valid_justif(self, j: Justification) -> bool:
        return self.valid_qc(j) if isinstance(j, QC) else self.valid_aggqc(j)

    # --- votes

    def on_vote(self, vote: Vote) -> QC | None:
        """Count a vote. Returns the QC if this vote completes a quorum at a node that
        collects the votes for the block. A vote for a block the node lacks is kept until the
        block arrives."""
        if vote.digest not in self._tree:
            self._early.setdefault(vote.digest, []).append(vote)
            return None
        return self._count(vote)

    def on_block(self, digest: Digest) -> QC | None:
        """The node has admitted a block: count the votes that arrived before it."""
        formed = None
        for vote in self._early.pop(digest, ()):
            formed = formed or self._count(vote)
        return formed

    def _collects(self, digest: Digest, committee: Committee) -> bool:
        """Who forms the QC for B. For a churn block, Leader(view(B) + 1) of C_src(B). For a
        transition attempt, every member of C_tgt(B) under boundary fanout, or only the next
        incoming leader when boundary_fanout is false (T-1c / ablation (g))."""
        if self._tree.is_attempt(digest):
            incoming = self._committees.of_target(digest)
            if incoming is None:
                return False
            if self._tree.rules.boundary_fanout:
                return self._me in incoming
            return self._me == incoming.leader(self._tree.view(digest) + 1)
        return self._me == committee.leader(self._tree.view(digest) + 1)

    def _count(self, vote: Vote) -> QC | None:
        digest = vote.digest
        if digest in self._certified:
            return None
        committee = self._committees.of_source(digest)
        if committee is None or not self._collects(digest, committee):
            return None
        if vote.view != self._tree.view(digest) or vote.sender not in committee:
            return None
        signers = self._signers.setdefault(digest, {})
        signers[vote.sender] = None
        if len(signers) < committee.quorum:
            return None
        # formQC, once, from the first 2f + 1 valid votes.
        self._certified.add(digest)
        del self._signers[digest]
        return QC(digest, vote.view, frozenset(signers))

    # --- NewViews

    def on_newview(self, nv: NewView) -> AggQC | None:
        """Count a valid NewView for view v. Returns an AggQC once a quorum is held and this
        node is Leader(v + 1), and reconsiders aggregation if a later NewView raises the
        greatest carried QC (Appendix D, Lemma lem:sync-recovery-proposal)."""
        committee = self._committees.of_target(nv.qc.digest)
        assert committee is not None
        if self._me != committee.leader(nv.view + 1):
            return None
        key = (self._tree.tgt(nv.qc.digest), nv.view)
        bucket = self._newviews.setdefault(key, {})
        if nv.sender in bucket:
            return None
        bucket[nv.sender] = nv
        if len(bucket) < committee.quorum:
            return None
        if len(bucket) == committee.quorum:
            selected = tuple(bucket.values())
        else:
            selected = tuple(
                sorted(
                    bucket.values(),
                    key=lambda m: (self._tree.qc_key(m.qc), -m.sender),
                    reverse=True,
                )[: committee.quorum]
            )
        best = max(self._tree.qc_key(m.qc) for m in selected)
        prev = self._best_agg.get(key)
        if prev is not None and best <= prev:
            return None
        self._best_agg[key] = best
        return AggQC(nv.view, selected)
