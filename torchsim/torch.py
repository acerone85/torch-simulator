"""Algorithms 2 and 3: the Torch overlay and the changes it makes to the FHS instance.

The overlay runs one instance of Algorithm 1 per epoch. It creates the instance of an epoch on
the first event for it, completes the instance of the preceding epoch once the new one has
certified its second block, drops the outputs of an instance whose committee the validator is
not in, and sends the votes for a transition attempt to the whole incoming committee.

The third change of Algorithm 3, the order on QCs, is the tree's `qc_key`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from torchsim import fhs
from torchsim.chain import Tags, Tree, snapshot_height
from torchsim.fhs import EnteredView, Event, Finalised, Instance, Payload, qc_of_event
from torchsim.gamma import Committee, Committees
from torchsim.types import QC, AggQC, Broadcast, Digest, Send, ValidatorId, Vote


@dataclass(frozen=True, slots=True)
class Activated:
    """A note: the overlay created the instance of `epoch`."""

    epoch: int


@dataclass(frozen=True, slots=True)
class Completed:
    """A note: the stop condition completed the instance of `epoch`."""

    epoch: int


type Output = fhs.Output | Activated | Completed


# ---------------------------------------------------------------------------- Algorithm 3


def safe_proposal(inst: Instance, digest: Digest) -> bool:
    """Algorithm 3, SafeProposal(B):
    SafeProposal(B) of Algorithm 1
    and the tags of B satisfy rules (1)-(3) of Definition 1
    and src(B) = e
    and sourceEpoch(qc(justif(B))) >= sourceEpoch(highQC_e)   (epoch locking)."""
    tree = inst.tree
    justif = tree.block(digest).justif
    assert justif is not None
    return (
        fhs.safe_proposal(inst, digest)
        and tree.tags_valid(digest)
        and tree.src(digest) == inst.epoch
        and (
            not tree.rules.epoch_locking
            or tree.src(tree.qc_of(justif).digest) >= tree.src(inst.high_qc.digest)
        )
    )


def try_finalise(inst: Instance, digest: Digest) -> Digest | None:
    """Algorithm 3, TryFinalise(B''): if B ->qc B' -> B'', finalise B_s, the ancestor of B at
    height min(height(B), estart(B) + M - 2)   (truncation).

    Returns B_s. It is None when the snapshot lies below the anchor, whose ancestors are final
    by convention."""
    tree = inst.tree
    b = fhs.qc_witness(tree, digest)
    if b is None:
        return None
    if not tree.rules.truncation:
        return b
    snapshot = snapshot_height(tree.estart(b), tree.rules.minlen)
    return tree.ancestor_at(b, min(tree.height(b), snapshot))


# ---------------------------------------------------------------------------- the payload policy


def drain(payload: Payload) -> Payload:
    """The payload policy of the B1 payload-suppression ablation (design §6), applied when
    `payload_above_snapshot` is false: a block of an epoch above its snapshot carries no
    payload. The blocks of the next epoch start below their own snapshot, so they carry
    payload again."""

    def gated(now: float, tree: Tree, parent: Digest, tags: Tags) -> int:
        if tree.height(parent) + 1 > snapshot_height(tags.estart, tree.rules.minlen):
            return 0
        return payload(now, tree, parent, tags)

    return gated


# ---------------------------------------------------------------------------- Algorithm 2


class Overlay:
    """Algorithm 2 at validator `me`.

    An epoch is NotStarted until its first event, Active while `_active` holds its instance,
    and Completed afterwards. An instance keeps the committee and leader schedule read on the
    branch of the event that activated it.
    """

    def __init__(self, me: ValidatorId, tree: Tree, committees: Committees, payload: Payload) -> None:
        self._me = me
        self._tree = tree
        self._committees = committees
        self._payload = payload if tree.rules.payload_above_snapshot else drain(payload)
        self._active: dict[int, Instance] = {}
        self._committee: dict[int, Committee] = {}
        self._completed: set[int] = set()
        self._last_finalised: Digest | None = None

    def start(self, now: float) -> list[Output]:
        """I[0] := an Active instance holding the genesis QC. The anchor's QC is delivered as
        an event, which activates the instance of the anchor's target epoch."""
        return self.route(now, self._tree.root_qc())

    def route(self, now: float, ev: Event) -> list[Output]:
        """An event ev arrives, with e := targetEpoch(ev) and qc := qc(ev)."""
        tree = self._tree
        qc = qc_of_event(tree, ev)
        e = tree.tgt(qc.digest)
        out: list[Output] = []

        # if I[e] = NotStarted   (activation)
        if e not in self._active and e not in self._completed:
            self._activate(e, qc, out)

        # if sourceEpoch(qc) = e and estart(block(qc)) + stop_offset <= height(block(qc))   (stop condition)
        if (
            tree.src(qc.digest) == e
            and tree.estart(qc.digest) + tree.rules.stop_offset <= tree.height(qc.digest)
        ):
            self._complete(e - 1, out)

        # if I[e] != Completed
        inst = self._active.get(e)
        if inst is None:
            return out
        # if ev is a QC or an AggQC and sourceEpoch(qc) < sourceEpoch(highQC_e): discard ev
        if (
            not tree.rules.view_only_qc_order
            and isinstance(ev, QC | AggQC | fhs.BuildReady)
            and tree.src(qc.digest) < tree.src(inst.high_qc.digest)
        ):
            return out
        # else deliver ev to I[e]
        out += self._forward(e, inst.on_event(now, ev))
        return out

    def timeout(self, epoch: int, view: int) -> list[Output]:
        """The timer of `view` at the instance of `epoch` expired. Each Active instance has
        its own timer; the timer of any other epoch does nothing."""
        inst = self._active.get(epoch)
        if inst is None:
            return []
        return self._forward(epoch, inst.on_timeout(view))

    @property
    def last_finalised(self) -> Digest | None:
        """The highest block any instance of this validator has finalised."""
        return self._last_finalised

    def instance(self, epoch: int) -> Instance | None:
        """The instance of `epoch` if it is Active, else None."""
        return self._active.get(epoch)

    def actives(self) -> tuple[Instance, ...]:
        """Every Active instance, for the observer's invariant checks."""
        return tuple(self._active.values())

    def committee(self, epoch: int) -> Committee | None:
        """The committee the instance of `epoch` took at activation. None if it never started."""
        return self._committee.get(epoch)

    def _activate(self, e: int, qc: QC, out: list[Output]) -> None:
        """I[e] := Active{highQC := qc, curView := view(qc) + 1, lastVoted := bottom,
        lastFinalised := bottom}."""
        # C_e and Leader_e are read on the event's branch: e is the target epoch of qc.
        committee = self._committees.of_target(qc.digest)
        assert committee is not None
        self._committee[e] = committee
        self._active[e] = Instance(
            me=self._me,
            epoch=e,
            tree=self._tree,
            leader=committee.leader,
            safe_proposal=safe_proposal,
            try_finalise=try_finalise,
            payload=self._payload,
            high_qc=qc,
            cur_view=qc.view + 1,
        )
        out += [Activated(e), EnteredView(e, qc.view + 1, timeout=False)]

    def _complete(self, e: int, out: list[Output]) -> None:
        """I[e] := Completed. An epoch that never started is completed too, so that a late
        event cannot start it."""
        if e in self._completed:
            return
        self._completed.add(e)
        if self._active.pop(e, None) is not None:
            out.append(Completed(e))

    def _forward(self, e: int, outputs: Sequence[fhs.Output]) -> list[Output]:
        """The outputs of I[e], after the membership filter and vote routing."""
        is_member = self._me in self._committee[e]
        out: list[Output] = []
        for output in outputs:
            match output:
                case Finalised(_, digest):
                    self._note_finalised(digest)
                    out.append(output)
                # if I[e] emits output and V_i is not in C_e: drop it   (membership filter)
                case Send() | Broadcast() if not is_member:
                    pass
                # if I[e] emits vote(B): if tgt(B) = src(B), send it to Leader_src(B)(view(B) + 1),
                # which is where the instance addressed it; else send it to every member of
                # C_tgt(B)   (boundary fanout)
                case Send(_, Vote() as vote) if self._tree.is_attempt(vote.digest):
                    incoming = self._committees.of_target(vote.digest)
                    assert incoming is not None
                    if self._tree.rules.boundary_fanout:
                        out += [Send(to, vote) for to in incoming.members]
                    else:
                        out.append(Send(incoming.leader(vote.view + 1), vote))
                case _:
                    out.append(output)
        return out

    def _note_finalised(self, digest: Digest) -> None:
        last = self._last_finalised
        if last is None or self._tree.height(digest) > self._tree.height(last):
            self._last_finalised = digest
