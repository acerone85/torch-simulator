"""A node: block tree, aggregator and a router that owns the instances.

`handle` is the only entry point. It takes an input and the current time and returns outputs:
messages to send and notes for the observer. It does no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from torchsim import fhs, torch
from torchsim.chain import GENESIS, Anchor, Tree
from torchsim.fhs import BuildReady, Aggregator, EnteredView, Event, Instance, Payload, Update
from torchsim.gamma import Committee, Committees, Gamma, PoolGamma
from torchsim.pacemaker import ArmTimer
from torchsim.rules import INFINITY, Rules
from torchsim.types import (
    QC,
    AggQC,
    Block,
    Digest,
    EpochChange,
    EpochInstalled,
    Intent,
    Message,
    NewView,
    Propose,
    ValidatorId,
    Vote,
    referenced,
)

# ---------------------------------------------------------------------------- inputs, outputs


@dataclass(frozen=True, slots=True)
class Start:
    """The first input of a run: the node takes the anchor's QC as an event."""


@dataclass(frozen=True, slots=True)
class Deliver:
    msg: Message


@dataclass(frozen=True, slots=True)
class Timeout:
    """The timer of `view` at the instance of `epoch` expired."""

    epoch: int
    view: int


type Input = Start | Deliver | Timeout | BuildReady


@dataclass(frozen=True, slots=True)
class FormedQC:
    qc: QC


@dataclass(frozen=True, slots=True)
class FormedAggQC:
    agg: AggQC


@dataclass(frozen=True, slots=True)
class Parked:
    """The message refers to a block the node lacks. It is handled when the block arrives."""

    msg: Message
    missing: Digest


@dataclass(frozen=True, slots=True)
class Dropped:
    msg: Message
    reason: str


type Output = torch.Output | FormedQC | FormedAggQC | Parked | Dropped | ArmTimer | EpochInstalled


class Router(Protocol):
    """Takes the events of a node to its instances, and their outputs back."""

    def start(self, now: float) -> Sequence[Output]: ...

    def route(self, now: float, ev: Event) -> Sequence[Output]: ...

    def timeout(self, epoch: int, view: int) -> Sequence[Output]: ...

    def committee(self, epoch: int) -> Committee | None: ...

    def actives(self) -> tuple[Instance, ...]: ...

    @property
    def last_finalised(self) -> Digest | None: ...


# ---------------------------------------------------------------------------- the node


class Node:
    def __init__(self, me: ValidatorId, tree: Tree, committees: Committees, router: Router) -> None:
        self.me = me
        self.tree = tree
        self.committees = committees
        self.aggregator = Aggregator(me, tree, committees)
        self.router = router
        self._parked: dict[Digest, list[Message]] = {}

    @property
    def last_finalised(self) -> Digest | None:
        """The highest block this node has finalised."""
        return self.router.last_finalised

    def handle(self, now: float, inp: Input) -> list[Output]:
        match inp:
            case BuildReady():
                if not any(inst.epoch == inp.epoch for inst in self.router.actives()):
                    return []
                return list(self.router.route(now, inp))
            case Start():
                return list(self.router.start(now))
            case Timeout(epoch, view):
                return list(self.router.timeout(epoch, view))
            case Deliver(msg):
                return self._deliver(now, msg)

    def _deliver(self, now: float, msg: Message) -> list[Output]:
        match msg:
            case Propose(block):
                return self._on_propose(now, msg, block)
            case Vote():
                return self._formed_qc(now, self.aggregator.on_vote(msg))
            case NewView():
                return self._on_newview(now, msg)
            case Intent():
                return []
            case EpochChange():
                return [Dropped(msg, "boundary-finalisation proof outside Finality-gated")]

    def _on_propose(self, now: float, msg: Propose, block: Block) -> list[Output]:
        if block.digest in self.tree:
            return []
        if block.justif is None:
            return [Dropped(msg, "no justification")]
        missing = self.tree.lacking(referenced(block.justif))
        if missing:
            return [self._park(msg, missing[0])]
        if not self.aggregator.valid_justif(block.justif):
            return [Dropped(msg, "invalid justification")]
        # A proposal for view v is signed by the leader of v in the committee of the block's
        # source epoch, which is the committee that extends the parent.
        parent = self.tree.qc_of(block.justif).digest
        committee = self.committees.of_target(parent)
        if committee is None or block.proposer != committee.leader(block.view):
            return [Dropped(msg, "not from the leader of its view")]

        digest = self.tree.add(block)
        out: list[Output] = list(self.router.route(now, msg))
        out += self._formed_qc(now, self.aggregator.on_block(digest))
        for parked in self._parked.pop(digest, ()):
            out += self._deliver(now, parked)
        return out

    def _on_newview(self, now: float, nv: NewView) -> list[Output]:
        if nv.qc.digest not in self.tree:
            return [self._park(nv, nv.qc.digest)]
        if not self.aggregator.valid_newview(nv):
            return [Dropped(nv, "invalid NewView")]
        # The aggregator forwards Update(qc) at once, and an AggQC on a quorum.
        out: list[Output] = list(self.router.route(now, Update(nv.qc)))
        agg = self.aggregator.on_newview(nv)
        if agg is not None:
            out.append(FormedAggQC(agg))
            out += self.router.route(now, agg)
        return out

    def _formed_qc(self, now: float, qc: QC | None) -> list[Output]:
        if qc is None:
            return []
        return [FormedQC(qc), *self.router.route(now, qc)]

    def _park(self, msg: Message, missing: Digest) -> Parked:
        self._parked.setdefault(missing, []).append(msg)
        return Parked(msg, missing)


# ---------------------------------------------------------------------------- static FHS


class Direct:
    """Static FHS: one instance of Algorithm 1, driven with no overlay."""

    def __init__(self, me: ValidatorId, tree: Tree, committee: Committee, payload: Payload) -> None:
        self._tree = tree
        self._committee = committee
        self.instance = Instance(
            me=me,
            epoch=tree.tgt(tree.root),
            tree=tree,
            leader=committee.leader,
            safe_proposal=fhs.safe_proposal,
            try_finalise=fhs.try_finalise,
            payload=payload,
            high_qc=tree.root_qc(),
            cur_view=tree.view(tree.root) + 1,
        )

    def start(self, now: float) -> list[fhs.Output]:
        inst = self.instance
        entered = EnteredView(inst.epoch, inst.cur_view, timeout=False)
        return [entered, *inst.on_event(now, self._tree.root_qc())]

    def route(self, now: float, ev: Event) -> list[fhs.Output]:
        return self.instance.on_event(now, ev)

    def timeout(self, epoch: int, view: int) -> list[fhs.Output]:
        return self.instance.on_timeout(view)

    def actives(self) -> tuple[Instance, ...]:
        return (self.instance,)

    def committee(self, epoch: int) -> Committee | None:
        return self._committee if epoch == self.instance.epoch else None

    @property
    def last_finalised(self) -> Digest | None:
        return self.instance.last_finalised


def no_payload(now: float, tree: Tree, parent: Digest, tags: object) -> int:
    return 0


def static_node(
    me: ValidatorId, committee: Committee, *, payload: Payload = no_payload, root: Anchor = GENESIS,
    rules: Rules | None = None
) -> Node:
    """A node of static FHS with one committee: no block is ever a transition attempt."""
    tree = Tree(root, Rules(minlen=INFINITY) if rules is None else rules)
    committees = Committees(tree, PoolGamma((committee,)))
    return Node(me, tree, committees, Direct(me, tree, committee, payload))


# ---------------------------------------------------------------------------- Torch


def torch_node(
    me: ValidatorId, root: Anchor, rules: Rules, gamma: Gamma, *, payload: Payload = no_payload
) -> Node:
    """A node of Torch: the overlay of Algorithm 2 over one instance per epoch."""
    tree = Tree(root, rules)
    committees = Committees(tree, gamma)
    return Node(me, tree, committees, torch.Overlay(me, tree, committees, payload))
