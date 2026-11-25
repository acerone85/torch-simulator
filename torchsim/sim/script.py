"""The scripted driver, for replaying a schedule step by step.

There is no clock and there are no delays. Every message a node sends waits in a pool until
the script releases it, and a timer fires only when the script says so. A message a node sends
to itself is delivered at once.

The driver has one rule of its own. Before it releases a message to a node, it releases to
that node, in chain order, the pooled proposal of every block the message refers to that the
node lacks. A vote drawn by such a release stays in the pool like any other. Each such release
is recorded in `supplied`, so that a replay can state exactly which deliveries it adds to the
schedule it follows.

The script never builds a block, a vote or a certificate. The nodes produce them; the script
names them and asserts on them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from torchsim.fhs import EnteredView
from torchsim.node import Deliver, FormedAggQC, FormedQC, Input, Node, Output, Start, Timeout
from torchsim.types import (
    EpochChange,
    QC,
    AggQC,
    Block,
    Broadcast,
    Digest,
    Message,
    Intent,
    NewView,
    Propose,
    Send,
    ValidatorId,
    Vote,
    referenced,
)


class ScriptError(Exception):
    """The script asked for something the run does not contain."""


@dataclass(frozen=True, slots=True)
class Pending:
    """A message in the pool."""

    seq: int
    frm: ValidatorId
    to: ValidatorId
    msg: Message


@dataclass(frozen=True, slots=True)
class Logged:
    """One output of one node, with the step at which the node produced it."""

    step: int
    node: ValidatorId
    output: Output


@dataclass(frozen=True, slots=True)
class Supplied:
    """A proposal the driver delivered by its own rule: `to` lacked `block`, and `needed_by`,
    the message the script asked for, refers to it directly or through its ancestry."""

    to: ValidatorId
    block: Digest
    needed_by: Message


def refers_to(msg: Message) -> tuple[Digest, ...]:
    """The blocks a node must hold to handle `msg`."""
    match msg:
        case Propose(block):
            return referenced(block.justif) if block.justif is not None else ()
        case Vote():
            return (msg.digest,)
        case NewView():
            return (msg.qc.digest,)
        case Intent():
            return ()
        case EpochChange(chain=chain):
            return referenced(chain[0].justif) if chain and chain[0].justif is not None else ()


class Script:
    def __init__(self, nodes: Sequence[Node]) -> None:
        self.nodes = {node.me: node for node in nodes}
        self.pool: list[Pending] = []
        self.log: list[Logged] = []
        self.blocks: dict[Digest, Block] = {}  # every block proposed in the run
        self.names: dict[Digest, str] = {}
        self.supplied: list[Supplied] = []  # in the order delivered
        self._step = 0
        self._seq = 0

    # --- running the nodes

    def _handle(self, me: ValidatorId, inp: Input) -> list[Output]:
        self._step += 1
        step = self._step
        outputs = self.nodes[me].handle(float(step), inp)
        for output in outputs:
            self.log.append(Logged(step, me, output))
            match output:
                case Send(to, msg):
                    self._send(me, to, msg)
                case Broadcast(msg):
                    if isinstance(msg, Propose):
                        self.blocks.setdefault(msg.block.digest, msg.block)
                    self._send(me, me, msg)
                    for to in sorted(self.nodes):
                        if to != me:
                            self._send(me, to, msg)
                case _:
                    pass
        return outputs

    def _send(self, frm: ValidatorId, to: ValidatorId, msg: Message) -> None:
        if to not in self.nodes:
            raise ScriptError(f"message to {to}, which is not a node of this run")
        if to == frm:
            self._handle(frm, Deliver(msg))
        else:
            self._seq += 1
            self.pool.append(Pending(self._seq, frm, to, msg))

    def start(self) -> None:
        for me in sorted(self.nodes):
            self._handle(me, Start())

    def timeout(self, nodes: Iterable[ValidatorId], view: int, *, epoch: int = 0) -> None:
        """Fire the timer of `view` at the instance of `epoch` of each node. The instance must
        be in that view."""
        for me in nodes:
            if not self._handle(me, Timeout(epoch, view)):
                raise ScriptError(f"node {me} is not in view {view} of epoch {epoch}")

    def view(self, node: ValidatorId, *, epoch: int = 0) -> int:
        """The view the instance of `epoch` at `node` is in."""
        entered = [n.view for n in self.outputs(EnteredView, node) if n.epoch == epoch]
        if not entered:
            raise ScriptError(f"node {node} has no instance of epoch {epoch}")
        return entered[-1]

    def advance(self, nodes: Iterable[ValidatorId], view: int, *, epoch: int = 0) -> None:
        """Fire the timers of each node, view after view, until its instance of `epoch` is in
        `view`. The schedules say only that validators reach a view by timing out."""
        for me in nodes:
            while (at := self.view(me, epoch=epoch)) < view:
                self.timeout([me], at, epoch=epoch)

    # --- releasing messages

    def release(self, pending: Pending) -> None:
        """Deliver a pooled message, after the proposals it depends on."""
        self._release(pending, pending.msg)

    def _release(self, pending: Pending, asked: Message) -> None:
        self.pool.remove(pending)
        for digest in refers_to(pending.msg):
            if digest not in self.nodes[pending.to].tree:
                self._release(self._proposal(pending.to, digest), asked)
                self.supplied.append(Supplied(pending.to, digest, asked))
        self._handle(pending.to, Deliver(pending.msg))

    def _proposal(self, to: ValidatorId, digest: Digest) -> Pending:
        proposal = self._pooled_proposal(to, digest)
        if proposal is None:
            raise ScriptError(f"node {to} lacks {self.label(digest)} and no proposal for it is pooled")
        return proposal

    def _pooled_proposal(self, to: ValidatorId, digest: Digest) -> Pending | None:
        for p in self.pool:
            if p.to == to and isinstance(p.msg, Propose) and p.msg.block.digest == digest:
                return p
        return None

    def deliver_proposal(self, block: Digest, to: Iterable[ValidatorId]) -> None:
        """Deliver the proposal of `block` to those of `to` that lack the block."""
        for node in to:
            if block not in self.nodes[node].tree:
                self.release(self._proposal(node, block))

    def deliver_votes(self, block: Digest, *, frm: Iterable[ValidatorId], to: Iterable[ValidatorId]) -> None:
        """Deliver the votes for `block` of each sender to each recipient. A sender's vote to
        itself was delivered when it was cast."""
        to = tuple(to)
        for sender in frm:
            for node in to:
                if node == sender:
                    continue
                found = [
                    p
                    for p in self.pool
                    if (p.frm, p.to) == (sender, node) and isinstance(p.msg, Vote) and p.msg.digest == block
                ]
                self._release_one(f"vote of {sender} for {self.label(block)} to {node}", found)

    def deliver_newviews(self, view: int, *, frm: Iterable[ValidatorId], to: ValidatorId) -> None:
        """Deliver the NewViews for `view` of each sender to `to`. A sender's NewView to itself
        was delivered when it was sent."""
        for sender in frm:
            if sender == to:
                continue
            found = [
                p
                for p in self.pool
                if (p.frm, p.to) == (sender, to) and isinstance(p.msg, NewView) and p.msg.view == view
            ]
            self._release_one(f"NewView of {sender} for view {view} to {to}", found)

    def _release_one(self, what: str, found: list[Pending]) -> None:
        if len(found) != 1:
            raise ScriptError(f"{len(found)} pooled messages match: {what}")
        self.release(found[0])

    def release_pooled(self, wanted: Callable[[Pending], bool] = lambda p: True) -> None:
        """Deliver the messages now in the pool that `wanted` selects, oldest first. A message
        sent during these deliveries stays in the pool: the run would not end otherwise."""
        for pending in [p for p in self.pool if wanted(p)]:
            if pending in self.pool:  # not already released as a dependency
                self.release(pending)

    # --- naming and reading the run

    def label(self, digest: Digest) -> str:
        return self.names.get(digest, f"{digest:016x}")

    def proposed(self, name: str, *, view: int, by: ValidatorId) -> Block:
        """The one block proposed at `view` by `by`. It is given `name` from here on."""
        found = [b for b in self.blocks.values() if b.view == view and b.proposer == by]
        if len(found) != 1:
            raise ScriptError(f"{len(found)} blocks proposed at view {view} by {by}")
        self.names[found[0].digest] = name
        return found[0]

    def outputs[T](self, kind: type[T], node: ValidatorId | None = None) -> list[T]:
        """The outputs of one kind, of one node or of all, in the order produced."""
        return [
            e.output
            for e in self.log
            if isinstance(e.output, kind) and (node is None or e.node == node)
        ]

    def sent[T: Message](self, kind: type[T], node: ValidatorId | None = None) -> list[T]:
        """The messages of one kind that one node or all nodes sent."""
        found: list[T] = []
        for e in self.log:
            if node is not None and e.node != node:
                continue
            if isinstance(e.output, Send | Broadcast) and isinstance(e.output.msg, kind):
                found.append(e.output.msg)
        return found

    def voters(self, block: Digest) -> set[ValidatorId]:
        return {v.sender for v in self.sent(Vote) if v.digest == block}

    def qc(self, node: ValidatorId, block: Digest) -> QC:
        """The QC `node` formed for `block`."""
        found = [n.qc for n in self.outputs(FormedQC, node) if n.qc.digest == block]
        if len(found) != 1:
            raise ScriptError(f"node {node} formed {len(found)} QCs for {self.label(block)}")
        return found[0]

    def qc_formers(self, block: Digest) -> set[ValidatorId]:
        return {e.node for e in self.log if isinstance(e.output, FormedQC) and e.output.qc.digest == block}

    def aggqc(self, node: ValidatorId, view: int) -> AggQC:
        """The AggQC `node` formed for `view`."""
        found = [n.agg for n in self.outputs(FormedAggQC, node) if n.agg.view == view]
        if len(found) != 1:
            raise ScriptError(f"node {node} formed {len(found)} AggQCs for view {view}")
        return found[0]

    def finalised(self, node: ValidatorId) -> Digest | None:
        return self.nodes[node].last_finalised

    # --- Byzantine / injected messages for ablation replays

    def inject(self, frm: ValidatorId, to: ValidatorId, msg: Message, *, name: str | None = None) -> None:
        """Place a crafted (Byzantine) message from `frm` to `to` directly into the pool."""
        if to not in self.nodes:
            raise ScriptError(f"message to {to}, which is not a node of this run")
        if isinstance(msg, Propose):
            self.blocks.setdefault(msg.block.digest, msg.block)
            if name is not None:
                self.names[msg.block.digest] = name
        self._seq += 1
        self.pool.append(Pending(self._seq, frm, to, msg))

    def inject_broadcast(self, frm: ValidatorId, msg: Message, *, name: str | None = None) -> None:
        """Place a crafted (Byzantine) broadcast from `frm` to every node in the run."""
        if isinstance(msg, Propose):
            self.blocks.setdefault(msg.block.digest, msg.block)
            if name is not None:
                self.names[msg.block.digest] = name
        for to in sorted(self.nodes):
            self._seq += 1
            self.pool.append(Pending(self._seq, frm, to, msg))
