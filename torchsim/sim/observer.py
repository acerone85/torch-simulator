"""What a timed run records, and the online invariant checks.

An observer sees every step of every node: the input and the outputs it produced. `Trace`
keeps all of it in a canonical form. `Blocks` keeps one record per proposed block.
`Invariants` checks the invariants of design §9 while the run proceeds.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import NoReturn, Protocol

from torchsim.chain import Anchor, Tree, snapshot_height
from torchsim.fhs import Finalised, Instance
from torchsim.gamma import Committee
from torchsim.node import Deliver, Direct, FormedQC, Input, Node, Output
from torchsim.rules import Rules
from torchsim.torch import Activated, Overlay
from torchsim.types import QC, Block, Broadcast, Digest, Propose, ValidatorId


class Observer(Protocol):
    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None: ...


# ---------------------------------------------------------------------------- the trace


def canonical(x: object) -> object:
    """`x` as nested tuples whose `repr` does not depend on the interpreter run. A block is
    named by its digest, and a set is sorted."""
    if isinstance(x, Block):
        return ("Block", x.digest)
    if isinstance(x, frozenset):
        return tuple(sorted(x))
    if isinstance(x, tuple):
        return tuple(canonical(y) for y in x)
    if is_dataclass(x) and not isinstance(x, type):
        return (type(x).__name__, *(canonical(getattr(x, f.name)) for f in fields(x)))
    return x


class Trace:
    """Every output of every node, as (time, node, output), in the order produced."""

    def __init__(self) -> None:
        self.rows: list[tuple[float, ValidatorId, object]] = []

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        self.rows += [(now, node, canonical(output)) for output in outputs]

    def digest(self) -> str:
        return hashlib.blake2b(repr(self.rows).encode(), digest_size=16).hexdigest()


# ---------------------------------------------------------------------------- the block table


@dataclass(slots=True)
class BlockRecord:
    digest: Digest
    height: int
    view: int
    proposer: ValidatorId
    src: int
    tgt: int
    estart: int
    payload: int
    cum: int
    proposed_at: float
    # When the first node formed a QC for the block.
    certified_at: float | None = None
    # When the first node finalised the block, and the view of the proposal that made it do so.
    final_at: float | None = None
    final_view: int | None = None

    @property
    def attempt(self) -> bool:
        return self.src != self.tgt


class Blocks:
    """One record per block proposed, in the order proposed."""

    def __init__(self, root: Anchor, rules: Rules) -> None:
        self._tree = Tree(root, rules)
        self.records: dict[Digest, BlockRecord] = {}

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        for output in outputs:
            match output:
                case Broadcast(Propose(block)):
                    self._proposed(now, block)
                case FormedQC(qc):
                    record = self.records[qc.digest]
                    if record.certified_at is None:
                        record.certified_at = now
                case Finalised(_, digest):
                    match inp:
                        case Deliver(Propose(completing)):
                            self._finalised(now, digest, completing.view)
                        case _:
                            raise AssertionError("a block is finalised on a proposal")
                case _:
                    pass

    def _proposed(self, now: float, block: Block) -> None:
        tree = self._tree
        d = tree.add(block)
        self.records[d] = BlockRecord(
            digest=d,
            height=tree.height(d),
            view=block.view,
            proposer=block.proposer,
            src=tree.src(d),
            tgt=block.tgt,
            estart=block.estart,
            payload=block.payload,
            cum=tree.cum(d),
            proposed_at=now,
        )

    def _finalised(self, now: float, digest: Digest, view: int) -> None:
        """A node finalised `digest`, and with it every ancestor not yet final anywhere."""
        at: Digest | None = digest
        while at is not None and (record := self.records.get(at)) is not None and record.final_at is None:
            record.final_at, record.final_view = now, view
            at = self._tree.parent(at)

    def final(self) -> list[BlockRecord]:
        """The blocks some node has finalised, by height."""
        return sorted((r for r in self.records.values() if r.final_at is not None), key=lambda r: r.height)


# ---------------------------------------------------------------------------- the invariants


class InvariantViolation(AssertionError):
    """An invariant of design §9 failed. The run stops at the step that violated it."""


class Invariants:
    """The online invariant checks of §9:

    1. the blocks finalised by honest nodes are pairwise chain-comparable;
    2. all certified attempts from an epoch extend the same snapshot block, and all honest
       instances of an epoch run with the same committee;
    3. at most one block is certified per (source epoch, view);
    4. curView[e] >= view(highQC_e) + 1 at every honest active instance (Lemma 7).

    Invariant 5, honest-to-honest delivery within delta after GST, is the network's own
    guarantee; it is asserted there once the adversarial scheduler exists. The constant and
    jitter delay models never exceed delta.

    The checker keeps its own tree from the proposals it observes. Invariants 2 and 4 read
    the state of the honest nodes, which `attach` hands it before the run starts; `run.build`
    attaches the nodes it creates. A fault wrapper filters outputs only, so the wrapped node
    is the honest one to check.
    """

    def __init__(self, root: Anchor, rules: Rules) -> None:
        self._rules = rules
        self._tree = Tree(root, rules)
        self._nodes: dict[ValidatorId, Node] = {}
        self._certified: dict[tuple[int, int], Digest] = {}  # (source epoch, view) -> block
        self._snapshot: dict[int, Digest | None] = {}  # source epoch of an attempt -> snapshot
        self._committee: dict[int, Committee] = {}  # epoch -> its committee at activation
        self._final: Digest | None = None  # the highest block finalised anywhere

    def attach(self, nodes: Iterable[Node]) -> None:
        for node in nodes:
            self._nodes[node.me] = node

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        for output in outputs:
            match output:
                case Broadcast(Propose(block)):
                    self._tree.add(block)
                case FormedQC(qc):
                    self._check_certified(now, node, qc)
                case Finalised(_, digest):
                    self._check_final(now, node, digest)
                case Activated(epoch):
                    self._check_committee(now, node, epoch)
                case _:
                    pass
        honest = self._nodes.get(node)
        if honest is not None:
            self._check_views(now, honest)

    def _fail(self, now: float, node: ValidatorId, message: str) -> NoReturn:
        raise InvariantViolation(f"at t={now}, node {node}: {message}")

    def _check_certified(self, now: float, node: ValidatorId, qc: QC) -> None:
        """Invariants 3 and 2: per-(epoch, view) uniqueness, and the snapshot of an attempt."""
        tree, digest = self._tree, qc.digest
        src = tree.src(digest)
        first = self._certified.setdefault((src, qc.view), digest)
        if first != digest:
            self._fail(now, node, f"two blocks certified in epoch {src}, view {qc.view}: {first} and {digest}")
        if tree.is_attempt(digest):
            snapshot = tree.ancestor_at(digest, snapshot_height(tree.estart(digest), self._rules.minlen))
            if src not in self._snapshot:
                self._snapshot[src] = snapshot
            elif self._snapshot[src] != snapshot:
                self._fail(now, node, f"certified attempts from epoch {src} extend different snapshots")

    def _check_final(self, now: float, node: ValidatorId, digest: Digest) -> None:
        """Invariant 1. Each new finalised block is compared with the highest so far; the
        ancestors of one block are a chain, so pairwise comparability follows."""
        last = self._final
        if last is not None and last != digest:
            low, high = sorted((last, digest), key=self._tree.height)
            if self._tree.ancestor_at(high, self._tree.height(low)) != low:
                self._fail(now, node, f"finalised blocks {last} and {digest} are not chain-comparable")
            digest = high
        self._final = digest

    def _check_committee(self, now: float, node: ValidatorId, epoch: int) -> None:
        """Invariant 2: every honest instance of an epoch runs with the same committee."""
        honest = self._nodes.get(node)
        if honest is None or not isinstance(honest.router, Overlay):
            return
        committee = honest.router.committee(epoch)
        assert committee is not None
        first = self._committee.setdefault(epoch, committee)
        if first != committee:
            self._fail(now, node, f"the instance of epoch {epoch} activated with another committee")

    def _check_views(self, now: float, honest: Node) -> None:
        """Invariant 4, after every step of the node."""
        for inst in _instances(honest):
            if inst.cur_view < inst.high_qc.view + 1:
                self._fail(
                    now,
                    honest.me,
                    f"epoch {inst.epoch}: curView {inst.cur_view} < view(highQC) + 1 = {inst.high_qc.view + 1}",
                )


def _instances(node: Node) -> tuple[Instance, ...]:
    match node.router:
        case Overlay() as overlay:
            return overlay.actives()
        case Direct() as direct:
            return (direct.instance,)
        case _:
            return ()
