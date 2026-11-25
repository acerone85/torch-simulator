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

from torchsim.chain import make_tree, Anchor, Tree, snapshot_height
from collections import deque
from torchsim.fhs import EnteredView, Finalised, Instance
from torchsim.gamma import Committee
from torchsim.node import Deliver, Direct, FormedQC, Input, Node, Output
from torchsim.rules import Rules
from torchsim.torch import Activated, Completed, Overlay
from torchsim.types import EpochInstalled, QC, Block, Broadcast, Digest, Propose, ValidatorId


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
        self._tree = make_tree(root, rules)
        self.records: dict[Digest, BlockRecord] = {}

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        for output in outputs:
            match output:
                case EpochInstalled(root, proof):
                    self._tree.install_root(root, proof.qc)
                case Broadcast(Propose(block)):
                    self._proposed(now, block)
                case FormedQC(qc):
                    record = self.records[qc.digest]
                    if record.certified_at is None:
                        record.certified_at = now
                case Finalised(_, digest, by_view):
                    if by_view >= 0:
                        self._finalised(now, digest, by_view)
                    else:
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
        self._tree = make_tree(root, rules)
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
                case EpochInstalled(root, proof):
                    self._tree.install_root(root, proof.qc)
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
        if honest is None:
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
    return node.router.actives()



# ---------------------------------------------------------------------------- liveness watchdog


class LivenessStall(AssertionError):
    """A run failed to advance finality or complete a handoff within its bound after GST."""

    def __init__(
        self, message: str, history: tuple[tuple[float, ValidatorId, object], ...] = ()
    ) -> None:
        super().__init__(message)
        self.history = history


class Watchdog:
    """Liveness watchdog (design §9).

    After `gst`, checks that finality (and handoffs, when minlen is finite) keep advancing
    within `max_views` views and, optionally, within `max_silence` simulated time. On a
    stall, raises `LivenessStall` carrying the trace from the latest snapshot onwards.
    """

    def __init__(
        self,
        root: Anchor,
        rules: Rules,
        *,
        max_views: int,
        gst: float = 0.0,
        max_silence: float | None = None,
        history_limit: int = 500,
    ) -> None:
        self._tree = make_tree(root, rules)
        self._rules = rules
        self.max_views = max_views
        self.gst = gst
        self.max_silence = max_silence
        self._last_final_height = root.height
        self._last_final_view = root.block.view
        self._last_final_time = 0.0
        self._max_epoch_final = -1
        self._last_handoff_view = root.block.view
        self._completed_epochs: set[int] = set()
        self._history: deque[tuple[float, ValidatorId, Output]] = deque(maxlen=history_limit)

    @property
    def max_epoch_final(self) -> int:
        """Highest source epoch with at least one finalised block (-1 before any block finalises)."""
        return self._max_epoch_final

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        for output in outputs:
            match output:
                case EpochInstalled(root, proof):
                    self._tree.install_root(root, proof.qc)
                case Broadcast(Propose(block)):
                    if block.digest not in self._tree:
                        self._tree.add(block)
                case Finalised(_, digest):
                    h = self._tree.height(digest)
                    if h > self._last_final_height:
                        self._last_final_height = h
                        self._last_final_view = max(self._last_final_view, self._tree.view(digest))
                        self._last_final_time = now
                        src = self._tree.src(digest)
                        if src > self._max_epoch_final:
                            self._max_epoch_final = src
                            self._last_handoff_view = max(self._last_handoff_view, self._last_final_view)
                        self._history.clear()
                case Completed(epoch):
                    if epoch not in self._completed_epochs:
                        self._completed_epochs.add(epoch)
                        self._last_handoff_view = max(self._last_handoff_view, self._last_final_view)
                case EnteredView(epoch, view, _):
                    if now >= self.gst and view - self._last_final_view > self.max_views:
                        self._stall(
                            now,
                            f"epoch {epoch} reached view {view} while last finalised view is "
                            f"{self._last_final_view} (bound {self.max_views})",
                        )
                    if (
                        now >= self.gst
                        and self._rules.minlen != float("inf")
                        and view - self._last_handoff_view > self.max_views + int(self._rules.minlen)
                    ):
                        self._stall(
                            now,
                            f"epoch {epoch} reached view {view} with no handoff completion since "
                            f"view {self._last_handoff_view} (bound {self.max_views + int(self._rules.minlen)})",
                        )
                case _:
                    pass
            if now >= self.gst:
                self._history.append((now, node, output))

        if now >= self.gst and self.max_silence is not None:
            baseline = max(self.gst, self._last_final_time)
            if now - baseline > self.max_silence:
                self._stall(
                    now,
                    f"no finality progress for {now - baseline:.1f} time units "
                    f"(bound {self.max_silence}, last finalised height {self._last_final_height} "
                    f"at view {self._last_final_view})",
                )

    def check_end(self, now: float) -> None:
        """Verify at the end of a run that finality did not silently stall before `now`."""
        if now >= self.gst and self.max_silence is not None:
            baseline = max(self.gst, self._last_final_time)
            if now - baseline > self.max_silence:
                self._stall(
                    now,
                    f"run ended at t={now:.1f} with no finality since t={self._last_final_time:.1f} "
                    f"(bound {self.max_silence}, last finalised height {self._last_final_height})",
                )

    def _stall(self, now: float, reason: str) -> NoReturn:
        canon = tuple((t, n, canonical(ev)) for t, n, ev in self._history)
        tail = "\n".join(f"  t={t:.2f} n={n} {ev}" for t, n, ev in canon[-20:])
        raise LivenessStall(f"liveness stall at t={now:.2f}: {reason}\nrecent events:\n{tail}", canon)
