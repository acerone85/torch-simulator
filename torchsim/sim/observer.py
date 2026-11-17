"""What a timed run records.

An observer sees every step of every node: the input and the outputs it produced. `Trace`
keeps all of it in a canonical form. `Blocks` keeps one record per proposed block.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Protocol

from torchsim.chain import Anchor, Tree
from torchsim.fhs import Finalised
from torchsim.node import Deliver, FormedQC, Input, Output
from torchsim.rules import Rules
from torchsim.types import Block, Broadcast, Digest, Propose, ValidatorId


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
