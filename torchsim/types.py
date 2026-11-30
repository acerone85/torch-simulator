"""Blocks, certificates and messages (the paper's "Blocks and certificates").

Signatures are symbolic: a vote or a NewView names its sender, and a certificate lists its
signers. Whether a certificate is valid is decided by the aggregator, not here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Final

type ValidatorId = int
type Digest = int

# The anchor block has no proposer.
NO_PROPOSER: Final[ValidatorId] = -1

# Frozen, opaque hash namespaces preserve identities and seeded schedules across renames.
EPOCH_START_HASH_NAMESPACE: Final[str] = bytes.fromhex(
    "6469656d2d67656e65736973"
).decode("ascii")
EPOCH_FAILURE_HASH_NAMESPACE: Final[str] = bytes.fromhex(
    "6469656d2d6661696c65642d76696577"
).decode("ascii")


def digest_of(*parts: object) -> Digest:
    """A 64-bit digest of `parts`.

    The parts are ints, strings and tuples of them, whose `repr` is canonical. The built-in
    `hash` is never used: it changes between interpreter runs.
    """
    data = repr(parts).encode()
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


@dataclass(frozen=True, slots=True)
class QC:
    """A quorum certificate <digest(B), view(B), sigma>."""

    digest: Digest
    view: int
    signers: frozenset[ValidatorId]

    def content(self) -> tuple[object, ...]:
        return ("qc", self.digest, self.view, tuple(sorted(self.signers)))


@dataclass(frozen=True, slots=True)
class NewView:
    """NewView_i(v, qc): sent on the timeout of view v, carrying the sender's greatest QC."""

    view: int
    qc: QC
    sender: ValidatorId


@dataclass(frozen=True, slots=True)
class AggQC:
    """An aggregate QC <v, {qc_i}, sigma>.

    It keeps the NewViews it aggregates, so the constituent QCs are retained. Which of them is
    qc(j) depends on the order on QCs and is computed by the block tree.
    """

    view: int
    newviews: tuple[NewView, ...]

    @property
    def qcs(self) -> tuple[QC, ...]:
        return tuple(nv.qc for nv in self.newviews)

    def content(self) -> tuple[object, ...]:
        return ("agg", self.view, tuple((nv.sender, nv.view, nv.qc.content()) for nv in self.newviews))


type Justification = QC | AggQC


def referenced(j: Justification) -> tuple[Digest, ...]:
    """The digests of the blocks certified by the QCs that `j` carries."""
    if isinstance(j, QC):
        return (j.digest,)
    return tuple(qc.digest for qc in j.qcs)


@dataclass(frozen=True, slots=True)
class Block:
    """A block: payload, view, justification, and the claimed epoch tags.

    `tgt` and `estart` are claimed by the proposer and checked by every voter against
    Definition 1. The height and the source epoch are not stored: a node derives them from
    the parent when it admits the block to its tree. `payload` is the number of transactions
    the block carries. Only the anchor has no justification.
    """

    view: int
    proposer: ValidatorId
    justif: Justification | None
    payload: int
    tgt: int
    estart: int
    domain: int = 0
    payload_at: float = 0.0  # Last payload proposal time; drains inherit it.
    digest: Digest = field(init=False, compare=False)

    def __post_init__(self) -> None:
        justif = self.justif.content() if self.justif is not None else ("anchor",)
        parts = (self.view, self.proposer, justif, self.payload, self.tgt, self.estart)
        d = digest_of(*parts) if self.domain == 0 else digest_of(*parts, self.domain)
        if self.payload_at != 0.0:
            d = digest_of(d, "payload-at", self.payload_at)
        object.__setattr__(self, "digest", d)


@dataclass(frozen=True, slots=True)
class Propose:
    """Propose(B), broadcast by the proposer of B."""

    block: Block


@dataclass(frozen=True, slots=True)
class Vote:
    """vote_i(B): the sender's signature on (view(B), digest(B))."""

    view: int
    digest: Digest
    sender: ValidatorId


@dataclass(frozen=True, slots=True)
class Intent:
    """Intent_i(e, v): the sender wants epoch e to advance to at least view v."""

    epoch: int
    view: int
    sender: ValidatorId


@dataclass(frozen=True, slots=True)
class EpochChange:
    """Boundary-finalisation proof: boundary-to-drain headers and the terminal QC."""

    epoch: int
    boundary: Digest
    chain: tuple[Block, ...]
    qc: QC
    collector_view: int = 0


@dataclass(frozen=True, slots=True)
class EpochInstalled:
    """Local observation of a verified epoch-start block; never a network proposal."""

    root: Block
    proof: EpochChange


type Message = Propose | Vote | NewView | Intent | EpochChange


@dataclass(frozen=True, slots=True)
class Send:
    """An output of a node: send `msg` to one validator."""

    to: ValidatorId
    msg: Message


@dataclass(frozen=True, slots=True)
class Broadcast:
    """An output of a node: send `msg` to every validator, the sender included."""

    msg: Message
