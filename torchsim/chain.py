"""The block tree of one node, with the epoch tags of Definition 1.

A node knows only the blocks it has received. The tree gives each of them a parent, a height
and a source epoch, all derived from the block's justification, and checks the tags the
proposer claimed. Its root is the anchor, which generalises the genesis block: a block that
is certified by convention and may have any height, view and tags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from torchsim.rules import Rules
from torchsim.types import NO_PROPOSER, QC, Block, Digest, Justification, referenced


@dataclass(frozen=True, slots=True)
class Tags:
    """The epoch tags of a block: source epoch, target epoch, and its epoch's start height."""

    src: int
    tgt: int
    estart: int


@dataclass(frozen=True, slots=True)
class Anchor:
    """The root of every tree in a run. Its ancestors are final by convention."""

    block: Block
    height: int
    src: int


def anchor(*, height: int, view: int, src: int, tgt: int, estart: int) -> Anchor:
    block = Block(view=view, proposer=NO_PROPOSER, justif=None, payload=0, tgt=tgt, estart=estart)
    return Anchor(block=block, height=height, src=src)


# Definition 1: the genesis block has tgt = 0 and estart = 0, at view 0 and height 0. The
# definition gives it no source epoch; rule (2) needs one for its child, and 0 makes epoch 0
# start at height 0.
GENESIS: Final = anchor(height=0, view=0, src=0, tgt=0, estart=0)


def source_epoch(parent_tgt: int) -> int:
    """Definition 1, rule (1): src(B) = tgt(P)."""
    return parent_tgt


def epoch_start(src: int, parent_src: int, parent_estart: int, height: int) -> int:
    """Definition 1, rule (2): estart(B) = height(B) if src(B) != src(P), else estart(P)."""
    return height if src != parent_src else parent_estart


def target_epoch(src: int, estart: int, height: int, qc_link: bool, minlen: float) -> int:
    """Definition 1, rule (3): tgt(B) = src(B) + 1 if estart(B) + M - 1 <= height(B) and
    P ->qc B, else src(B)."""
    return src + 1 if estart + minlen - 1 <= height and qc_link else src


def snapshot_height(estart: int, minlen: float) -> float:
    """The height of the snapshot block of an epoch that starts at `estart`: estart + M - 2."""
    return estart + minlen - 2


def derivation_snapshot_height(estart: int, rules: Rules) -> float:
    """Height from which Gamma reads the next committee (estart + M - 2 + snapshot_offset)."""
    return estart + rules.minlen - 2 + rules.snapshot_offset


class UnknownBlock(Exception):
    """A block or certificate refers to blocks the tree does not hold."""

    def __init__(self, missing: tuple[Digest, ...]) -> None:
        super().__init__(f"unknown blocks: {missing}")
        self.missing = missing


@dataclass(frozen=True, slots=True)
class _Entry:
    block: Block
    parent: Digest | None
    height: int
    src: int
    cum: int
    up: tuple[Digest, ...]  # binary-lifting ancestors at distances 2^0, 2^1, ...


class Tree:
    def __init__(self, root: Anchor, rules: Rules) -> None:
        self.rules = rules
        self.root: Digest = root.block.digest
        self._entries: dict[Digest, _Entry] = {
            self.root: _Entry(root.block, None, root.height, root.src, 0, ())
        }

    def __contains__(self, digest: Digest) -> bool:
        return digest in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def install_root(self, block: Block, terminal: QC) -> None:
        """Only Finality-gated admits epoch-start blocks with verified boundary-finalisation proofs."""
        raise ValueError("epoch-start block outside Finality-gated")

    # --- what the tree knows about a block it holds

    def block(self, digest: Digest) -> Block:
        return self._entries[digest].block

    def parent(self, digest: Digest) -> Digest | None:
        """parent(B) = block(qc(justif(B))); None for the anchor."""
        return self._entries[digest].parent

    def height(self, digest: Digest) -> int:
        return self._entries[digest].height

    def view(self, digest: Digest) -> int:
        return self._entries[digest].block.view

    def src(self, digest: Digest) -> int:
        return self._entries[digest].src

    def tgt(self, digest: Digest) -> int:
        return self._entries[digest].block.tgt

    def estart(self, digest: Digest) -> int:
        return self._entries[digest].block.estart

    def cum(self, digest: Digest) -> int:
        """The transactions on the chain from the anchor to this block, the block included."""
        return self._entries[digest].cum

    def is_attempt(self, digest: Digest) -> bool:
        """A transition attempt has src(B) != tgt(B); every other block is a churn block."""
        entry = self._entries[digest]
        return entry.src != entry.block.tgt

    # --- certificates

    def lacking(self, digests: tuple[Digest, ...]) -> tuple[Digest, ...]:
        """Those of `digests` whose block the tree does not hold, without repeats."""
        return tuple(dict.fromkeys(d for d in digests if d not in self._entries))

    def root_qc(self) -> QC:
        """The QC of the anchor. It is valid by convention and has no signers."""
        return QC(self.root, self.view(self.root), frozenset())

    def qc_key(self, qc: QC) -> tuple[int, int]:
        """The order on QCs: lexicographic by source epoch, then view. qc <= qc' iff
        qc_key(qc) <= qc_key(qc'). Under one epoch (or view_only_qc_order) it is view order."""
        if self.rules.view_only_qc_order:
            return (0, qc.view)
        return (self._entries[qc.digest].src, qc.view)

    def qc_of(self, j: Justification) -> QC:
        """qc(j): j itself if it is a QC, else the greatest QC that the AggQC carries."""
        if isinstance(j, QC):
            return j
        return max(j.qcs, key=self.qc_key)

    # --- admission

    def add(self, block: Block) -> Digest:
        """Admit `block`, deriving its parent, height and source epoch.

        The claimed tags are stored as claimed; `tags_valid` checks them. Raises
        `UnknownBlock` if the tree lacks the block of a QC in the justification.
        """
        digest = block.digest
        if digest in self._entries:
            return digest
        if block.justif is None:
            raise ValueError("only the anchor has no justification")
        missing = self.lacking(referenced(block.justif))
        if missing:
            raise UnknownBlock(missing)
        parent = self.qc_of(block.justif).digest
        p = self._entries[parent]
        src = source_epoch(p.block.tgt)
        up: list[Digest] = [parent]
        k = 0
        while k < len(self._entries[up[k]].up):
            up.append(self._entries[up[k]].up[k])
            k += 1
        self._entries[digest] = _Entry(block, parent, p.height + 1, src, p.cum + block.payload, tuple(up))
        return digest

    # --- Definition 1

    def qc_link(self, parent: Digest, child: Digest) -> bool:
        """B ->qc B': parent(B') = B and view(B') = view(B) + 1."""
        return self.parent(child) == parent and self.view(child) == self.view(parent) + 1

    def derive_tags(self, parent: Digest, view: int) -> Tags:
        """The tags Definition 1 gives a block proposed at `view` that extends `parent`."""
        p = self._entries[parent]
        height = p.height + 1
        src = source_epoch(p.block.tgt)
        estart = epoch_start(src, p.src, p.block.estart, height)
        qc_link = view == p.block.view + 1
        tgt = target_epoch(src, estart, height, qc_link, self.rules.minlen)
        return Tags(src=src, tgt=tgt, estart=estart)

    def tags_valid(self, digest: Digest) -> bool:
        """Whether the claimed tags of a held block satisfy rules (1)-(3)."""
        entry = self._entries[digest]
        if entry.parent is None:
            return True
        tags = self.derive_tags(entry.parent, entry.block.view)
        return entry.block.tgt == tags.tgt and entry.block.estart == tags.estart

    # --- ancestry

    def ancestor_at(self, digest: Digest, height: float) -> Digest | None:
        """The ancestor of a block at `height`, the block itself included. None if the height
        is below the anchor or above the block."""
        entry = self._entries[digest]
        if height > entry.height or height < self._entries[self.root].height:
            return None
        diff = entry.height - int(height)
        bit = 0
        while diff > 0:
            if diff & 1:
                digest = entry.up[bit]
                entry = self._entries[digest]
            diff >>= 1
            bit += 1
        return digest


def make_tree(root: Anchor, rules: Rules) -> Tree:
    """Select the protocol's ancestry model, including observation-only trees."""
    if rules.handoff == "finality-gated":
        from torchsim.finality_gated import FinalityGatedTree
        return FinalityGatedTree(root, rules)
    return Tree(root, rules)
