"""Hand-built blocks and certificates for a static committee of four."""

from __future__ import annotations

from torchsim.chain import GENESIS, Tree
from torchsim.fhs import Instance, safe_proposal, try_finalise
from torchsim.gamma import Committee, Committees, PoolGamma
from torchsim.rules import INFINITY, Rules
from torchsim.types import QC, AggQC, Block, Digest, Justification, NewView, ValidatorId

C = Committee((0, 1, 2, 3))


def tree() -> Tree:
    return Tree(GENESIS, Rules(minlen=INFINITY))


def committees(t: Tree) -> Committees:
    return Committees(t, PoolGamma((C,)))


def qc(t: Tree, digest: Digest, signers: tuple[ValidatorId, ...] = (0, 1, 2)) -> QC:
    if digest == t.root:
        return t.root_qc()
    return QC(digest, t.view(digest), frozenset(signers))


def aggqc(t: Tree, view: int, carried: tuple[Digest, ...], senders: tuple[ValidatorId, ...] = (0, 1, 2)) -> AggQC:
    """An AggQC for `view` whose NewViews carry the QCs of the `carried` blocks."""
    return AggQC(view, tuple(NewView(view, qc(t, d), s) for s, d in zip(senders, carried, strict=True)))


def block(t: Tree, view: int, justif: Justification, *, proposer: ValidatorId | None = None, payload: int = 0) -> Block:
    """A block at `view` on `justif`, from the leader of the view unless stated."""
    tags = t.derive_tags(t.qc_of(justif).digest, view)
    by = C.leader(view) if proposer is None else proposer
    return Block(view, by, justif, payload, tags.tgt, tags.estart)


def extend(t: Tree, parent: Digest, view: int) -> Digest:
    """Admit a block at `view` justified by the QC of `parent`."""
    return t.add(block(t, view, qc(t, parent)))


def instance(t: Tree, me: ValidatorId, *, cur_view: int = 1) -> Instance:
    return Instance(
        me=me,
        epoch=0,
        tree=t,
        leader=C.leader,
        safe_proposal=safe_proposal,
        try_finalise=try_finalise,
        payload=lambda now, tree, parent, tags: 0,
        high_qc=t.root_qc(),
        cur_view=cur_view,
    )
