"""Finality-gated handoff over the shared Fast-HotStuff core, activated from genesis.

Execution height advances on payload proposals (including zero-transaction payloads),
never on drains or epoch-start blocks. Outgoing collectors certify drains and broadcast
a boundary-finalisation proof. Only that verified proof installs a synthetic epoch-start QC.
Views restart at one; no Torch overlay or boundary-vote fanout is used.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from torchsim import fhs
from torchsim.chain import GENESIS, Anchor, Tags, Tree
from torchsim.fhs import Aggregator, EnteredView, Event, Finalised, Instance, Payload, Update, qc_of_event
from torchsim.gamma import Committee, Committees, Gamma
from torchsim.node import Dropped, Node, Output
from torchsim.rules import Rules
from torchsim.torch import Activated, Completed
from torchsim.types import (
    EPOCH_START_HASH_NAMESPACE, NO_PROPOSER, QC, AggQC, Block, Broadcast, Digest, EpochChange, EpochInstalled,
    Message, Propose, Send, digest_of, referenced,
)


class FinalityGatedTree(Tree):
    """Consensus ancestry plus a separate fixed execution-height counter."""

    def __init__(self, root: Anchor, rules: Rules) -> None:
        if rules.handoff != "finality-gated" or rules.minlen == float("inf"):
            raise ValueError("Finality-gated needs a finite epoch length")
        super().__init__(root, rules)
        self.length = int(rules.minlen)
        self.execution_heights: dict[Digest, int] = {self.root: 0}
        self.roots: dict[int, Digest] = {0: self.root}
        self.virtual: set[Digest] = set()

    def execution_height(self, digest: Digest) -> int:
        return self.execution_heights[digest]

    def is_drain(self, digest: Digest) -> bool:
        parent = self.parent(digest)
        return (parent is not None and digest not in self.virtual
                and self.execution_height(parent) == (self.src(digest) + 1) * self.length)

    def is_boundary(self, digest: Digest) -> bool:
        return (digest not in self.virtual and digest != self.root and not self.is_drain(digest)
                and self.execution_height(digest) == (self.src(digest) + 1) * self.length)

    def add(self, block: Block) -> Digest:
        if block.digest in self:
            return block.digest
        if block.proposer == NO_PROPOSER:
            raise ValueError("epoch-start blocks require a verified boundary-finalisation proof")
        digest = super().add(block)
        parent = self.parent(digest)
        assert parent is not None
        height = self.execution_height(parent)
        boundary = (self.src(digest) + 1) * self.length
        self.execution_heights[digest] = height if height == boundary else height + 1
        return digest

    def derive_tags(self, parent: Digest, view: int) -> Tags:
        epoch = self.tgt(parent)
        root = self.roots[epoch]
        return Tags(epoch, epoch, self.height(root) + 1)

    def tags_valid(self, digest: Digest) -> bool:
        if digest == self.root or digest in self.virtual:
            return True
        b = self.block(digest)
        return (super().tags_valid(digest) and b.domain == 0 and b.payload >= 0
                and (not self.is_drain(digest) or b.payload == 0))

    def epoch_start_block(self, boundary: Digest, epoch: int, domain: int) -> Block:
        # Signer subsets and terminal drain hashes must not affect epoch-start identity.
        return Block(0, NO_PROPOSER, QC(boundary, self.view(boundary), frozenset()),
                     0, epoch, self.height(boundary) + 2, domain, self.block(boundary).payload_at)

    def install_root(self, block: Block, terminal: QC) -> None:
        assert block.justif is not None
        boundary = self.qc_of(block.justif).digest
        if block != self.epoch_start_block(boundary, self.src(boundary) + 1, block.domain):
            raise ValueError("incorrect epoch-start block")
        if block.digest in self:
            return
        d = Tree.add(self, block)
        self._entries[d] = replace(self._entries[d], src=block.tgt)
        self.execution_heights[d] = self.execution_height(boundary)
        self.virtual.add(d)
        self.roots[block.tgt] = d


class FinalityGatedCommittees(Committees):
    """Epoch queries use the same agnostic provider, with activation owned by the Finality-gated router."""

    def __init__(self, tree: Tree, gamma: Gamma) -> None:
        super().__init__(tree, gamma)
        self.tree = tree
        self.gamma = gamma

    def committee(self, epoch: int) -> Committee:
        committee = self.gamma.fixed(epoch)
        if committee is None:
            raise ValueError("Finality-gated benchmark provider must answer arbitrary epoch queries")
        return committee

    def of_source(self, block: Digest) -> Committee:
        return self.committee(self.tree.src(block))

    def of_target(self, block: Digest) -> Committee:
        return self.committee(self.tree.tgt(block))


class FinalityGatedAggregator(Aggregator):
    def valid_qc(self, qc: QC) -> bool:
        tree = self._tree
        assert isinstance(tree, FinalityGatedTree)
        if qc.digest in tree.virtual:
            return qc.view == 0 and not qc.signers
        return super().valid_qc(qc)


def safe_proposal(inst: Instance, digest: Digest) -> bool:
    return (fhs.safe_proposal(inst, digest) and inst.tree.tags_valid(digest)
            and inst.tree.src(digest) == inst.epoch)


class FinalityGatedRouter:
    """One installed epoch at a time; a proof, never a Torch event, switches it."""

    def __init__(self, me: int, tree: FinalityGatedTree, committees: FinalityGatedCommittees, payload: Payload) -> None:
        self.me, self.tree, self.committees, self.payload = me, tree, committees, payload
        self.epoch = 0
        self.instance = self._instance(0, tree.root_qc())
        self._last: Digest | None = None
        self.proofs: dict[int, EpochChange] = {}

    def _instance(self, epoch: int, qc: QC) -> Instance:
        def payload(now: float, tree: Tree, parent: Digest, tags: Tags) -> int:
            assert isinstance(tree, FinalityGatedTree)
            if tree.execution_height(parent) == (epoch + 1) * tree.length:
                return 0
            return self.payload(now, tree, parent, tags)
        return Instance(me=self.me, epoch=epoch, tree=self.tree,
                        leader=self.committees.committee(epoch).leader,
                        safe_proposal=safe_proposal, try_finalise=lambda inst, d: None,
                        payload=payload, high_qc=qc, cur_view=1)

    def _forward(self, outputs: Sequence[fhs.Output]) -> list[Output]:
        member = self.me in self.committees.committee(self.epoch)
        return [o for o in outputs if member or not isinstance(o, Send | Broadcast)]

    def start(self, now: float) -> list[Output]:
        return [Activated(0), EnteredView(0, 1, False),
                *self.route(now, self.tree.root_qc())]

    def route(self, now: float, ev: Event) -> list[Output]:
        qc = qc_of_event(self.tree, ev)
        if self.tree.src(qc.digest) != self.epoch:
            return []
        inst = self.instance
        # Retain the QC even if a simulated failed collector withholds its proof.
        out = self._forward(inst.on_event(now, Update(qc)))
        child = qc.digest
        parent = self.tree.parent(child)
        if (parent is not None and parent not in self.tree.virtual
                and parent != self.tree.root and self.tree.src(parent) == self.epoch
                and self.tree.qc_link(parent, child)):
            boundary = parent
            while self.tree.is_drain(boundary):
                previous = self.tree.parent(boundary)
                assert previous is not None
                boundary = previous
            if self.tree.is_boundary(boundary):
                chain: list[Block] = []
                at = child
                while True:
                    chain.append(self.tree.block(at))
                    if at == boundary:
                        break
                    previous = self.tree.parent(at)
                    assert previous is not None
                    at = previous
                proof = EpochChange(self.epoch, boundary, tuple(reversed(chain)), qc, inst.cur_view)
                out += self.finalise(boundary, qc.view)
                out += self._forward([Broadcast(proof)])
                return out
            out += self.finalise(parent, qc.view)
        out += self._forward(inst.on_event(now, ev))
        return out

    def finalise(self, digest: Digest, by_view: int) -> list[Output]:
        if self._last is None or self.tree.height(digest) > self.tree.height(self._last):
            if self._last is not None and self.tree.ancestor_at(digest, self.tree.height(self._last)) != self._last:
                raise ValueError("boundary-finalisation proof conflicts with finalized history")
            self._last = digest
            self.instance.last_finalised = digest
            return [Finalised(self.epoch, digest, by_view)]
        return []

    def install(self, now: float, proof: EpochChange) -> list[Output]:
        old = self.epoch
        out = self.finalise(proof.boundary, proof.qc.view)
        # Keep this hash-domain tag stable; it is not a protocol-facing term.
        domain = digest_of(EPOCH_START_HASH_NAMESPACE, self.tree.root, old + 1,
                           self.committees.committee(old + 1).members)
        root = self.tree.epoch_start_block(proof.boundary, old + 1, domain)
        self.tree.install_root(root, proof.qc)
        self.proofs[old] = proof
        self.epoch += 1
        qc = QC(root.digest, 0, frozenset())
        self.instance = self._instance(self.epoch, qc)
        out += [EpochInstalled(root, proof), Completed(old), Activated(self.epoch),
                EnteredView(self.epoch, 1, False)]
        return [*out, *self.route(now, qc)]

    def timeout(self, epoch: int, view: int) -> list[Output]:
        return self._forward(self.instance.on_timeout(view)) if epoch == self.epoch else []

    def committee(self, epoch: int) -> Committee | None:
        return self.committees.committee(epoch) if 0 <= epoch <= self.epoch else None

    def actives(self) -> tuple[Instance, ...]:
        return (self.instance,)

    @property
    def last_finalised(self) -> Digest | None:
        return self._last


class FinalityGatedNode(Node):
    def __init__(self, me: int, tree: FinalityGatedTree, committees: FinalityGatedCommittees, router: FinalityGatedRouter) -> None:
        super().__init__(me, tree, committees, router)
        self.aggregator = FinalityGatedAggregator(me, tree, committees)
        self._future: list[EpochChange] = []

    def _deliver(self, now: float, msg: Message) -> list[Output]:
        if not isinstance(msg, EpochChange):
            return super()._deliver(now, msg)
        router, tree = self.router, self.tree
        assert isinstance(router, FinalityGatedRouter) and isinstance(tree, FinalityGatedTree)
        if msg.epoch < router.epoch:
            return []
        if msg.epoch > router.epoch:
            if msg not in self._future:
                self._future.append(msg)
            return []
        if len(msg.chain) < 2 or msg.chain[0].digest != msg.boundary or msg.chain[-1].digest != msg.qc.digest:
            return [Dropped(msg, "malformed boundary-finalisation proof")]
        # Headers carry their normal old-epoch justifications. Missing ancestry is parked,
        # exactly like ordinary proposals; receiving a proof does not manufacture votes.
        for block in msg.chain:
            if block.justif is None:
                return [Dropped(msg, "unjustified proof header")]
            missing = tree.lacking(referenced(block.justif))
            if missing:
                return [self._park(msg, missing[0])]
            if not self.aggregator.valid_justif(block.justif):
                return [Dropped(msg, "invalid proof justification")]
            if block.view != block.justif.view + 1 or block.view <= tree.qc_of(block.justif).view:
                return [Dropped(msg, "invalid proof header view")]
            parent = tree.qc_of(block.justif).digest
            if block.proposer != self.committees.of_target(parent).leader(block.view):  # type: ignore[union-attr]
                return [Dropped(msg, "incorrect proof proposer")]
            tree.add(block)
            if not tree.tags_valid(block.digest) or tree.src(block.digest) != msg.epoch:
                return [Dropped(msg, "invalid proof epoch or payload policy")]
        if not tree.is_boundary(msg.boundary) or not self.aggregator.valid_qc(msg.qc):
            return [Dropped(msg, "uncertified epoch boundary")]
        if any(tree.parent(b.digest) != a.digest for a, b in zip(msg.chain, msg.chain[1:])):
            return [Dropped(msg, "disconnected proof chain")]
        final_parent = tree.parent(msg.qc.digest)
        if final_parent is None or not tree.qc_link(final_parent, msg.qc.digest):
            return [Dropped(msg, "no consecutive finality witness")]
        out = router.install(now, msg)
        root = tree.roots[router.epoch]
        for parked in self._parked.pop(root, ()):
            out += self._deliver(now, parked)
        future, self._future = self._future, []
        for proof in future:
            out += self._deliver(now, proof)
        return out


def finality_gated_node(me: int, rules: Rules, gamma: Gamma, *, payload: Payload) -> FinalityGatedNode:
    tree = FinalityGatedTree(GENESIS, rules)
    committees = FinalityGatedCommittees(tree, gamma)
    return FinalityGatedNode(me, tree, committees, FinalityGatedRouter(me, tree, committees, payload))
