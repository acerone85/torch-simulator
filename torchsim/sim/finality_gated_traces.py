"""Finality-gated trace adapter: execution ancestry excludes the empty proof suffix.

Views in block rows are epoch-local. Cross-epoch view-difference metrics are absent.
The legacy empty_final_blocks field counts certified drain headers in the accepted
proof, because those headers consumed proposal opportunities but no execution height.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from torchsim.chain import GENESIS
from torchsim.finality_gated import FinalityGatedCommittees, FinalityGatedTree
from torchsim.gamma import Gamma
from torchsim.node import Input, Output
from torchsim.rules import Rules
from torchsim.sim.traces import BlockTraceRow, HandoffRow, TraceCollector, _first_and_all
from torchsim.types import Digest, EpochChange, EpochInstalled


class FinalityGatedTraceCollector(TraceCollector):
    def __init__(self, rules: Rules, gamma: Gamma) -> None:
        super().__init__(GENESIS, rules)
        self._committees = FinalityGatedCommittees(self._tree, gamma)
        self.proofs: dict[int, EpochChange] = {}

    @property
    def tree(self) -> FinalityGatedTree:
        assert isinstance(self._tree, FinalityGatedTree)
        return self._tree

    def step(self, now: float, node: int, inp: Input, outputs: Sequence[Output]) -> None:
        for output in outputs:
            if isinstance(output, EpochInstalled):
                self.proofs.setdefault(output.proof.epoch, output.proof)
        super().step(now, node, inp, outputs)

    def _final_chain(self) -> set[Digest]:
        chain: set[Digest] = set()
        at = self._highest_final
        while at is not None:
            if at in self._records:
                chain.add(at)
            at = self._tree.parent(at)
        return chain

    def block_rows(self) -> list[BlockTraceRow]:
        tree = self._tree
        assert isinstance(tree, FinalityGatedTree)
        rows: list[BlockTraceRow] = []
        for row in super().block_rows():
            parent = tree.parent(row.digest)
            if tree.is_boundary(row.digest):
                kind = "snapshot"
            elif tree.is_drain(row.digest):
                kind = "drain"
            elif parent in tree.virtual or parent == tree.root:
                kind = "first"
            else:
                kind = "ordinary"
            rows.append(replace(row, kind=kind, above_snapshot=kind == "drain"))
        return rows

    def handoff_rows(self) -> list[HandoffRow]:
        blocks = self.block_rows()
        by_digest = {b.digest: b for b in blocks}
        rows: list[HandoffRow] = []
        committees = self._committees
        assert isinstance(committees, FinalityGatedCommittees)
        for epoch, proof in sorted(self.proofs.items()):
            boundary = by_digest[proof.boundary]
            firsts = [b for b in blocks if b.src == epoch + 1 and b.kind == "first"]
            first = next((b for b in firsts if b.on_final_chain), firsts[0] if firsts else None)
            incoming, outgoing = committees.committee(epoch + 1), committees.committee(epoch)
            act_first, act_all = _first_and_all(self._activated.get(epoch + 1, {}), incoming.members)
            comp_first, comp_all = _first_and_all(self._completed.get(epoch, {}), outgoing.members)
            accepted = {b.digest for b in proof.chain}
            rows.append(HandoffRow(
                epoch=epoch, estart=boundary.estart, snapshot_height=boundary.height,
                snapshot_view=boundary.view, snapshot_proposed_at=boundary.proposed_at,
                snapshot_final_at=boundary.final_at, snapshot_final_view=boundary.final_view,
                attempts_proposed=0, certified_attempt_view=None, certified_attempt_height=None,
                certified_attempt_final_at=None, certified_attempt_final_view=None,
                surviving_stretch_blocks=0,
                orphaned_stretch_blocks=sum(b.src == epoch and b.kind == "drain" and b.digest not in accepted for b in blocks),
                empty_final_blocks=len(proof.chain) - 1, handoff_finalised_payload=0,
                first_new_view=None, first_new_proposed_at=first.proposed_at if first else None,
                first_new_final_at=first.final_at if first else None, first_new_final_view=None,
                activation_first_at=act_first, activation_all_at=act_all,
                completion_first_at=comp_first, completion_all_at=comp_all,
                rotation_latency_views=None,
                rotation_latency_time=act_first - boundary.proposed_at if act_first is not None else None,
            ))
        return rows
