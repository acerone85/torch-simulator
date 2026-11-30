"""Behaviours wrapped around an honest node. The failed view among them (design §5).

A failed view is a behaviour of its leader, not of the network: the wrapper discards the
leader's outputs before they are sent, counted, or delivered to the leader itself. The node
code underneath stays honest and unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from torchsim.node import Input, Node, Output
from torchsim.sim.crn import u01
from torchsim.types import EPOCH_FAILURE_HASH_NAMESPACE, Broadcast, EpochChange, NewView, Propose, Send, digest_of

# What a failed view is (design §5 and §10). Under `withhold` the leader's proposal for the
# view is discarded and its NewView still reports its QC: a view lost to delay. Under `mute`
# the NewView is discarded too: a crashed leader, whose exclusive QC leaves with it.
type Form = Literal["withhold", "mute"]

type Fails = Callable[[int], bool]


def failed_views(seed: int, p: float) -> Fails:
    """View v fails if a keyed hash of (seed, v) falls below p. Every node of a run draws
    the same set, and so does every protocol under the same seed."""

    def fails(view: int) -> bool:
        return p > 0.0 and u01(seed, "view", view) < p

    return fails


class FailedLeader:
    """An honest node that loses its leadership of every failed view.

    Only the leader of view v broadcasts a proposal for v, so discarding the node's proposals
    for failed views hits exactly the views it leads. The wrapper learns that the node led v
    from the proposal it discards; a leader that never proposed in v formed no QC in v,
    because forming or receiving one makes it propose, so its NewView hides nothing and is
    left alone.
    """

    def __init__(self, node: Node, fails: Fails, form: Form = "withhold") -> None:
        self.node = node
        self.me = node.me
        self._fails = fails
        self._form = form
        self._led: set[tuple[int, int]] = set()  # failed (epoch, view) this node proposed in

    def handle(self, now: float, inp: Input) -> list[Output]:
        return [out for out in self.node.handle(now, inp) if not self._discard(out)]

    def _failed(self, epoch: int, view: int) -> bool:
        # Finality-gated restarts views each epoch; do not replay the same failed views forever.
        key = digest_of(EPOCH_FAILURE_HASH_NAMESPACE, epoch, view) if self.node.tree.rules.handoff == "finality-gated" else view
        return self._fails(key)

    def _discard(self, output: Output) -> bool:
        match output:
            case Broadcast(Propose(block)) if block.justif is not None and self._failed(self.node.tree.tgt(self.node.tree.qc_of(block.justif).digest), block.view):
                epoch = self.node.tree.tgt(self.node.tree.qc_of(block.justif).digest)
                self._led.add((epoch, block.view))
                return True
            case Broadcast(EpochChange() as proof) if self._failed(proof.epoch, proof.collector_view):
                self._led.add((proof.epoch, proof.collector_view))
                return True
            case Send(_, NewView(view=view, qc=qc)) if self._form == "mute":
                epoch = self.node.tree.tgt(qc.digest)
                return (epoch, view) in self._led
            case _:
                return False
