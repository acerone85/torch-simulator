"""Adversarial network scheduler with GST, rule-based hold/delay, and Invariant 5 (design §§5, 9).

`ScheduledNetwork` subclasses `Network` and implements `Observer`. Passing the same instance
as both `network` and an element of `observers` to `Engine` keeps its clock synchronised with
`Engine.now` immediately before `Engine._handle` dispatches any output messages, requiring no
changes to `Engine`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from torchsim.node import Input, Output
from torchsim.sim.accounting import MessageAccountant
from torchsim.sim.network import DelayModel, Network
from torchsim.sim.observer import InvariantViolation
from torchsim.types import QC, AggQC, Block, Digest, Message, NewView, Propose, ValidatorId, Vote

type Predicate = Callable[[ValidatorId, ValidatorId, Message, float], bool]


@dataclass(frozen=True, slots=True)
class HoldUntil:
    """Hold a matching message until `until` (clamped at GST when `until >= gst`)."""

    until: float


@dataclass(frozen=True, slots=True)
class ExtraDelay:
    """Add `extra` delay to a matching message before GST (clamped so release never passes GST)."""

    extra: float

    def __post_init__(self) -> None:
        if self.extra < 0.0:
            raise ValueError(f"extra delay must be non-negative, got {self.extra}")


type Action = HoldUntil | ExtraDelay


@dataclass(frozen=True, slots=True)
class ScheduleRule:
    """One adversarial scheduling rule evaluated in order before GST."""

    name: str
    predicate: Predicate
    action: Action


class ScheduledNetwork(Network):
    """Network with pre-GST adversarial rules and post-GST Invariant 5 enforcement.

    Before `gst`, matching rules may hold or delay remote messages (`src != dst`). Messages
    held up to or past `gst` are released at `gst` and delivered at `gst + d`. From `gst`
    onwards, rules no longer apply and Invariant 5 asserts `0.0 <= d <= delta + 1e-12` on
    every send.
    """

    def __init__(
        self,
        delay: DelayModel,
        *,
        delta: float,
        gst: float = 0.0,
        rules: Sequence[ScheduleRule] = (),
        accountant: MessageAccountant | None = None,
    ) -> None:
        super().__init__(delay, accountant=accountant)
        if delta < 0.0:
            raise ValueError(f"delta must be non-negative, got {delta}")
        if gst < 0.0:
            raise ValueError(f"gst must be non-negative, got {gst}")
        self.delta = delta
        self.gst = gst
        self.rules: tuple[ScheduleRule, ...] = tuple(rules)
        self._now: float = 0.0
        self.delayed_count: int = 0
        self.rule_hits: Counter[str] = Counter()

    @property
    def now(self) -> float:
        """Current simulation time observed from the engine."""
        return self._now

    @now.setter
    def now(self, value: float) -> None:
        self._now = value

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        """Observer callback: sync clock before `Engine._handle` dispatches outgoing messages."""
        self._now = now

    def send(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        """Count `msg`, apply pre-GST rules or check post-GST Invariant 5, and return delay."""
        self.sent[type(msg).__name__] += 1
        if self.accountant is not None:
            self.accountant.record(src, dst, msg)

        d = self._delay.sample(src, dst, msg)
        now = self._now

        if now >= self.gst:
            if d < 0.0:
                raise InvariantViolation(f"post-GST delivery delay {d} is negative at t={now}")
            if d > self.delta + 1e-12:
                raise InvariantViolation(
                    f"post-GST delivery delay {d} exceeds delta={self.delta} at t={now}"
                )
            return d

        if src == dst:
            return d

        base_deliver = now + d
        for rule in self.rules:
            if rule.predicate(src, dst, msg, now):
                match rule.action:
                    case HoldUntil(until):
                        if until >= self.gst:
                            deliver_at = self.gst + d
                        else:
                            deliver_at = max(base_deliver, until)
                    case ExtraDelay(extra):
                        deliver_at = min(base_deliver + extra, self.gst + d)
                if deliver_at > base_deliver:
                    self.delayed_count += 1
                    self.rule_hits[rule.name] += 1
                return deliver_at - now

        return d


def _forms_qc_link(block: Block) -> bool:
    """Whether `block` extends its parent consecutively (`parent ->qc block`).

    A `QC`-justified block always satisfies `view(B) == view(parent) + 1`. An `AggQC`-justified
    block satisfies it only if one of the aggregated `NewView`s carried a QC from `view(B) - 1`.
    """
    j = block.justif
    if j is None:
        return False
    if isinstance(j, QC):
        return block.view == j.view + 1
    if isinstance(j, AggQC):
        return any(nv.qc.view == block.view - 1 for nv in j.newviews)
    return False


def alternating_burst_rules(
    burst_start: float,
    burst_end: float,
    *,
    n: int,
    committee_pools: int = 2,
) -> tuple[ScheduleRule, ...]:
    """Build adversarial rules for a sustained finality-lag burst over `[burst_start, burst_end)`.

    During the burst window, proposals that would form a consecutive `qc`-link (`parent ->qc B`)
    are held for all remote recipients until `burst_end`, along with remote votes for such
    blocks and any `NewView` whose carried QC would induce a `qc`-link via an `AggQC`.
    Meanwhile, `AggQC`-justified recovery blocks (whose view skips at least one view above their
    parent) are delivered and voted on normally, allowing the chain to keep producing churn /
    stretch blocks without forming a consecutive two-chain or certifying a transition attempt
    until `burst_end` (GST).

    Works identically across `b0`, `b1`, and `torch` with `gst = burst_end`.
    """
    if burst_end < burst_start:
        raise ValueError(f"burst_end ({burst_end}) must be >= burst_start ({burst_start})")
    if n < 1:
        raise ValueError(f"committee size n must be >= 1, got {n}")
    if committee_pools < 1:
        raise ValueError(f"committee_pools must be >= 1, got {committee_pools}")
    if burst_end == burst_start:
        return ()

    # Digests of proposals seen that form a qc-link (tracked even before burst_start so votes
    # emitted right after burst_start for an in-flight qc-link proposal are also held).
    qc_link_digests: set[Digest] = set()

    def hold_qc_link_propose(src: ValidatorId, dst: ValidatorId, msg: Message, now: float) -> bool:
        if not isinstance(msg, Propose):
            return False
        forms = _forms_qc_link(msg.block)
        if forms:
            qc_link_digests.add(msg.block.digest)
        return src != dst and burst_start <= now < burst_end and forms

    def hold_qc_link_vote(src: ValidatorId, dst: ValidatorId, msg: Message, now: float) -> bool:
        if not isinstance(msg, Vote):
            return False
        return src != dst and burst_start <= now < burst_end and msg.digest in qc_link_digests

    def hold_qc_link_newview(src: ValidatorId, dst: ValidatorId, msg: Message, now: float) -> bool:
        if not isinstance(msg, NewView):
            return False
        return src != dst and burst_start <= now < burst_end and msg.qc.view >= msg.view

    action = HoldUntil(burst_end)
    return (
        ScheduleRule("burst-hold-qc-link-propose", hold_qc_link_propose, action),
        ScheduleRule("burst-hold-qc-link-vote", hold_qc_link_vote, action),
        ScheduleRule("burst-hold-qc-link-newview", hold_qc_link_newview, action),
    )
