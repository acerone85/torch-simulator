"""Quorum-gated view synchroniser (Intent / View-Certificate rules).

Each committee runs its own synchroniser alongside its FHS instance:
- R1 (intent timer): a member holding view v for tau (or `slow` after voting for a
  transition attempt) sends Intent(e, v + 1) to every member of C_e.
- R2/R3 (timeout gate & catch-up): a member calls the instance's timeout step only when
  it holds intents for >= w from a quorum (2f + 1) of C_e with w > curView[e], stepping
  up to w.
- R4 (amplification): upon seeing f + 1 intents for >= w above both curView[e] and its
  own last sent intent, a member immediately echoes Intent(e, w) to C_e.
- R6 (pre-activation buffering): intents arriving before I[e] activates are buffered and
  applied as soon as the instance starts.

The synchroniser wraps a Process (an honest Node or a fault wrapper around one) and does
no I/O, so the same engine and deterministic network drive it.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Protocol

from torchsim.fhs import EnteredView
from torchsim.node import Deliver, Input, Node, Output, Timeout
from torchsim.pacemaker import ArmTimer
from torchsim.torch import Activated, Completed
from torchsim.types import Intent, Send, ValidatorId, Vote


class Process(Protocol):
    """What the timed engine drives: a node, or a wrapper around one."""

    @property
    def me(self) -> ValidatorId: ...

    def handle(self, now: float, inp: Input) -> list[Output]: ...


class IntentSynchroniser:
    """Quorum-gated intent synchroniser wrapping a node process."""

    def __init__(
        self,
        inner: Process,
        node: Node,
        *,
        tau: float,
        slow: float,
        beta: float = 2.0,
        cap: float = math.inf,
    ) -> None:
        self._inner = inner
        self.node = node
        self.me = inner.me
        self.tau = tau
        self.slow = slow
        self.beta = beta
        self.cap = cap

        self._cur_view: dict[int, int] = {}
        self._completed: set[int] = set()
        self._backoff: dict[int, int] = {}
        self._sent_intent: dict[int, int] = {}
        self._intents: dict[int, dict[ValidatorId, int]] = {}
        self._attempt_at: dict[tuple[int, int], float] = {}

    def handle(self, now: float, inp: Input) -> list[Output]:
        match inp:
            case Timeout(epoch, view):
                return self._on_timer(now, epoch, view)
            case Deliver(Intent(epoch, view, sender)):
                return self._on_intent(now, epoch, view, sender)
            case _:
                raw = self._inner.handle(now, inp)
                return self._observe(now, raw, arm=True)

    def _on_timer(self, now: float, epoch: int, view: int) -> list[Output]:
        if self._cur_view.get(epoch) != view:
            return []
        committee = self.node.router.committee(epoch)
        if committee is None or self.me not in committee:
            return []
        # R1: after voting for a transition attempt, hold the view for `slow`.
        voted_at = self._attempt_at.get((epoch, view))
        if voted_at is not None:
            deadline = voted_at + self.slow
            if now < deadline - 1e-12:
                return [ArmTimer(epoch, view, deadline - now)]
        target = view + 1
        if target <= self._sent_intent.get(epoch, 0):
            return []
        self._sent_intent[epoch] = target
        return [Send(to, Intent(epoch, target, self.me)) for to in committee.members]

    def _on_intent(self, now: float, epoch: int, view: int, sender: ValidatorId) -> list[Output]:
        if epoch in self._completed:
            return []
        bucket = self._intents.setdefault(epoch, {})
        if view <= bucket.get(sender, 0):
            return []
        bucket[sender] = view
        cur = self._cur_view.get(epoch)
        if cur is None or view <= cur:
            return []
        return self._check_intents(now, epoch)

    def _observe(self, now: float, raw: Sequence[Output], *, arm: bool) -> list[Output]:
        out: list[Output] = list(raw)
        entered_views: dict[int, int] = {}
        newly_active: list[int] = []
        for item in raw:
            match item:
                case Activated(epoch):
                    newly_active.append(epoch)
                case Completed(epoch):
                    self._complete(epoch)
                    entered_views.pop(epoch, None)
                case EnteredView(epoch, view, timeout):
                    if epoch not in self._completed:
                        if epoch not in self._cur_view:
                            newly_active.append(epoch)
                        self._cur_view[epoch] = view
                        if timeout:
                            self._backoff[epoch] = self._backoff.get(epoch, 0) + 1
                        else:
                            self._backoff[epoch] = 0
                        entered_views[epoch] = view
                case Send(_, Vote(view=view, digest=digest)):
                    # A valid proposal arrived and was voted on: reset backoff for its epoch.
                    epoch = self.node.tree.src(digest)
                    if epoch not in self._completed:
                        self._backoff[epoch] = 0
                        if self.node.tree.is_attempt(digest):
                            self._attempt_at.setdefault((epoch, view), now)
                case _:
                    pass

        if arm:
            for epoch, view in entered_views.items():
                if epoch not in self._completed and self._cur_view.get(epoch) == view:
                    self._arm(epoch, view, out)

        # R6: apply any intents buffered before the instance became active.
        if newly_active:
            seen: set[int] = set()
            for epoch in newly_active:
                if epoch not in seen and epoch not in self._completed:
                    seen.add(epoch)
                    out += self._check_intents(now, epoch)

        return out

    def _check_intents(self, now: float, epoch: int) -> list[Output]:
        cur = self._cur_view.get(epoch)
        if cur is None or epoch in self._completed:
            return []
        committee = self.node.router.committee(epoch)
        if committee is None:
            return []
        bucket = self._intents.get(epoch)
        if not bucket or len(bucket) < committee.f + 1:
            return []
        views = sorted((v for s, v in bucket.items() if s in committee), reverse=True)
        out: list[Output] = []

        # R4 (Bracha echo): f + 1 intents for >= echo_v pulls the rest of C_e along.
        if self.me in committee and len(views) >= committee.f + 1:
            echo_v = views[committee.f]
            if echo_v > self._sent_intent.get(epoch, 0) and echo_v > cur:
                self._sent_intent[epoch] = echo_v
                out += [Send(to, Intent(epoch, echo_v, self.me)) for to in committee.members]

        # R2/R3 (quorum gate): 2f + 1 intents for >= quorum_v unlocks timeout steps up to quorum_v.
        if len(views) >= committee.quorum:
            quorum_v = views[committee.quorum - 1]
            start_cur = cur
            while (now_cur := self._cur_view.get(epoch)) is not None and now_cur < quorum_v:
                step_out = self._inner.handle(now, Timeout(epoch, now_cur))
                if not step_out:
                    break
                out += self._observe(now, step_out, arm=False)
            final_v = self._cur_view.get(epoch)
            if final_v is not None and final_v > start_cur and epoch not in self._completed:
                self._arm(epoch, final_v, out)

        return out

    def _arm(self, epoch: int, view: int, out: list[Output]) -> None:
        committee = self.node.router.committee(epoch)
        if committee is None or self.me not in committee:
            return
        if (epoch, view) in self._attempt_at:
            delay = self.slow
        else:
            k = self._backoff.get(epoch, 0)
            delay = min(self.tau * self.beta**k, self.cap)
        out.append(ArmTimer(epoch, view, delay))

    def _complete(self, epoch: int) -> None:
        self._completed.add(epoch)
        self._cur_view.pop(epoch, None)
        self._backoff.pop(epoch, None)
        self._sent_intent.pop(epoch, None)
        self._intents.pop(epoch, None)
        stale = [key for key in self._attempt_at if key[0] == epoch]
        for key in stale:
            del self._attempt_at[key]
