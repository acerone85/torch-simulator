"""The timer policy.

An instance catches up on certificates by itself (the common handler of Algorithm 1). The
pacemaker only says how long the timer of a view runs. A validator has one pacemaker, which
keeps separate state for each of its instances.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol

from torchsim.fhs import EnteredView


@dataclass(frozen=True, slots=True)
class ArmTimer:
    """A directive for the timed driver: fire Timeout(epoch, view) after `after` units."""

    epoch: int
    view: int
    after: float


class Pacemaker(Protocol):
    def duration(self, entered: EnteredView) -> float:
        """The duration of the timer of the view just entered."""
        ...


class BackoffPacemaker:
    """The timer of a view runs for tau * beta^k, at most `cap`, where k counts the
    consecutive views the instance has left by timeout. k returns to 0 when the instance
    enters a view on a certificate for the preceding view."""

    def __init__(self, tau: float, beta: float = 2.0, cap: float = math.inf) -> None:
        self.tau = tau
        self.beta = beta
        self.cap = cap
        self._timeouts: dict[int, int] = {}  # k, by epoch

    def duration(self, entered: EnteredView) -> float:
        k = self._timeouts.get(entered.epoch, 0) + 1 if entered.timeout else 0
        self._timeouts[entered.epoch] = k
        return min(self.tau * self.beta**k, self.cap)
