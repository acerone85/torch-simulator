"""The network of a timed run: link delays and message counts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from torchsim.sim.accounting import MessageAccountant
from torchsim.sim.crn import u01
from torchsim.types import Message, ValidatorId


class DelayModel(Protocol):
    def sample(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        """The one-way delay of `msg` from `src` to `dst`."""
        ...


@dataclass(frozen=True, slots=True)
class ConstantDelay:
    """Every message takes delta."""

    delta: float

    def sample(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        return self.delta


class JitterDelay:
    """Every message takes a delay in (0, delta], drawn from a keyed hash of
    (seed, link, counter): the k-th message on a link has the same delay in every protocol
    under the same seed (common random numbers, design §5)."""

    def __init__(self, delta: float, seed: int) -> None:
        self.delta = delta
        self.seed = seed
        self._count: Counter[tuple[ValidatorId, ValidatorId]] = Counter()

    def sample(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        self._count[src, dst] += 1
        return self.delta * (1.0 - u01(self.seed, "link", src, dst, self._count[src, dst]))


class Network:
    def __init__(self, delay: DelayModel, *, accountant: MessageAccountant | None = None) -> None:
        self._delay = delay
        self.accountant = accountant
        # Messages by type, counted at send. A validator's message to itself is counted.
        self.sent: Counter[str] = Counter()

    def send(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        """Count `msg` and return its delay."""
        self.sent[type(msg).__name__] += 1
        if self.accountant is not None:
            self.accountant.record(src, dst, msg)
        return self._delay.sample(src, dst, msg)
