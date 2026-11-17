"""The network of a timed run: link delays and message counts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Protocol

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


class Network:
    def __init__(self, delay: DelayModel) -> None:
        self._delay = delay
        # Messages by type, counted at send. A validator's message to itself is counted.
        self.sent: Counter[str] = Counter()

    def send(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        """Count `msg` and return its delay."""
        self.sent[type(msg).__name__] += 1
        return self._delay.sample(src, dst, msg)
