"""The protocol parameters. Every rule function reads them from one `Rules` value."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

# A minimum epoch length no chain reaches: no block is ever a transition attempt.
INFINITY: Final = math.inf


@dataclass(frozen=True, slots=True)
class Rules:
    """`minlen` is the paper's M. `payload_above_snapshot` is true in Torch; when false, the
    blocks of an epoch above its snapshot carry no payload (the finality-gated baseline)."""

    minlen: float
    payload_above_snapshot: bool = True

    def __post_init__(self) -> None:
        if self.minlen < 3:
            raise ValueError("the paper requires M >= 3")
        if self.minlen != INFINITY and self.minlen != int(self.minlen):
            raise ValueError("M is an integer, or INFINITY")
