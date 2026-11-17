"""Transaction arrivals and the payload of a block.

There are no transaction objects. Transaction k is submitted at time k / rate, and every
leader sees every submitted transaction, so the mempool is one FIFO queue: a block takes the
oldest transactions its own chain does not hold. The payload of an orphaned block returns to
the queue by construction, because a block on another branch counts from its own parent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from torchsim.chain import Tags, Tree
from torchsim.types import Digest


@dataclass(frozen=True, slots=True)
class Workload:
    """`rate` is the paper's lambda, in transactions per unit of time; an infinite rate
    saturates every block. `capacity` is c, the transactions a block can carry."""

    rate: float
    capacity: int

    def arrived(self, now: float) -> float:
        """The transactions submitted by `now`."""
        return math.inf if self.rate == math.inf else math.floor(self.rate * now)

    def payload(self, now: float, tree: Tree, parent: Digest, tags: Tags) -> int:
        """min(c, arrived(now) - cum(parent))."""
        return int(min(self.capacity, self.arrived(now) - tree.cum(parent)))
