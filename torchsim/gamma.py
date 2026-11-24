"""Committees, leader schedules and the committee-derivation function (Definition 2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from torchsim.chain import Tree, derivation_snapshot_height
from torchsim.types import Digest, ValidatorId


@dataclass(frozen=True, slots=True)
class Committee:
    """A committee of n = 3f + 1 validators with its leader schedule.

    By default the schedule is round-robin over the sorted members:
    Leader(v) = C[(v - 1) mod n]. Optional `leader_schedule` and `leader_offset` support
    custom periodic leader rotations (used in ablation replays).
    """

    members: tuple[ValidatorId, ...]
    leader_schedule: tuple[ValidatorId, ...] | None = None
    leader_offset: int = 0
    _set: frozenset[ValidatorId] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.members))) != self.members:
            raise ValueError("members must be sorted and distinct")
        if len(self.members) % 3 != 1:
            raise ValueError("a committee has n = 3f + 1 members")
        member_set = frozenset(self.members)
        if self.leader_schedule is not None:
            if not self.leader_schedule:
                raise ValueError("leader_schedule must be non-empty")
            if any(v not in member_set for v in self.leader_schedule):
                raise ValueError("every entry of leader_schedule must be in members")
        object.__setattr__(self, "_set", member_set)

    @property
    def n(self) -> int:
        return len(self.members)

    @property
    def f(self) -> int:
        return (self.n - 1) // 3

    @property
    def quorum(self) -> int:
        return 2 * self.f + 1

    def leader(self, view: int) -> ValidatorId:
        sched = self.members if self.leader_schedule is None else self.leader_schedule
        return sched[(view - 1 - self.leader_offset) % len(sched)]

    def __contains__(self, validator: ValidatorId) -> bool:
        return validator in self._set


class Gamma(ABC):
    """Definition 2. The committee of epoch e on a chain is read from the snapshot block of
    epoch e - 1, and is defined once the chain contains that block."""

    @abstractmethod
    def fixed(self, epoch: int) -> Committee | None:
        """The committee of an epoch whose snapshot is not above the anchor. The anchor fixes
        it, as the genesis block fixes the committee of epoch 0."""

    @abstractmethod
    def derive(self, tree: Tree, snapshot: Digest, epoch: int) -> Committee:
        """The committee of `epoch`, read from the snapshot block of the preceding epoch."""

    def committee(self, tree: Tree, block: Digest, epoch: int) -> Committee | None:
        """Gamma(rho, e) for the chain rho that ends at `block`. None where undefined."""
        # Walk down to the last block of epoch e - 1 on this chain.
        at: Digest | None = block
        while at is not None and tree.src(at) > epoch - 1:
            at = tree.ancestor_at(at, tree.estart(at) - 1)
        if at is None:
            return self.fixed(epoch)
        if tree.src(at) < epoch - 1:
            return None
        height = derivation_snapshot_height(tree.estart(at), tree.rules)
        if height > tree.height(at):
            return None
        snapshot = tree.ancestor_at(at, height)
        if snapshot is None:
            return self.fixed(epoch)
        return self.derive(tree, snapshot, epoch)


class PoolGamma(Gamma):
    """Gamma(rho, e) = pools[e mod k]. With two disjoint pools every boundary replaces the
    whole committee; with one pool the committee never changes."""

    def __init__(self, pools: tuple[Committee, ...]) -> None:
        self.pools = pools

    def fixed(self, epoch: int) -> Committee | None:
        return self.pools[epoch % len(self.pools)]

    def derive(self, tree: Tree, snapshot: Digest, epoch: int) -> Committee:
        return self.pools[epoch % len(self.pools)]


class TableGamma(Gamma):
    """Gamma as a table, for the replays. The committee of an epoch is looked up by the view
    of the snapshot block it is read from, so two branches of a fork may name different
    committees for the same epoch."""

    def __init__(self, fixed: dict[int, Committee], table: dict[tuple[int, int], Committee]) -> None:
        self._fixed = fixed
        self._table = table  # by (epoch, view of the snapshot block of the preceding epoch)

    def fixed(self, epoch: int) -> Committee | None:
        return self._fixed.get(epoch)

    def derive(self, tree: Tree, snapshot: Digest, epoch: int) -> Committee:
        return self._table[epoch, tree.view(snapshot)]


class Committees:
    """The committees one node reads from its own tree."""

    def __init__(self, tree: Tree, gamma: Gamma) -> None:
        self._tree = tree
        self._gamma = gamma
        self._source: dict[Digest, Committee] = {}
        self._target: dict[Digest, Committee] = {}

    def of_source(self, block: Digest) -> Committee | None:
        """C_src(B), on B's branch: the committee that proposes and votes for B."""
        found = self._source.get(block)
        if found is None:
            found = self._gamma.committee(self._tree, block, self._tree.src(block))
            if found is not None:
                self._source[block] = found
        return found

    def of_target(self, block: Digest) -> Committee | None:
        """C_tgt(B), on B's branch: the committee of any block that extends B."""
        found = self._target.get(block)
        if found is None:
            found = self._gamma.committee(self._tree, block, self._tree.tgt(block))
            if found is not None:
                self._target[block] = found
        return found
