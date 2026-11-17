"""Committees, leader schedules and where the committee function is defined."""

from __future__ import annotations

import pytest

from tests.fig1 import ANCHOR_NAME, RUN_A, RUN_B, Built
from torchsim.chain import GENESIS, Tree
from torchsim.gamma import Committee, Committees, Gamma, PoolGamma
from torchsim.rules import Rules
from torchsim.types import QC, Block, Digest

OLD = Committee((0, 1, 2, 3))
NEW = Committee((4, 5, 6, 7))


def test_a_committee_has_3f_plus_1_sorted_members() -> None:
    c = Committee(tuple(range(7)))
    assert (c.n, c.f, c.quorum) == (7, 2, 5)
    with pytest.raises(ValueError):
        Committee((0, 1, 2))
    with pytest.raises(ValueError):
        Committee((1, 0, 2, 3))
    with pytest.raises(ValueError):
        Committee((0, 0, 1, 2))


def test_leaders_rotate_from_view_1() -> None:
    assert [NEW.leader(v) for v in (1, 2, 3, 4, 5, 24)] == [4, 5, 6, 7, 4, 7]
    assert 4 in NEW and 3 not in NEW


class Recording(Gamma):
    """Names the snapshot block each committee is read from."""

    def __init__(self) -> None:
        self.read: list[tuple[int, Digest]] = []

    def fixed(self, epoch: int) -> Committee | None:
        return OLD

    def derive(self, tree: Tree, snapshot: Digest, epoch: int) -> Committee:
        self.read.append((epoch, snapshot))
        return NEW


def _chain(tree: Tree, length: int) -> list[Digest]:
    """The root and `length` blocks above it at consecutive views."""
    chain = [tree.root]
    for _ in range(length):
        parent = chain[-1]
        view = tree.view(parent) + 1
        tags = tree.derive_tags(parent, view)
        qc = QC(parent, tree.view(parent), frozenset())
        chain.append(tree.add(Block(view, 0, qc, 0, tags.tgt, tags.estart)))
    return chain


def test_the_committee_of_an_epoch_is_defined_from_the_snapshot_of_the_one_before() -> None:
    # M = 3 from genesis: epoch 0 is heights 0 to 2, epoch 1 is 3 to 5, epoch 2 is 6 to 8.
    # The snapshot blocks are at heights 1, 4 and 7.
    tree = Tree(GENESIS, Rules(minlen=3))
    b = _chain(tree, 8)
    gamma = Recording()

    assert gamma.committee(tree, b[0], 1) is None
    assert gamma.committee(tree, b[1], 1) == NEW
    assert gamma.committee(tree, b[2], 2) is None  # epoch 1 has not started
    assert gamma.committee(tree, b[3], 2) is None  # nor has its snapshot been proposed
    assert gamma.committee(tree, b[4], 2) == NEW
    assert gamma.read == [(1, b[1]), (2, b[4])]

    # The value does not change as the chain grows, and an earlier epoch can be read from a
    # later block.
    gamma.read.clear()
    assert gamma.committee(tree, b[8], 1) == NEW
    assert gamma.committee(tree, b[8], 2) == NEW
    assert gamma.read == [(1, b[1]), (2, b[4])]

    # The genesis block fixes the committee of epoch 0.
    assert gamma.committee(tree, b[8], 0) == OLD
    assert gamma.committee(tree, b[0], 0) == OLD


def test_the_anchor_fixes_the_committee_of_its_target_epoch() -> None:
    built = Built(RUN_A)
    tree, d = built.tree, built.digest
    gamma = Recording()

    # Epoch 2's committee is read from the snapshot of epoch 1, which is below the anchor.
    assert gamma.committee(tree, d[ANCHOR_NAME], 2) == OLD
    assert gamma.committee(tree, d["B16"], 2) == OLD
    assert gamma.read == []

    assert gamma.committee(tree, d["B11"], 3) is None
    assert gamma.committee(tree, d["B12"], 3) == NEW
    assert gamma.committee(tree, d["B16"], 3) == NEW
    assert gamma.read == [(3, d["B12"]), (3, d["B12"])]


def test_each_branch_reads_its_own_snapshot() -> None:
    built = Built(RUN_B)
    tree, d = built.tree, built.digest
    gamma = Recording()
    gamma.committee(tree, d["D13"], 3)
    gamma.committee(tree, d["D13'"], 3)
    gamma.committee(tree, d["B18"], 3)
    assert gamma.read == [(3, d["B12"]), (3, d["B12'"]), (3, d["B12"])]


def test_source_and_target_committees_of_a_block() -> None:
    built = Built(RUN_A)
    d = built.digest
    committees = Committees(built.tree, PoolGamma((OLD, NEW)))  # even epochs OLD, odd NEW
    assert committees.of_source(d["B13"]) == OLD
    assert committees.of_target(d["B13"]) == NEW  # the attempt names the incoming committee
    assert committees.of_source(d["B14"]) == NEW
    assert committees.of_target(d["B12"]) == OLD
