"""Definition 1 on every block of Figure 1."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.fig1 import M, RUN_A, RUN_B, RUN_C, RUNS, Built, Row
from torchsim.chain import GENESIS, Tags, Tree, snapshot_height
from torchsim.rules import INFINITY, Rules
from torchsim.types import QC, Block

CASES = [pytest.param(run, row, id=f"{run}:{row.name}") for run, rows in RUNS.items() for row in rows]


@pytest.mark.parametrize(("run", "row"), CASES)
def test_figure_1_tags(run: str, row: Row) -> None:
    built = Built(RUNS[run])
    tree, digest = built.tree, built.digest[row.name]
    parent = built.digest[row.on]

    assert tree.parent(digest) == parent
    assert tree.height(digest) == row.height
    assert tree.src(digest) == row.src
    assert tree.derive_tags(parent, row.view) == Tags(src=row.src, tgt=row.tgt, estart=row.estart)
    assert tree.tags_valid(digest)


@pytest.mark.parametrize(
    ("run", "attempts"),
    [
        ("a", {"B13"}),
        # B15 is the certified attempt; the delayed proposals of views 26 to 32 "can be
        # transition attempts, but none gathers a quorum" (Appendix A.3).
        ("b", {"B15", "D13", "D13'", "D14", "D14'"}),
        ("c", {"B13", "B14"}),
    ],
)
def test_figure_1_attempts(run: str, attempts: set[str]) -> None:
    built = Built(RUNS[run])
    assert {r.name for r in RUNS[run] if built.tree.is_attempt(built.digest[r.name])} == attempts


@pytest.mark.parametrize(
    ("run", "attempt", "snapshot"),
    [
        ("a", "B13", "B12"),
        ("b", "B15", "B12"),
        ("b", "D13", "B12"),
        ("b", "D13'", "B12'"),  # the rival branch has its own snapshot candidate
        ("c", "B13", "B12"),
        ("c", "B14", "B12"),  # both attempts of the retry extend the same snapshot
    ],
)
def test_figure_1_snapshot(run: str, attempt: str, snapshot: str) -> None:
    built = Built(RUNS[run])
    tree, digest = built.tree, built.digest[attempt]
    height = snapshot_height(tree.estart(digest), M)
    assert height == 12
    assert tree.ancestor_at(digest, height) == built.digest[snapshot]


def _before(rows: tuple[Row, ...], name: str) -> tuple[tuple[Row, ...], Row]:
    """The rows before `name`, and the row itself."""
    index = next(i for i, r in enumerate(rows) if r.name == name)
    return rows[:index], rows[index]


@pytest.mark.parametrize(
    ("rows", "name", "tgt", "estart"),
    [
        pytest.param(RUN_A, "B13", 2, 10, id="churn where rule (3) gives an attempt"),
        pytest.param(RUN_A, "B12", 3, 10, id="attempt below the minimum length"),
        pytest.param(RUN_C, "B13'", 3, 10, id="attempt across a view gap"),
        pytest.param(RUN_B, "B13", 3, 10, id="attempt on an AggQC"),
        pytest.param(RUN_A, "B13", 4, 10, id="skipped epoch"),
        pytest.param(RUN_A, "B14", 3, 10, id="first block keeps the old start"),
        pytest.param(RUN_A, "B11", 2, 11, id="start moved within an epoch"),
    ],
)
def test_wrong_claims_are_invalid(rows: tuple[Row, ...], name: str, tgt: int, estart: int) -> None:
    before, row = _before(rows, name)
    assert (row.tgt, row.estart) != (tgt, estart)

    built = Built(before)
    assert built.tree.tags_valid(built.admit(row))

    built = Built(before)
    assert not built.tree.tags_valid(built.admit(replace(row, tgt=tgt, estart=estart)))


def _chain(tree: Tree, length: int) -> list[Tags]:
    """Extend the root by `length` blocks at consecutive views, with the tags the tree
    derives, and return their tags."""
    parent, tags = tree.root, []
    for _ in range(length):
        view = tree.view(parent) + 1
        t = tree.derive_tags(parent, view)
        qc = QC(parent, tree.view(parent), frozenset())
        parent = tree.add(Block(view, 0, qc, 0, t.tgt, t.estart))
        tags.append(t)
    return tags


def test_epochs_from_genesis_have_exactly_m_blocks_on_the_happy_path() -> None:
    tags = _chain(Tree(GENESIS, Rules(minlen=3)), 8)
    # Heights 1 to 8. Epoch 0 is genesis, B1 and the attempt B2; epoch 1 is B3 to B5; ...
    assert tags == [
        Tags(src=0, tgt=0, estart=0),
        Tags(src=0, tgt=1, estart=0),
        Tags(src=1, tgt=1, estart=3),
        Tags(src=1, tgt=1, estart=3),
        Tags(src=1, tgt=2, estart=3),
        Tags(src=2, tgt=2, estart=6),
        Tags(src=2, tgt=2, estart=6),
        Tags(src=2, tgt=3, estart=6),
    ]


def test_infinite_minimum_length_never_attempts() -> None:
    tags = _chain(Tree(GENESIS, Rules(minlen=INFINITY)), 50)
    assert set(tags) == {Tags(src=0, tgt=0, estart=0)}
