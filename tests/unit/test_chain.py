"""The block tree: admission, links, ancestry and the order on QCs."""

from __future__ import annotations

import pytest

from tests.fig1 import ANCHOR, ANCHOR_NAME, N0, N1, N2, RUN_A, RUN_B, RUN_C, Built, Row
from torchsim.chain import UnknownBlock
from torchsim.rules import Rules
from torchsim.types import QC, AggQC, Block, NewView, digest_of


def test_admission_needs_the_blocks_the_justification_refers_to() -> None:
    full = Built(RUN_B)
    b12 = full.tree.block(full.digest["B12"])  # justified by an AggQC citing B11 and B10

    node = Built(RUN_B[:1])  # holds B10 only
    with pytest.raises(UnknownBlock) as raised:
        node.tree.add(b12)
    assert raised.value.missing == (full.digest["B11"],)
    assert b12.digest not in node.tree

    node.tree.add(full.tree.block(full.digest["B11"]))
    assert node.tree.add(b12) == b12.digest


def test_admission_is_idempotent() -> None:
    built = Built(RUN_A)
    size = len(built.tree)
    assert built.tree.add(built.tree.block(built.digest["B12"])) == built.digest["B12"]
    assert len(built.tree) == size


def test_only_the_anchor_lacks_a_justification() -> None:
    built = Built()
    with pytest.raises(ValueError):
        built.tree.add(Block(view=20, proposer=0, justif=None, payload=0, tgt=2, estart=10))


def test_qc_link_needs_the_consecutive_view() -> None:
    built = Built(RUN_C)
    d = built.digest
    assert built.tree.qc_link(d["B12"], d["B13"])  # views 22, 23
    assert not built.tree.qc_link(d["B12"], d["B13'"])  # views 22, 25
    assert not built.tree.qc_link(d["B11"], d["B13"])  # not the parent


def test_ancestor_at() -> None:
    built = Built(RUN_B)
    tree, d = built.tree, built.digest
    assert tree.ancestor_at(d["B18"], 18) == d["B18"]
    assert tree.ancestor_at(d["B18"], 16) == d["B16"]
    assert tree.ancestor_at(d["D17"], 16) == d["B16'"]
    assert tree.ancestor_at(d["B13'"], 11) == d["B11'"]
    assert tree.ancestor_at(d["B18"], 9) == d[ANCHOR_NAME]
    assert tree.ancestor_at(d["B18"], 8) is None  # below the anchor
    assert tree.ancestor_at(d["B12"], 13) is None  # above the block


def test_qc_order_is_source_epoch_then_view() -> None:
    built = Built(RUN_C)
    tree = built.tree
    q13, q13r, q14, q14l = built.qc("B13"), built.qc("B13'"), built.qc("B14"), built.qc("B14'")

    # Within a source epoch the order is the view order.
    assert tree.qc_key(q13) < tree.qc_key(q13r) < tree.qc_key(q14)
    # A QC of the new epoch is greater than any QC of the old one, whatever the views:
    # B14' (source epoch 3, view 24) against the attempt B14 (source epoch 2, view 26).
    assert q14l.view < q14.view
    assert tree.qc_key(q14l) > tree.qc_key(q14)


def test_qc_of_an_aggqc_is_its_greatest_constituent() -> None:
    built = Built(RUN_C)
    q14, q14l = built.qc("B14"), built.qc("B14'")
    agg = AggQC(27, (NewView(27, q14, N0), NewView(27, q14l, N1), NewView(27, q14, N2)))
    assert built.tree.qc_of(agg) == q14l
    assert built.tree.qc_of(q14) == q14


def test_lacking_reports_each_unknown_block_once() -> None:
    built = Built(RUN_A)
    assert built.tree.lacking((1, built.digest["B10"], 2, 1)) == (1, 2)


def test_anchor_is_the_root_and_its_tags_are_taken_as_given() -> None:
    built = Built()
    assert built.tree.root == ANCHOR.block.digest
    assert built.tree.parent(built.tree.root) is None
    assert built.tree.tags_valid(built.tree.root)
    assert (built.tree.height(built.tree.root), built.tree.src(built.tree.root)) == (9, 1)


def test_digests_cover_the_whole_block() -> None:
    built = Built(RUN_A[:2])
    row = Row("B12", 12, 22, "B11", 2, 2, 10)
    block = built.block(row)
    assert built.block(row) == block and built.block(row).digest == block.digest

    variants = [
        Block(23, block.proposer, block.justif, block.payload, block.tgt, block.estart),
        Block(block.view, 3, block.justif, block.payload, block.tgt, block.estart),
        Block(block.view, block.proposer, built.qc("B10"), block.payload, block.tgt, block.estart),
        Block(block.view, block.proposer, block.justif, 1, block.tgt, block.estart),
        Block(block.view, block.proposer, block.justif, block.payload, 3, block.estart),
        Block(block.view, block.proposer, block.justif, block.payload, block.tgt, 11),
    ]
    assert len({block.digest, *(v.digest for v in variants)}) == 7


def test_digests_do_not_depend_on_signer_order() -> None:
    assert QC(1, 2, frozenset((3, 1, 2))).content() == QC(1, 2, frozenset((1, 2, 3))).content()


def test_digests_are_the_same_in_every_interpreter_run() -> None:
    assert digest_of(1, "a", (2, 3)) == 0xABC6DD2833DFD8BA


def test_minimum_length_is_at_least_three() -> None:
    with pytest.raises(ValueError):
        Rules(minlen=2)
    with pytest.raises(ValueError):
        Rules(minlen=3.5)
