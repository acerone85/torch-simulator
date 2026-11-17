"""Timed runs with constant delay delta, no faults and a timer no view outlasts.

A view lasts 2 delta: delta for the proposal and delta for the votes.
"""

from __future__ import annotations

import pytest

from tests.timed.runs import run
from torchsim.run import Config
from torchsim.torch import Activated, Completed

DELTA = 1.0
VIEW = 2 * DELTA


def test_b0_finalises_one_block_per_view_two_views_after_its_proposal() -> None:
    engine, blocks, _, steps = run(Config("b0", n=4, until=40.0))
    records = list(blocks.records.values())

    assert len(records) == 21
    for i, r in enumerate(records):
        assert (r.view, r.height, r.proposer) == (i + 1, i + 1, i % 4)
        assert r.proposed_at == i * VIEW
        assert (r.src, r.tgt, r.estart) == (0, 0, 0)

    final = blocks.final()
    assert final == records[:19]
    for r in final:
        assert r.certified_at == r.proposed_at + VIEW
        # The proposer of view v + 2 completes the witness as it proposes.
        assert r.final_view == r.view + 2
        assert r.final_at == r.proposed_at + 2 * VIEW

    assert steps.timed_out() == []
    assert set(engine.network.sent) == {"Propose", "Vote"}


@pytest.mark.parametrize("minlen", [3, 4, 7])
def test_torch_hands_off_every_minlen_blocks_without_a_timeout(minlen: int) -> None:
    engine, blocks, _, steps = run(Config("torch", n=4, minlen=minlen, until=120.0))
    records = list(blocks.records.values())
    pools = (range(0, 4), range(4, 8))

    assert len(records) == 61
    for i, r in enumerate(records):
        assert (r.view, r.height) == (i + 1, i + 1)
        assert r.proposed_at == i * VIEW
        # Epoch e holds the heights e * M to e * M + M - 1, and its last block is the attempt.
        assert (r.src, r.estart) == (r.height // minlen, minlen * (r.height // minlen))
        assert r.attempt == (r.height % minlen == minlen - 1)
        assert r.proposer == pools[r.src % 2][(r.view - 1) % 4]

    final = blocks.final()
    assert len(final) >= 56
    assert final == records[: len(final)]
    for r in final:
        assert r.certified_at == r.proposed_at + VIEW
        # Truncation: an attempt is final one view later than any other block, together with
        # the first block of the next epoch.
        assert r.final_view == r.view + (3 if r.attempt else 2)
        assert r.final_at == r.proposed_at + (3 if r.attempt else 2) * VIEW

    assert steps.timed_out() == []
    assert set(engine.network.sent) == {"Propose", "Vote"}

    # Every validator, member of the committee or not, starts and completes every epoch.
    epochs = final[-1].src
    for e in range(epochs):
        assert {node for _, node, note in steps.outputs(Activated) if note.epoch == e} == set(range(8))
        assert {node for _, node, note in steps.outputs(Completed) if note.epoch == e} == set(range(8))


def test_a_block_takes_the_transactions_its_chain_lacks() -> None:
    # 10 transactions arrive per delta, so 20 per view.
    _, blocks, _, _ = run(Config("b0", n=4, rate=10.0, capacity=100, until=20.0))
    records = list(blocks.records.values())
    assert [r.payload for r in records] == [0] + [20] * 10
    assert all(r.cum == 10 * r.proposed_at for r in records)

    # A block that carries 15 falls behind the arrivals and is always full.
    _, blocks, _, _ = run(Config("b0", n=4, rate=10.0, capacity=15, until=20.0))
    assert [r.payload for r in blocks.records.values()] == [0] + [15] * 10
