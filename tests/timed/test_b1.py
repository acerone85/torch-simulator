"""The finality-gated baseline B1 in its best form (design §6).

B1 is Torch with `payload_above_snapshot` false and L = M: the same blocks at the same views,
with the blocks above the snapshot left empty. The M2 completion test checks the form: one
payload-free view per handoff when no view fails, and the first block of the new epoch at
view v + 2, where v is the view of the snapshot.
"""

from __future__ import annotations

import pytest

from tests.timed.runs import run
from torchsim.run import Config


@pytest.mark.parametrize("minlen", [3, 4, 7])
def test_b1_leaves_exactly_one_view_per_handoff_payload_free(minlen: int) -> None:
    config = Config("b1", n=4, minlen=minlen, until=120.0)
    engine, blocks, _, steps = run(config)
    records = list(blocks.records.values())
    assert len(records) == 61

    for r in records:
        # In the happy path the only block of an epoch above its snapshot is the attempt.
        # It is the one payload-free view of the handoff; every other block is full.
        assert (r.payload == 0) == r.attempt
        assert r.payload == (0 if r.attempt else config.capacity)

    # The first block of each new epoch comes at view v + 2, where v is the view of the
    # snapshot of the preceding epoch, and it carries payload.
    by_height = {r.height: r for r in records}
    for r in records:
        if r.estart == r.height and r.height > 0:  # the first block of its epoch
            snapshot = by_height[r.estart - 2]
            assert not snapshot.attempt and snapshot.payload == config.capacity
            assert r.view == snapshot.view + 2

    assert steps.timed_out() == []


@pytest.mark.parametrize("minlen", [3, 4])
def test_b1_runs_torchs_schedule_and_loses_one_block_of_payload_per_handoff(minlen: int) -> None:
    b1_run = run(Config("b1", n=4, minlen=minlen, until=120.0))
    torch_run = run(Config("torch", n=4, minlen=minlen, until=120.0))
    b1 = list(b1_run[1].records.values())
    torch = list(torch_run[1].records.values())

    # The same schedule: payload is the only difference, so the gate costs no view and no
    # finality latency against Torch.
    for b, t in zip(b1, torch, strict=True):
        assert (b.view, b.height, b.proposer) == (t.view, t.height, t.proposer)
        assert (b.src, b.tgt, b.estart) == (t.src, t.tgt, t.estart)
        assert (b.proposed_at, b.certified_at, b.final_at, b.final_view) == (
            t.proposed_at,
            t.certified_at,
            t.final_at,
            t.final_view,
        )
        assert t.payload == 100
        assert b.payload == (0 if b.attempt else t.payload)

    # Torch finalises one more payload block per completed handoff: the attempt.
    b1_final, torch_final = b1_run[1].final(), torch_run[1].final()
    handoffs = sum(1 for r in torch_final if r.attempt)
    assert handoffs >= 10
    assert sum(r.payload for r in torch_final) - sum(r.payload for r in b1_final) == 100 * handoffs
