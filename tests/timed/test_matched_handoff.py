"""Exact matched transaction cohorts and boundary-triggered workload start."""
from dataclasses import replace
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments'))
from run_matched_handoff import Arrivals, Job, cohort_stats, run_job
from torchsim.chain import GENESIS, Tags, Tree
from torchsim.rules import Rules
from torchsim.sim.traces import BlockTraceRow


def block(payload: int, cum: int, final_at: float) -> BlockTraceRow:
    return BlockTraceRow(cum, cum, cum, 0, 0, 0, 0, payload, cum, 'ordinary',
                         False, False, 0, None, final_at, 0, None, True)


def test_exact_cohort_slices_partial_first_and_last_blocks() -> None:
    # tx 3..6 submitted in (1,3] at 2 tx/s, relative to origin=5.
    rows = [block(4, 4, 10), block(4, 8, 12)]
    stats = cohort_stats(rows, 2, 5, 1, 3)
    assert stats.tx_count == 4
    assert stats.p50 == pytest.approx(3.5)
    assert stats.p95 == stats.p99 == pytest.approx(4.5)
    assert stats.mean == pytest.approx(3.75)
    # Neither an orphan nor an unfinalized block may enter the cohort.
    stats2 = cohort_stats(rows+[replace(rows[0], on_final_chain=False),
                                replace(rows[1], final_at=None)], 2, 5, 1, 3)
    assert stats2 == stats


def test_missing_transactions_are_rejected_instead_of_censored() -> None:
    with pytest.raises(AssertionError, match='incomplete'):
        cohort_stats([block(4, 4, 10)], 2, 5, 1, 3)


def test_no_arrivals_before_anchor_and_same_relative_arrivals_after() -> None:
    tree = Tree(GENESIS, Rules(4))
    arrivals = Arrivals(10, 100)
    assert arrivals.payload(100, tree, tree.root, Tags(0, 0, 0)) == 0
    arrivals.origin = 100
    assert arrivals.payload(100.5, tree, tree.root, Tags(0, 0, 0)) == 5


@pytest.mark.parametrize('protocol', ['torch', 'finality-gated', 'b0', 'b1'])
def test_matched_stream_finalizes_every_selected_transaction(protocol: str) -> None:
    row = run_job(Job(protocol, 0, 200, 2, 50, 20, n=4, minlen=4, window_s=4))
    assert row.transactions == 80
    assert row.delayed_messages > 0
    assert 0 <= row.p50_ms <= row.p95_ms <= row.p99_ms
    assert row.last_finality_after_anchor_s >= 4


def test_static_reference_uses_virtual_height_marker_without_rotating(tmp_path: Path) -> None:
    from run_matched_handoff import EVALUATION_PROTOCOLS
    assert EVALUATION_PROTOCOLS == ('torch', 'finality-gated', 'b0')
    trace = tmp_path/'static.csv'
    row = run_job(Job('b0', 0, 0, 0, 50, 20, n=4, minlen=4, window_s=4), trace_out=trace)
    import csv
    records = list(csv.DictReader(trace.open()))
    assert records and all(r['src']=='0' for r in records)
    assert row.anchor_s > 0
    assert row.transactions == 80
    assert row.delayed_messages == 0
