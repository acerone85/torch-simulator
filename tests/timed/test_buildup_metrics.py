"""Cohort partitioning, exact latency decomposition and final-chain inclusion."""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments'))
from buildup_metrics import buildup_measurements
from run_matched_handoff import Job,run_job
from torchsim.sim.traces import BlockTraceRow


def block(payload: int,cum: int,proposed: float,certified: float,final: float) -> BlockTraceRow:
    return BlockTraceRow(cum,cum,cum,0,0,0,0,payload,cum,'ordinary',False,False,proposed,certified,final,0,None,True)


def test_backlog_boundary_orphans_and_partial_payloads() -> None:
    # tx1..8 at k/2; tx4 at exactly recovery t=2 belongs to recovery.
    blocks=[block(3,3,1.5,1.7,5),block(7,10,5,5.2,6)]
    orphan=replace(block(5,8,1.9,2,7),on_final_chain=False)
    data=buildup_measurements(blocks+[orphan],0,2,4,2,1,2)
    assert data['backlog']==dict(arrived_tx=3,included_tx=3,certified_tx=3,finalised_tx=0,
        awaiting_inclusion_tx=0,included_awaiting_certification_tx=0,
        certified_awaiting_finality_tx=3,awaiting_finality_tx=3)
    assert data['block_events'][-1]['last_tx']==8
    cohorts={c['cohort']:c for c in data['cohorts']}
    assert cohorts['during_stall']['transactions']==3
    assert cohorts['after_stall']['transactions']==5
    assert [b['transactions'] for b in data['submission_bins']]==[1,2,2,3]
    assert cohorts['all']['transactions']==8


def test_components_match_explicit_transaction_latencies_but_percentiles_do_not_add() -> None:
    blocks=[block(3,3,1.5,1.7,5),block(5,8,4,4.2,6)]
    data=buildup_measurements(blocks,0,2,4,2,1,2)
    all_=next(c for c in data['cohorts'] if c['cohort']=='all')
    inclusion=[1.5-k/2 for k in range(1,4)]+[4-k/2 for k in range(4,9)]
    post=[3.5]*3+[2.0]*5
    final=[a+b for a,b in zip(inclusion,post)]
    for name,values in [('submission_to_inclusion',inclusion),('inclusion_to_finality',post),('submission_to_finality',final)]:
        assert all_[name+'_mean_s']==pytest.approx(sum(values)/len(values))
        for q in [50,95,99]:assert all_[name+f'_p{q}_s']==pytest.approx(sorted(values)[math.ceil(len(values)*q/100)-1])
    assert all_['submission_to_finality_mean_s']==pytest.approx(all_['submission_to_inclusion_mean_s']+all_['inclusion_to_finality_mean_s'])
    assert all_['submission_to_finality_p50_s']!=pytest.approx(all_['submission_to_inclusion_p50_s']+all_['inclusion_to_finality_p50_s'])


def test_missing_transaction_range_is_rejected() -> None:
    with pytest.raises(AssertionError,match='incomplete'):
        buildup_measurements([block(3,3,1.5,1.7,5)],0,2,4,2,1,2)


@pytest.mark.parametrize('protocol',['torch','finality-gated','b0'])
def test_instrumentation_preserves_latencies_and_reconciles_cohorts(protocol: str,tmp_path: Path) -> None:
    path=tmp_path/'buildup.json'
    job=Job(protocol,0,200,6,50,20,n=4,minlen=5,window_s=12)
    plain=run_job(job);measured=run_job(job,buildup_out=path,submission_bin_s=2,recovery_s=6)
    assert plain.p50_ms==measured.p50_ms and plain.mean_ms==measured.mean_ms
    data=json.loads(path.read_text());all_=data['cohorts'][0]
    assert all_['transactions']==plain.transactions
    assert all_['submission_to_finality_mean_s']*1000==pytest.approx(plain.mean_ms)
    assert sum(b['transactions'] for b in data['submission_bins'])==plain.transactions
