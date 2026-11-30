"""Direct throughput counts exclude orphaned work and use common time windows."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments'))
from throughput_metrics import throughput_measurements
from run_matched_handoff import Job, run_job
from torchsim.sim.traces import BlockTraceRow


def block(payload: int, cum: int, certified: float, final: float) -> BlockTraceRow:
    return BlockTraceRow(cum,cum,cum,0,0,0,0,payload,cum,'ordinary',False,False,
                         0,certified,final,0,None,True)


def test_counts_partial_payloads_excludes_orphans_and_deduplicates_time_bins() -> None:
    # 6 selected tx. Block 2 also carries tx7/8, which must not be counted.
    blocks=[block(4,4,11,13),block(4,8,12,14)]
    data=throughput_measurements(blocks+[replace(blocks[0],on_final_chain=False)],10,2,3,2)
    assert data['summary']==dict(transactions=6,loss_certified_tx=4,loss_certified_tps=2,
        loss_finalised_tx=0,loss_finalised_tps=0,recovery_certified_tx=2,recovery_certified_tps=2,
        recovery_finalised_tx=0,recovery_finalised_tps=0,whole_certified_tx=6,
        whole_certified_tps=2,whole_finalised_tx=0,whole_finalised_tps=0)
    bins=data['bins']
    assert isinstance(bins,list)
    assert [b['certified_tx'] for b in bins]==[0,4,2]
    # Events exactly at end of window are excluded, not assigned to both windows.
    assert bins[-1]['certified_cumulative_tx']==6


def test_zero_loss_duration_is_undefined_not_a_zero_rate() -> None:
    data=throughput_measurements([block(2,2,0.5,1)],0,1,2,0)
    summary=data['summary'];assert isinstance(summary,dict)
    assert summary['loss_certified_tps'] is None
    assert summary['recovery_finalised_tps']==1


@pytest.mark.parametrize('protocol',['torch','finality-gated','b0'])
def test_direct_counts_reconcile_with_complete_matched_cohort(protocol: str,tmp_path: Path) -> None:
    path=tmp_path/'counts.json'
    result=run_job(Job(protocol,0,200,2,50,20,n=4,minlen=4,window_s=4),throughput_out=path)
    data=json.loads(path.read_text());s=data['summary'];bins=data['bins']
    assert s['transactions']==result.transactions==80
    for kind in ['certified','finalised']:
        assert s['whole_'+kind+'_tx']==s['loss_'+kind+'_tx']+s['recovery_'+kind+'_tx']
        assert sum(b[kind+'_tx'] for b in bins)==s['whole_'+kind+'_tx']
        assert s['whole_'+kind+'_tps']==s['whole_'+kind+'_tx']/4


@pytest.mark.parametrize('protocol',['torch','finality-gated','b0'])
def test_saturated_rate_has_inspectable_numerator_and_denominator(protocol: str) -> None:
    from run_finality_gated_comparison import Case, run_case
    r=run_case(Case('healthy_capacity',protocol,0,n=4,minlen=5,warmup=1,measured=2,
                    delay_mode='cloudping_archive',qc_evidence_finality=True))
    assert r.measured_finalised_tx is not None and r.measured_finalised_tx > 0
    assert r.measurement_start_s is not None and r.measurement_end_s is not None
    assert r.finalised_tx_per_s==pytest.approx(r.measured_finalised_tx/(r.measurement_end_s-r.measurement_start_s))


def test_repeated_certification_during_prolonged_loss(tmp_path: Path) -> None:
    from run_prolonged_throughput import interval_counts
    totals={}
    for protocol in ['torch','finality-gated','b0']:
        path=tmp_path/(protocol+'.json')
        run_job(Job(protocol,0,200,60,50,100,n=4,minlen=5,window_s=90),throughput_out=path)
        bins=json.loads(path.read_text())['bins']
        thirds=[interval_counts(bins,float(k*20),float((k+1)*20)) for k in range(3)]
        assert all(t['finalised_tx']==0 for t in thirds)
        totals[protocol]=thirds
    assert all(t['certified_tx']>0 for t in totals['torch'])
    assert all(t['certified_tx']==0 for t in totals['finality-gated'])
    assert all(t['certified_tx']>0 for t in totals['b0'])
