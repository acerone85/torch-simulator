"""Arrival-cohort latency decomposition and retrospective inclusion backlog.

The eventual final chain determines each transaction's accepted inclusion. A
proposal on a discarded branch never counts as useful inclusion. Times below
are relative to the common arrival origin; no per-transaction expansion is used.
"""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import replace
import math
from typing import Any, cast
from torchsim.sim.traces import BlockTraceRow, compute_latency_stats


def buildup_measurements(blocks: Sequence[BlockTraceRow],origin: float,rate: float,
                         window: float,loss: float,bin_s: float=5.0,
                         recovery_s: float=30.0) -> dict[str,Any]:
    if bin_s<=0 or rate<=0 or not 0<loss<window or recovery_s<=0 or loss+recovery_s>window:
        raise ValueError('invalid buildup measurement interval')
    target=math.floor(rate*window)
    accepted=sorted((b for b in blocks if b.on_final_chain and b.final_at is not None and b.payload>0),key=lambda b:b.cum)
    selected: list[BlockTraceRow]=[]
    cursor=1
    for b in accepted:
        lo=max(1,b.cum-b.payload+1);hi=min(target,b.cum)
        if lo>hi:continue
        assert lo==cursor,'incomplete or overlapping transaction ranges'
        assert b.certified_at is not None and b.final_at is not None
        assert b.proposed_at-origin+1e-9>=hi/rate
        assert b.proposed_at<=b.certified_at+1e-9 and b.certified_at<=b.final_at+1e-9
        selected.append(replace(b,payload=hi-lo+1,cum=hi));cursor=hi+1
    assert cursor==target+1,'incomplete transaction cohort'
    events=[dict(first_tx=b.cum-b.payload+1,last_tx=b.cum,
                 proposed_s=b.proposed_at-origin,certified_s=cast(float,b.certified_at)-origin,
                 final_s=cast(float,b.final_at)-origin) for b in selected]
    # Snapshot immediately before release at t=D: submissions and inclusions at D
    # itself belong to recovery, so every event comparison here is strict.
    arrived=min(target,math.ceil(loss*rate)-1)
    def completed(field: str) -> int:
        return sum(max(0,min(arrived,int(e['last_tx']))-int(e['first_tx'])+1)
                   for e in events if float(e[field])<loss)
    included,certified,finalised=(completed(k) for k in ['proposed_s','certified_s','final_s'])
    backlog=dict(arrived_tx=arrived,included_tx=included,certified_tx=certified,finalised_tx=finalised,
        awaiting_inclusion_tx=arrived-included,included_awaiting_certification_tx=included-certified,
        certified_awaiting_finality_tx=certified-finalised,awaiting_finality_tx=arrived-finalised)
    assert 0<=finalised<=certified<=included<=arrived

    def cohort(name: str,start: float,end: float) -> dict[str,Any]:
        # Left-closed/right-open submission intervals, except terminal window
        # endpoint t=W is retained to match the original finite cohort.
        first=max(1,math.ceil(start*rate));last=min(target,math.ceil(end*rate)-1) if end<window else target
        slices=[]
        for b in selected:
            lo=max(first,b.cum-b.payload+1);hi=min(last,b.cum)
            if lo<=hi:slices.append(replace(b,payload=hi-lo+1,cum=hi))
        n=max(0,last-first+1)
        result: dict[str,Any]=dict(cohort=name,start_s=start,end_s=end,transactions=n)
        if not n:return result
        for name2,field in [('submission_to_inclusion','proposed_at'),('submission_to_finality','final_at')]:
            shifted=[replace(b,final_at=float(getattr(b,field))-origin) for b in slices]
            stats=compute_latency_stats(shifted,rate)
            assert stats is not None and stats.tx_count==n
            assert stats.min>=-1e-9
            for metric in ['mean','p50','p95','p99']:result[name2+'_'+metric+'_s']=getattr(stats,metric)
        durations=sorted((cast(float,b.final_at)-b.proposed_at,b.payload) for b in slices)
        def weighted_quantile(pct: int) -> float:
            rank=(n*pct+99)//100;count=0
            for duration,weight in durations:
                count+=weight
                if count>=rank:return duration
            raise AssertionError('incomplete weighted quantile')
        result['inclusion_to_finality_mean_s']=sum(t*weight for t,weight in durations)/n
        for pct in [50,95,99]:result[f'inclusion_to_finality_p{pct}_s']=weighted_quantile(pct)
        assert math.isclose(result['submission_to_finality_mean_s'],result['submission_to_inclusion_mean_s']+result['inclusion_to_finality_mean_s'],rel_tol=1e-10,abs_tol=1e-9)
        return result
    cohorts=[cohort('all',0,window),cohort('during_stall',0,loss),
             cohort('after_stall',loss,window),cohort('first_recovery',loss,loss+recovery_s)]
    profiles=[cohort('submission_bin',k*bin_s,min((k+1)*bin_s,window)) for k in range(math.ceil(window/bin_s))]
    assert sum(c['transactions'] for c in profiles)==target
    assert cohorts[1]['transactions']+cohorts[2]['transactions']==target
    return dict(backlog=backlog,cohorts=cohorts,submission_bins=profiles,block_events=events)
