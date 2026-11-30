"""Repeated useful certification during prolonged finality loss; unmodified scheduler/timers."""
from __future__ import annotations
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tomllib
from typing import Any

SIM=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SIM));sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_matched_handoff import Job,run_job,EVALUATION_PROTOCOLS
from torchsim.sim.traces import write_csv


def interval_counts(bins: list[dict[str,Any]],start: float,end: float) -> dict[str,float|int]:
    assert end>start and start.is_integer() and end.is_integer()
    selected=[b for b in bins if start<=b['start_s'] and b['end_s']<=end]
    assert len(selected)==int(end-start)
    result: dict[str,float|int]={}
    for kind in ('certified','finalised'):
        n=sum(int(b[kind+'_tx']) for b in selected)
        result[kind+'_tx']=n;result[kind+'_tps']=n/(end-start)
        result[kind+'_active_bins']=sum(int(b[kind+'_tx'])>0 for b in selected)
    return result


def worker(args: tuple[Job,str,float,float]) -> dict[str,Any]:
    job,folder,recovery,submission_bin_s=args
    path=Path(folder)/(hashlib.sha256(repr(job).encode()).hexdigest()+'.json')
    if path.exists():return json.loads(path.read_text())  # type: ignore[no-any-return]
    raw_path=path.with_suffix('.raw.json')
    buildup_path=path.with_suffix('.buildup.json')
    row=run_job(job,throughput_out=raw_path,buildup_out=buildup_path,
                submission_bin_s=submission_bin_s,recovery_s=recovery)
    data: dict[str,Any]=json.loads(raw_path.read_text());data['job']=asdict(job);data['latency']=asdict(row)
    data['buildup']=json.loads(buildup_path.read_text())
    windows={'loss':(0.0,job.loss_s),'recovery':(job.loss_s,job.loss_s+recovery)}
    for k in range(3):windows[f'loss_third_{k+1}']=(job.loss_s*k/3,job.loss_s*(k+1)/3)
    data['intervals']={name:interval_counts(data['bins'],start,end) for name,(start,end) in windows.items()}
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data)+'\n');temporary.replace(path)
    raw_path.unlink();buildup_path.unlink()
    return data


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('prolonged_throughput.toml'))
    parser.add_argument('--out',type=Path,default=SIM/'results/prolonged_throughput')
    args=parser.parse_args();spec=tomllib.loads(args.config.read_text());out=args.out
    if any(d%3 for d in spec['loss_s']):raise ValueError('loss durations must be divisible by three for exact integer-bin thirds')
    if spec['window_s']<max(spec['loss_s'])+spec['recovery_s']:raise ValueError('submission window must cover all recovery intervals')
    fingerprint=hashlib.sha256()
    for f in sorted(SIM.rglob('*.py')):
        if '.venv' not in f.parts:fingerprint.update(f.relative_to(SIM).as_posix().encode());fingerprint.update(f.read_bytes())
    matrix=SIM/'data/cloudping_v1_matrix.json';matched=SIM/'results/matched_handoff/metadata.json'
    for f in [matrix,matched,args.config]:fingerprint.update(f.read_bytes())
    source_hash=fingerprint.hexdigest();cache=out/'checkpoints'/source_hash;cache.mkdir(parents=True,exist_ok=True)
    original=json.loads(matched.read_text())
    capacity={c['pacing_ms']:c['capacity'] for c in original['calibrations']}
    jobs=[Job(proto,seed,pace,loss,load,capacity[pace]*load/100,n=spec['n'],minlen=spec['minlen'],capacity=spec['capacity'],window_s=spec['window_s'],limit_s=spec['limit_s'])
          for pace in spec['pacing_ms'] for loss in spec['loss_s'] for load in spec['load_pct'] for proto in EVALUATION_PROTOCOLS for seed in range(spec['seeds'])]
    rows: list[dict[str,Any]]=[]
    series: list[dict[str,Any]]=[]
    latencies: list[dict[str,Any]]=[]
    backlogs: list[dict[str,Any]]=[]
    cohorts: list[dict[str,Any]]=[]
    profiles: list[dict[str,Any]]=[]
    block_events: list[dict[str,Any]]=[]
    with ProcessPoolExecutor(max_workers=spec['workers']) as pool:
        for i,data in enumerate(pool.map(worker,[(j,str(cache),float(spec['recovery_s']),float(spec['submission_bin_s'])) for j in jobs]),1):
            identity={k:data['job'][k] for k in ['protocol','seed','pacing_ms','loss_s','load_pct','rate','window_s']}
            row=dict(identity,transactions=data['latency']['transactions'])
            for name,metrics in data['intervals'].items():row.update({name+'_'+k:v for k,v in metrics.items()})
            backlogs.append(dict(identity,**data['buildup']['backlog']))
            cohorts.extend(dict(identity,**c) for c in data['buildup']['cohorts'])
            profiles.extend(dict(identity,**c) for c in data['buildup']['submission_bins'])
            block_events.extend(dict(identity,**e) for e in data['buildup']['block_events'])
            rows.append(row);series.extend(dict(identity,**b) for b in data['bins']);latencies.append(data['latency'])
            if i%18==0:print(f'{i}/{len(jobs)}',flush=True)
    write_csv(out/'runs.csv',rows);write_csv(out/'series.csv',series);write_csv(out/'latencies.csv',latencies)
    summaries=[]
    for job in jobs:
        if job.seed:continue
        group=[r for r in rows if all(r[k]==getattr(job,k) for k in ['protocol','pacing_ms','loss_s','load_pct'])]
        entry={k:getattr(job,k) for k in ['protocol','pacing_ms','loss_s','load_pct','rate']}
        for metric in ['loss_certified_tx','loss_certified_tps','loss_certified_active_bins','loss_finalised_tps','recovery_finalised_tps','loss_third_1_certified_tx','loss_third_2_certified_tx','loss_third_3_certified_tx']:
            values=[float(r[metric]) for r in group]
            entry[metric]=statistics.median(values);entry[metric+'_min']=min(values);entry[metric+'_max']=max(values)
        summaries.append(entry)
    write_csv(out/'summary.csv',summaries)
    write_csv(out/'backlog.csv',backlogs);write_csv(out/'cohorts.csv',cohorts)
    write_csv(out/'submission_bins.csv',profiles);write_csv(out/'block_events.csv.gz',block_events)
    (out/'metadata.json').write_text(json.dumps(dict(config=spec,source_sha256=source_hash,block_events_file='block_events.csv.gz',block_events_compression='gzip',network_matrix_sha256=hashlib.sha256(matrix.read_bytes()).hexdigest(),runs=len(jobs),
       schedule='unchanged alternating_burst_rules: remote consecutive-link proposals, their votes and selected NewViews held until origin+D; recovery proposals remain deliverable',
       timers='unchanged matched runner: tau=max(8*delta,I+4*delta), slow=3*tau, cap=64*tau; Intent synchroniser unchanged',
       intervals='loss [0,D), recovery [D,D+30); three equal thirds of loss; all endpoints at integer seconds',
       transactions='identical arrivals per cell during 150s; eventual-final-chain certification and first sufficient finality evidence; continue background traffic until complete cohort finalises',
       buildup_snapshot='immediately before release at t=D; count submissions and events strictly before D; eventual-final-chain inclusion, not a live local mempool',
       buildup_latency='accepted proposal time minus submission; first sufficient finality evidence minus accepted proposal time; means decompose per transaction, percentiles do not add',
       submission_cohorts='left-closed/right-open relative submission times; terminal t=W retained; during_stall [0,D), after_stall [D,W], first_recovery [D,D+recovery_s) unless ending at W',
       initial_queue='empty; no offered workload before the selected epoch-1 boundary/snapshot QC or static marker',
       seed_summary='median of three per-run counts or rates, min/max also recorded; no pooling'),indent=2)+'\n')
    print('Prolonged finality-loss experiment complete.',flush=True)

if __name__=='__main__':main()
