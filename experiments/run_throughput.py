"""Direct throughput during the matched disturbance and under saturated healthy epochs."""
from __future__ import annotations
import csv
import argparse
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any

SIM=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SIM));sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_matched_handoff import Job, run_job, EVALUATION_PROTOCOLS
from run_finality_gated_comparison import Case, run_case
from torchsim.sim.traces import write_csv

OUT=SIM/'results/throughput'

def matched_worker(args: tuple[Job,str]) -> dict[str,Any]:
    job,folder=args
    key=hashlib.sha256(repr(job).encode()).hexdigest()
    path=Path(folder)/f'{key}.json'
    if not path.exists():
        row=run_job(job,throughput_out=path)
        data=json.loads(path.read_text());data['latency_recheck']=asdict(row)
        path.write_text(json.dumps(data)+'\n')
    return dict(job=asdict(job),**json.loads(path.read_text()))


def capacity_worker(args: tuple[Case,str]) -> dict[str,Any]:
    case,folder=args
    path=Path(folder)/('capacity-'+hashlib.sha256(repr(case).encode()).hexdigest()+'.json')
    if not path.exists():path.write_text(json.dumps(asdict(run_case(case)))+'\n')
    return json.loads(path.read_text())  # type: ignore[no-any-return]


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('throughput.toml'))
    args=parser.parse_args()
    spec=tomllib.loads(args.config.read_text())
    OUT.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    for f in sorted(SIM.rglob('*.py')):
        if '.venv' not in f.parts:
            digest.update(f.relative_to(SIM).as_posix().encode());digest.update(f.read_bytes())
    digest.update((SIM/'data/cloudping_v1_matrix.json').read_bytes())
    digest.update((SIM/'results/matched_handoff/metadata.json').read_bytes())
    digest.update(args.config.read_bytes())
    source_hash=digest.hexdigest()
    cache=OUT/'checkpoints'/source_hash;cache.mkdir(parents=True,exist_ok=True)
    meta=json.loads((SIM/'results/matched_handoff/metadata.json').read_text())
    jobs=[Job(**j) for j in meta['jobs']]
    summaries: list[dict[str,Any]]=[]
    series: list[dict[str,Any]]=[]
    rechecks: list[dict[str,Any]]=[]
    with ProcessPoolExecutor(max_workers=spec['workers']) as pool:
        for i,data in enumerate(pool.map(matched_worker,[(job,str(cache)) for job in jobs]),1):
            ids={k:data['job'][k] for k in ['protocol','seed','pacing_ms','loss_s','load_pct','rate']}
            summaries.append(dict(**ids,**data['summary']))
            series.extend(dict(**ids,**b) for b in data['bins'])
            rechecks.append(data['latency_recheck'])
            if i%24==0:print(f'matched {i}/{len(jobs)}',flush=True)
        cases=[Case('healthy_capacity',proto,seed,n=spec['n'],minlen=m,capacity=spec['capacity'],warmup=spec['warmup_epochs'],measured=spec['measured_epochs'],
                    payload_interval=pace/1000,qc_evidence_finality=True,delay_mode='cloudping_archive')
               for m in spec['epoch_parameters'] for pace in spec['pacing_ms'] for proto in EVALUATION_PROTOCOLS for seed in range(spec['seeds'])]
        capacities=[]
        for i,data in enumerate(pool.map(capacity_worker,[(case,str(cache)) for case in cases]),1):
            capacities.append(data)
            if i%12==0:print(f'capacity {i}/{len(cases)}',flush=True)
    old=list(csv.DictReader((SIM/'results/matched_handoff/runs.csv').open()))
    for a,b in zip(old,rechecks):
        for key in ['transactions','p50_ms','p95_ms','p99_ms','mean_ms','anchor_s','last_finality_after_anchor_s']:
            assert float(a[key])==float(b[key]), (key,a,b)
    write_csv(OUT/'runs.csv',summaries);write_csv(OUT/'series.csv',series)
    write_csv(OUT/'capacity_runs.csv',capacities)
    write_csv(OUT/'latency_recheck.csv',rechecks)
    (OUT/'metadata.json').write_text(json.dumps(dict(source_sha256=source_hash,
        config=spec,network_matrix_sha256=meta['network_matrix_sha256'],matched_runs=len(jobs),capacity_runs=len(cases),
        matched_submission_window_s=30,matched_bin_s=1,matched_latency_results_unchanged=True,
        membership='two disjoint committees of 16; static FHS retains one committee',
        counts='transaction IDs 1..floor(rate*30) on eventual final chain; first QC aggregation or first sufficient QC finality evidence',
        windows='half-open [0,D), [D,30), [0,30) relative to matched anchor; D=0 loss TPS undefined',
        capacity='saturated payloads; warmup 3 epochs, measure 20 completed epochs; TPS from finalised transaction count divided by finality-event time span',
        capacity_epoch_parameters=spec['epoch_parameters'],capacity_pacing_ms=spec['pacing_ms'],seeds=list(range(spec['seeds']))),indent=2)+'\n')
    print('Throughput outputs complete; matched latency outputs unchanged.',flush=True)

if __name__=='__main__':main()
