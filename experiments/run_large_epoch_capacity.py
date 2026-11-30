"""Healthy saturated throughput for larger epoch parameters only."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib,json,statistics,sys,tomllib
from pathlib import Path
from typing import Any
SIM=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SIM));sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_finality_gated_comparison import Case
from run_throughput import capacity_worker
from run_matched_handoff import EVALUATION_PROTOCOLS
from torchsim.sim.traces import write_csv


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('large_epoch_capacity.toml'))
    parser.add_argument('--out',type=Path,default=SIM/'results/large_epoch_capacity')
    args=parser.parse_args();spec=tomllib.loads(args.config.read_text());out=args.out
    fingerprint=hashlib.sha256()
    for f in sorted(SIM.rglob('*.py')):
        if '.venv' not in f.parts:fingerprint.update(f.relative_to(SIM).as_posix().encode());fingerprint.update(f.read_bytes())
    matrix=SIM/'data/cloudping_v1_matrix.json'
    for f in [args.config,matrix]:fingerprint.update(f.read_bytes())
    source_hash=fingerprint.hexdigest();cache=out/'checkpoints'/source_hash;cache.mkdir(parents=True,exist_ok=True)
    cases=[]
    for m in spec['epoch_parameters']:
        large=m>=spec['large_epoch']['threshold']
        warmup=spec['large_epoch']['warmup_epochs'] if large else spec['warmup_epochs']
        measured=spec['large_epoch']['measured_epochs'] if large else spec['measured_epochs']
        for pace in spec['pacing_ms']:
            for proto in EVALUATION_PROTOCOLS:
                for seed in range(spec['seeds']):
                    cases.append(Case('healthy_capacity',proto,seed,n=spec['n'],minlen=m,capacity=spec['capacity'],
                        warmup=warmup,measured=measured,payload_interval=pace/1000,
                        qc_evidence_finality=True,observation_s=spec['simulation_limit_s'],delay_mode='cloudping_archive'))
    rows: list[dict[str,Any]]=[]
    with ProcessPoolExecutor(max_workers=spec['workers']) as pool:
        for i,(case,data) in enumerate(zip(cases,pool.map(capacity_worker,[(case,str(cache)) for case in cases])),1):
            rows.append(dict(data,warmup_epochs=case.warmup,measured_epochs=case.measured))
            if i%6==0:print(f'{i}/{len(cases)} M={case.minlen} pace={case.payload_interval*1000}',flush=True)
    write_csv(out/'runs.csv',rows)
    summaries=[]
    for m in spec['epoch_parameters']:
        for pace in spec['pacing_ms']:
            for proto in EVALUATION_PROTOCOLS:
                group=[r for r in rows if r['minlen']==m and r['payload_interval_ms']==pace and r['protocol']==proto]
                vals=[float(r['finalised_tx_per_s']) for r in group]
                summaries.append(dict(minlen=m,pacing_ms=pace,protocol=proto,seeds=len(vals),
                    finalised_tps=statistics.median(vals),finalised_tps_min=min(vals),finalised_tps_max=max(vals),
                    warmup_epochs=group[0]['warmup_epochs'],measured_epochs=group[0]['measured_epochs']))
    write_csv(out/'summary.csv',summaries)
    (out/'metadata.json').write_text(json.dumps(dict(config=spec,source_sha256=source_hash,
        network_matrix_sha256=hashlib.sha256(matrix.read_bytes()).hexdigest(),runs=len(cases),
        experiment='healthy saturated payloads; all protocols use own boundary rules; count finalised transactions divided by elapsed finality-event span',
        endpoint='first produced sufficient QC finality evidence',
        window='M=100/1000: 3 warmup and 20 measured epochs; M=10000: 1 warmup and 2 measured epochs to bound cost; per-run windows recorded',
        timers='unchanged run_case healthy policy; no faults or adversarial holds',seed_summary='median TPS across three seeds; min/max also recorded',
        jobs=[dict(protocol=c.protocol,seed=c.seed,minlen=c.minlen,pacing_ms=c.payload_interval*1000,warmup=c.warmup,measured=c.measured,simulation_limit_s=c.observation_s) for c in cases]),indent=2)+'\n')
    print('Large-epoch healthy sweep complete.',flush=True)

if __name__=='__main__':main()
