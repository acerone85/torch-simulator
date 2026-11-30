"""Rerun representative saved measurements without a manuscript checkout.

Checks one healthy, one short-stall and one prolonged-stall setting for all three
protocols, plus healthy saturated throughput. Full sweeps remain separate.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'experiments'))
from run_matched_handoff import Job, run_job
from run_diem_comparison import Case, run_case
from run_prolonged_throughput import interval_counts


def read_rows(relative: str) -> list[dict[str, str]]:
    with (ROOT/relative).open() as stream:
        return list(csv.DictReader(stream))


def same(actual: float, expected: str, label: str) -> None:
    if not math.isclose(actual, float(expected), rel_tol=1e-12, abs_tol=1e-9):
        raise AssertionError(f'{label}: {actual} != {expected}')


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results/smoke/reference-check')
    args=parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checked: list[dict[str, object]]=[]
    for csv_name, pace, loss, window in [
        ('results/matched_handoff/runs.csv',1000,0,30),
        ('results/matched_handoff/runs.csv',1000,10,30),
        ('results/prolonged_throughput/latencies.csv',200,120,150),
    ]:
        for saved in read_rows(csv_name):
            if (int(saved['seed'])!=0 or float(saved['pacing_ms'])!=pace
                or float(saved['loss_s'])!=loss or float(saved['load_pct'])!=50):
                continue
            job=Job(saved['protocol'],0,pace,loss,50,float(saved['rate']),
                    window_s=window,limit_s=1500 if loss==120 else 1000)
            count_path=args.out/f'{job.protocol}-{loss}-throughput.json'
            backlog_path=args.out/f'{job.protocol}-{loss}-buildup.json'
            result=run_job(job,throughput_out=count_path,buildup_out=backlog_path if loss==120 else None)
            for field in ['transactions','p50_ms','p95_ms','p99_ms','mean_ms','anchor_s','last_finality_after_anchor_s']:
                same(float(getattr(result,field)),saved[field],f'{job.protocol}/{loss}/{field}')
            if loss==120:
                data=json.loads(count_path.read_text())
                counts=interval_counts(data['bins'],0,loss)
                expected=next(r for r in read_rows('results/prolonged_throughput/runs.csv')
                    if r['protocol']==job.protocol and int(r['seed'])==0
                    and float(r['pacing_ms'])==pace and float(r['loss_s'])==loss
                    and float(r['load_pct'])==50)
                for key in ['certified_tx','finalised_tx']:
                    same(float(counts[key]),expected['loss_'+key],f'{job.protocol}/{key}')
                backlog=json.loads(backlog_path.read_text())['backlog']
                expected_backlog=next(r for r in read_rows('results/prolonged_throughput/backlog.csv')
                    if r['protocol']==job.protocol and int(r['seed'])==0
                    and float(r['pacing_ms'])==pace and float(r['loss_s'])==loss
                    and float(r['load_pct'])==50)
                for key,value in backlog.items():
                    if isinstance(value,(int,float)) and expected_backlog.get(key):
                        same(float(value),expected_backlog[key],f'{job.protocol}/backlog/{key}')
            checked.append({'kind':'matched_finality','job':asdict(job),'result':asdict(result)})
            print(f'PASS {job.protocol}: I={pace} ms, D={loss} s; finality and available counts match',flush=True)
    for saved in read_rows('results/throughput/capacity_runs.csv'):
        if int(saved['seed'])!=0 or float(saved['minlen'])!=5 or float(saved['payload_interval_ms'])!=0:
            continue
        case=Case('healthy_capacity',saved['protocol'],0,n=16,minlen=5,capacity=100,
                  warmup=3,measured=20,qc_evidence_finality=True,delay_mode='cloudping_archive')
        capacity_result=run_case(case)
        assert capacity_result.finalised_tx_per_s is not None
        same(capacity_result.finalised_tx_per_s,saved['finalised_tx_per_s'],f'{case.protocol}/healthy TPS')
        checked.append({'kind':'healthy_capacity','case':asdict(case),'result':asdict(capacity_result)})
        print(f'PASS {case.protocol}: healthy M=5 throughput matches',flush=True)
    assert len(checked)==12, f'Expected 12 reference cases, found {len(checked)}'
    (args.out/'validation.json').write_text(json.dumps({'passed':True,'cases':checked},indent=2)+'\n')
    print('All 12 reference cases match.',flush=True)


if __name__=='__main__':
    main()
