"""Matched arrival cohorts for Torch, Finality-gated and static FHS at a boundary-QC-triggered disturbance.

All protocols receive tx k at origin+k/rate. Origin is the first collected QC for
an epoch-1 boundary/snapshot, with an empty mempool before origin. Observe the same
transaction IDs submitted in (0, window_s], and keep background traffic running
until every member of that cohort has sufficient QC finality evidence.
"""
from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
import tomllib

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_finality_gated_comparison import Case, collector_for, run_case
from torchsim.chain import GENESIS, Tags, Tree, snapshot_height
from torchsim.finality_gated import FinalityGatedTree
from torchsim.node import Direct, FormedQC, Input, Output
from torchsim.run import Config, build, make_delay
from torchsim.sim.observer import Invariants
from torchsim.sim.scheduler import ScheduledNetwork, alternating_burst_rules
from torchsim.sim.traces import BlockTraceRow, LatencyStats, TraceCollector, compute_latency_stats, git_sha, write_csv
from torchsim.sync import IntentSynchroniser
from torchsim.types import Digest

EVALUATION_PROTOCOLS = ("torch", "finality-gated", "b0")


@dataclass(frozen=True)
class Job:
    protocol: str
    seed: int
    pacing_ms: float
    loss_s: float
    load_pct: float
    rate: float
    n: int = 16
    minlen: int = 20
    capacity: int = 100
    window_s: float = 30.0
    limit_s: float = 1000.0


@dataclass(frozen=True)
class Row:
    protocol: str
    seed: int
    pacing_ms: float
    loss_s: float
    load_pct: float
    rate: float
    transactions: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    anchor_s: float
    last_finality_after_anchor_s: float
    delayed_messages: int
    wall_s: float


class Arrivals:
    def __init__(self, rate: float, capacity: int) -> None:
        self.origin: float | None = None
        self.rate, self.capacity = rate, capacity

    def payload(self, now: float, tree: Tree, parent: Digest, tags: Tags) -> int:
        arrived = 0 if self.origin is None else math.floor(max(0.0, now-self.origin)*self.rate)
        return int(min(self.capacity, max(0, arrived-tree.cum(parent))))


def cohort_stats(blocks: Sequence[BlockTraceRow], rate: float, origin: float,
                 start_s: float, end_s: float) -> LatencyStats:
    """Slice by submitted transaction ID, including partial blocks at both ends.

    Renormalize finality to origin so the existing exact discrete quantile routine
    uses the common arrival times k/rate. No tx can disappear through censoring.
    """
    first, last = math.floor(start_s*rate)+1, math.floor(end_s*rate)
    assert last >= first
    selected = []
    for b in blocks:
        if not b.on_final_chain or b.final_at is None or b.payload == 0:
            continue
        lo = max(first, b.cum-b.payload+1)
        hi = min(last, b.cum)
        if lo <= hi:
            selected.append(replace(b, payload=hi-lo+1, cum=hi, final_at=b.final_at-origin))
    result = compute_latency_stats(selected, rate)
    assert result is not None and result.tx_count == last-first+1, 'incomplete or duplicated cohort'
    return result


def run_job(job: Job, *, trace_out: Path | None = None,
            throughput_out: Path | None = None, buildup_out: Path | None = None,
            submission_bin_s: float = 5.0, recovery_s: float = 30.0) -> Row:
    if (job.protocol not in (*EVALUATION_PROTOCOLS, 'b1') or job.rate <= 0
            or job.pacing_ms < 0 or job.loss_s < 0 or job.window_s <= job.loss_s
            or job.limit_s <= job.window_s):
        raise ValueError('invalid matched-cohort job')
    started = time.perf_counter()
    cfg = Config(job.protocol, n=job.n, minlen=job.minlen, capacity=job.capacity,
                 rate=job.rate, payload_interval=job.pacing_ms/1000,
                 seed=job.seed, delay_mode='cloudping_archive', qc_evidence_finality=True)
    delay, delta = make_delay(cfg)
    tau = max(8*delta, cfg.payload_interval+4*delta)
    cfg = replace(cfg, delta=delta, tau=tau, slow=3*tau, cap=64*tau)
    collector = collector_for(cfg)
    arrivals = Arrivals(job.rate, job.capacity)
    network = ScheduledNetwork(delay, delta=delta)

    class Anchor:
        def step(self, now: float, node: int, inp: Input, outputs: Sequence[Output]) -> None:
            if arrivals.origin is not None:
                return
            tree = collector._tree
            for output in outputs:
                if not isinstance(output, FormedQC):
                    continue
                d = output.qc.digest
                if job.protocol == "b0":
                    boundary = tree.height(d) == 2*job.minlen-2
                else:
                    boundary = (tree.is_boundary(d) if isinstance(tree, FinalityGatedTree) else
                            tree.height(d) == snapshot_height(tree.estart(d), cfg.minlen))
                if boundary and (job.protocol == "b0" or tree.src(d) == 1):
                    arrivals.origin = now
                    network.gst = now+job.loss_s
                    network.rules = alternating_burst_rules(now, network.gst, n=job.n,
                                                           committee_pools=1 if job.protocol == "b0" else 2)
                    return

    engine = build(cfg, (network, collector, Invariants(GENESIS, cfg.rules), Anchor()))
    engine.network = network
    # Install the same anchored arrivals callback before any Start input executes.
    # Epoch instances created later also inherit it from their router's factory.
    for process in engine.nodes.values():
        assert isinstance(process, IntentSynchroniser)
        router = process.node.router
        from torchsim.finality_gated import FinalityGatedRouter
        from torchsim.torch import Overlay, drain
        if isinstance(router, Direct):
            router.instance._payload = arrivals.payload
        elif isinstance(router, FinalityGatedRouter):
            router.payload = arrivals.payload
        else:
            assert isinstance(router, Overlay)
            router._payload = arrivals.payload if cfg.rules.payload_above_snapshot else drain(arrivals.payload)

    engine.run_until(lambda: arrivals.origin is not None, limit=5000)
    assert arrivals.origin is not None
    origin = arrivals.origin
    target = math.floor(job.rate*job.window_s)
    assert target > 0

    def finished() -> bool:
        at = collector._highest_final
        return at is not None and collector._tree.cum(at) >= target

    engine.run_until(finished, limit=origin+job.limit_s)
    assert finished(), f'censored cohort: {job}'
    stats = cohort_stats(collector.block_rows(), job.rate, origin, 0, job.window_s)
    assert stats.min >= -1e-9
    if buildup_out is not None:
        from buildup_metrics import buildup_measurements
        buildup_out.write_text(json.dumps(buildup_measurements(collector.block_rows(),
            origin,job.rate,job.window_s,job.loss_s,submission_bin_s,recovery_s))+'\n')
    if throughput_out is not None:
        from throughput_metrics import throughput_measurements
        throughput_out.write_text(json.dumps(throughput_measurements(
            collector.block_rows(), origin, job.rate, job.window_s, job.loss_s))+'\n')
    if trace_out is not None:
        records = []
        for b in [b for b in collector.block_rows() if b.on_final_chain and b.payload > 0][:3]:
            records.append(dict(protocol=job.protocol, first_tx=b.cum-b.payload+1,
                last_tx=b.cum, kind=b.kind, src=b.src,
                proposed_relative_s=b.proposed_at-origin,
                certified_relative_s=b.certified_at-origin if b.certified_at is not None else None,
                final_relative_s=b.final_at-origin if b.final_at is not None else None,
                final_witness_view=b.final_view))
        write_csv(trace_out, records)
    return Row(job.protocol, job.seed, job.pacing_ms, job.loss_s, job.load_pct,
               job.rate, stats.tx_count, stats.p50*1000, stats.p95*1000, stats.p99*1000,
               stats.mean*1000, origin, engine.now-origin,
               network.delayed_count, time.perf_counter()-started)


def cached_job(args: tuple[Job, str]) -> Row:
    job, folder = args
    path = Path(folder)/(hashlib.sha256(repr(job).encode()).hexdigest()+'.json')
    trace_out = (Path(folder).parents[1]/f'trace_{job.protocol}_1000ms.csv'
                 if job.seed==0 and job.pacing_ms==1000 and job.loss_s==0 and job.load_pct==10 else None)
    if path.exists() and (trace_out is None or trace_out.exists()):
        return Row(**json.loads(path.read_text()))
    row = run_job(job, trace_out=trace_out)
    path.write_text(json.dumps(asdict(row), indent=2)+'\n')
    return row


def run(config: Path, out: Path) -> None:
    spec = tomllib.loads(config.read_text())
    fingerprint = hashlib.sha256()
    for f in sorted(SIM.rglob('*.py')):
        if '.venv' not in f.parts:
            fingerprint.update(f.relative_to(SIM).as_posix().encode())
            fingerprint.update(f.read_bytes())
    fingerprint.update(config.read_bytes())
    calibration_source = (SIM / spec['calibrations_from']
                          if 'calibrations_from' in spec else None)
    if calibration_source is not None:
        fingerprint.update(calibration_source.read_bytes())
    reference_capacities = (
        {float(r['pacing_ms']): float(r['capacity'])
         for r in json.loads(calibration_source.read_text())['calibrations']}
        if calibration_source is not None else None)
    from torchsim.sim.wan import CLOUDPING_MATRIX_PATH
    fingerprint.update(CLOUDPING_MATRIX_PATH.read_bytes())
    source_hash = fingerprint.hexdigest()
    cache = out/'checkpoints'/source_hash
    cache.mkdir(parents=True, exist_ok=True)
    calibrations = []
    jobs = []
    for pace in spec['pacing_ms']:
        path = cache/f'calibration-{pace}.json'
        if reference_capacities is not None:
            mu = reference_capacities[float(pace)]
        elif path.exists():
            mu = float(json.loads(path.read_text())['capacity'])
        else:
            calibration_values = [run_case(Case('healthy_capacity', 'b0', s, n=spec['n'],
                       minlen=spec['minlen'], capacity=spec['capacity'], warmup=3, measured=20,
                       payload_interval=pace/1000, qc_evidence_finality=True, delay_mode='cloudping_archive')).finalised_tx_per_s
                      for s in range(spec['seeds'])]
            assert all(v is not None for v in calibration_values)
            mu = statistics.mean(v for v in calibration_values if v is not None)
            path.write_text(json.dumps({'capacity':mu})+'\n')
        calibrations.append({'pacing_ms':pace,'capacity':mu})
        for loss in spec['loss_s']:
            for load in spec['load_pct']:
                for protocol in EVALUATION_PROTOCOLS:
                    for seed in range(spec['seeds']):
                        jobs.append(Job(protocol, seed, pace, loss, load, mu*load/100,
                                        spec['n'], spec['minlen'], spec['capacity'],
                                        spec['window_s'], spec['limit_s']))
    rows = []
    with ProcessPoolExecutor(max_workers=spec['workers']) as pool:
        for row in pool.map(cached_job, [(job, str(cache)) for job in jobs]):
            rows.append(row)
            print(f'{len(rows)}/{len(jobs)} {row.protocol} pace={row.pacing_ms} loss={row.loss_s} load={row.load_pct}', flush=True)
    write_csv(out/'runs.csv', rows)
    summary = []
    table = ['Values are median across seeds of per-run p50 / p95 / p99, in milliseconds.',
             'Identical tx stream for all three protocols, anchored at boundary QC (static FHS: virtual height marker); empty initial queue.',
             'Load percentage uses static-FHS capacity; 100% can overload rotating protocols.',
             '', '| Pace ms | Loss s | Load % | Torch p50/p95/p99 | Finality-gated p50/p95/p99 | Static FHS p50/p95/p99 |',
             '|---:|---:|---:|---:|---:|---:|']
    for pace in spec['pacing_ms']:
        for loss in spec['loss_s']:
            for load in spec['load_pct']:
                entry: dict[str, float] = {'pacing_ms':pace,'loss_s':loss,'load_pct':load}
                cells = []
                for protocol in EVALUATION_PROTOCOLS:
                    group = [r for r in rows if (r.protocol,r.pacing_ms,r.loss_s,r.load_pct)==(protocol,pace,loss,load)]
                    assert len(group)==spec['seeds']
                    values = [statistics.median(getattr(r,metric) for r in group) for metric in ('p50_ms','p95_ms','p99_ms')]
                    for metric,value in zip(('p50_ms','p95_ms','p99_ms'),values):
                        entry[f'{protocol}_{metric}'] = value
                    cells.append(' / '.join(f'{v:.0f}' for v in values))
                summary.append(entry)
                table.append(f'| {pace:g} | {loss:g} | {load:g} | '+' | '.join(cells)+' |')
    traces: list[dict[str, str]] = []
    for protocol in EVALUATION_PROTOCOLS:
        path = out/f'trace_{protocol}_1000ms.csv'
        if path.exists():
            traces.extend(csv.DictReader(path.open()))
    if traces:
        write_csv(out/'first_transactions_1000ms.csv', traces)
    write_csv(out/'table.csv',summary)
    (out/'TABLE.txt').write_text('\n'.join(table)+'\n')
    (out/'metadata.json').write_text(json.dumps({'config':spec,'source_commit':git_sha(),
          'source_sha256':source_hash,'python':sys.version,'platform':platform.platform(),
          'network_model':'cloudping_archive',
          'network_provenance':json.loads(CLOUDPING_MATRIX_PATH.read_text()),
          'network_matrix_sha256':hashlib.sha256(CLOUDPING_MATRIX_PATH.read_bytes()).hexdigest(),
          'calibrations':calibrations,'endpoint':'first collected sufficient QC evidence',
          'protocols':EVALUATION_PROTOCOLS,
          'arrival_window':'(0,window_s] relative to boundary QC or virtual marker; same tx IDs per cell',
          'static_fhs_marker':'QC at height 2*M-2; committee remains unchanged; no epoch transition',
          'initial_queue':'empty; zero offered workload before boundary QC',
          'background_traffic':'continues until all selected transactions finalize',
          'seed_summary':'median of each run percentile; not pooled',
          'jobs':[asdict(j) for j in jobs]},indent=2)+'\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('matched_handoff.toml'))
    parser.add_argument('--out',type=Path,default=Path('results/matched_handoff'))
    args = parser.parse_args()
    run(args.config,args.out)


if __name__ == '__main__':
    main()
