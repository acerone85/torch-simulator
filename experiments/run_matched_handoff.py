"""Matched arrival cohorts for Torch, B1 and Diem at a boundary-QC-triggered disturbance.

All protocols receive tx k at origin+k/rate. Origin is the first collected QC for
an epoch-1 boundary/snapshot, with an empty mempool before origin. Observe the same
transaction IDs submitted in (0, window_s], and keep background traffic running
until every member of that cohort has sufficient QC finality evidence.
"""
from __future__ import annotations

import argparse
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

from run_diem_comparison import Case, collector_for, run_case
from torchsim.chain import GENESIS, Tags, Tree, snapshot_height
from torchsim.diem import DiemTree
from torchsim.node import FormedQC, Input, Output
from torchsim.run import Config, build, make_delay
from torchsim.sim.observer import Invariants
from torchsim.sim.scheduler import ScheduledNetwork, alternating_burst_rules
from torchsim.sim.traces import BlockTraceRow, LatencyStats, TraceCollector, compute_latency_stats, git_sha, write_csv
from torchsim.sync import IntentSynchroniser
from torchsim.types import Digest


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


def run_job(job: Job) -> Row:
    if (job.protocol not in ('torch', 'b1', 'diem') or job.rate <= 0
            or job.pacing_ms < 0 or job.loss_s < 0 or job.window_s <= job.loss_s
            or job.limit_s <= job.window_s):
        raise ValueError('invalid matched-cohort job')
    started = time.perf_counter()
    cfg = Config(job.protocol, n=job.n, minlen=job.minlen, capacity=job.capacity,
                 rate=job.rate, payload_interval=job.pacing_ms/1000,
                 seed=job.seed, delay_mode='aws8', qc_evidence_finality=True)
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
                boundary = (tree.is_boundary(d) if isinstance(tree, DiemTree) else
                            tree.height(d) == snapshot_height(tree.estart(d), cfg.minlen))
                if tree.src(d) == 1 and boundary:
                    arrivals.origin = now
                    network.gst = now+job.loss_s
                    network.rules = alternating_burst_rules(now, network.gst, n=job.n)
                    return

    engine = build(cfg, (network, collector, Invariants(GENESIS, cfg.rules), Anchor()))
    engine.network = network
    # Install the same anchored arrivals callback before any Start input executes.
    # Epoch instances created later also inherit it from their router's factory.
    for process in engine.nodes.values():
        assert isinstance(process, IntentSynchroniser)
        router = process.node.router
        from torchsim.diem import DiemRouter
        from torchsim.torch import Overlay, drain
        if isinstance(router, DiemRouter):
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
    return Row(job.protocol, job.seed, job.pacing_ms, job.loss_s, job.load_pct,
               job.rate, stats.tx_count, stats.p50*1000, stats.p95*1000, stats.p99*1000,
               stats.mean*1000, origin, engine.now-origin,
               network.delayed_count, time.perf_counter()-started)


def cached_job(args: tuple[Job, str]) -> Row:
    job, folder = args
    path = Path(folder)/(hashlib.sha256(repr(job).encode()).hexdigest()+'.json')
    if path.exists():
        return Row(**json.loads(path.read_text()))
    row = run_job(job)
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
    source_hash = fingerprint.hexdigest()
    cache = out/'checkpoints'/source_hash
    cache.mkdir(parents=True, exist_ok=True)
    calibrations = []
    jobs = []
    for pace in spec['pacing_ms']:
        path = cache/f'calibration-{pace}.json'
        if path.exists():
            mu = float(json.loads(path.read_text())['capacity'])
        else:
            calibration_values = [run_case(Case('healthy_capacity', 'b0', s, n=spec['n'],
                       minlen=spec['minlen'], capacity=spec['capacity'], warmup=3, measured=20,
                       payload_interval=pace/1000, qc_evidence_finality=True)).finalised_tx_per_s
                      for s in range(spec['seeds'])]
            assert all(v is not None for v in calibration_values)
            mu = statistics.mean(v for v in calibration_values if v is not None)
            path.write_text(json.dumps({'capacity':mu})+'\n')
        calibrations.append({'pacing_ms':pace,'capacity':mu})
        for loss in spec['loss_s']:
            for load in spec['load_pct']:
                for protocol in ('torch','diem','b1'):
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
             'Identical tx stream for all three protocols, anchored at boundary QC; empty initial queue.',
             'Load percentage uses static-FHS capacity; 100% can overload rotating protocols.',
             '', '| Pace ms | Loss s | Load % | Torch p50/p95/p99 | Diem p50/p95/p99 | B1 p50/p95/p99 |',
             '|---:|---:|---:|---:|---:|---:|']
    for pace in spec['pacing_ms']:
        for loss in spec['loss_s']:
            for load in spec['load_pct']:
                entry: dict[str, float] = {'pacing_ms':pace,'loss_s':loss,'load_pct':load}
                cells = []
                for protocol in ('torch','diem','b1'):
                    group = [r for r in rows if (r.protocol,r.pacing_ms,r.loss_s,r.load_pct)==(protocol,pace,loss,load)]
                    assert len(group)==spec['seeds']
                    values = [statistics.median(getattr(r,metric) for r in group) for metric in ('p50_ms','p95_ms','p99_ms')]
                    for metric,value in zip(('p50_ms','p95_ms','p99_ms'),values):
                        entry[f'{protocol}_{metric}'] = value
                    cells.append(' / '.join(f'{v:.0f}' for v in values))
                summary.append(entry)
                table.append(f'| {pace:g} | {loss:g} | {load:g} | '+' | '.join(cells)+' |')
    write_csv(out/'table.csv',summary)
    (out/'TABLE.txt').write_text('\n'.join(table)+'\n')
    (out/'metadata.json').write_text(json.dumps({'config':spec,'source_commit':git_sha(),
          'source_sha256':source_hash,'python':sys.version,'platform':platform.platform(),
          'calibrations':calibrations,'endpoint':'first collected sufficient QC evidence',
          'arrival_window':'(0,window_s] relative to boundary QC; same tx IDs per cell',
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
