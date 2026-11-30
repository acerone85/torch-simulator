"""Representative four-protocol comparison, retaining the B1 baseline.

Uses the original workload, WAN matrix, intent synchronizer, fault/burst models and
proposal-finalization metrics. Finality-gated adds its fixed execution-height boundary and proof
broadcast. Three seeds are a confidence check, not a replacement for a publication sweep.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
import hashlib
import math
from pathlib import Path
import sys
import subprocess
import platform
import time
import tomllib
from typing import TypedDict, cast

SIM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

from torchsim.chain import GENESIS, Tree, snapshot_height
from torchsim.finality_gated import FinalityGatedTree
from torchsim.fhs import Finalised
from torchsim.node import FormedQC, Input, Output
from torchsim.run import Config, DelayKind, build, make_delay, make_gamma
from torchsim.sim.finality_gated_traces import FinalityGatedTraceCollector
from torchsim.sim.engine import Engine
from torchsim.sim.observer import Invariants
from torchsim.sim.scheduler import ScheduledNetwork, ScheduleRule, alternating_burst_rules
from torchsim.sim.stats import median_ci
from torchsim.sim.traces import TraceCollector, compute_latency_stats, git_sha, write_csv, write_metadata
from torchsim.types import Broadcast, Digest, Propose
from run_e8_load import calibrate_b0_capacity

PROTOCOLS = ('b0', 'b1', 'torch', 'finality-gated')


class SharedSettings(TypedDict):
    capacity: int
    delay_mode: DelayKind
    jitter_frac: float
    payload_interval: float
    qc_evidence_finality: bool


@dataclass(frozen=True)
class Case:
    regime: str
    protocol: str
    seed: int
    n: int
    minlen: int
    rate: float = math.inf
    rho: float | None = None
    p: float = 0.0
    failure: str = 'withhold'
    duration_s: float | None = None
    warmup: int = 2
    measured: int = 10
    capacity: int = 100
    delay_mode: DelayKind = "aws8"
    jitter_frac: float = 0.1
    observation_s: float = 1000.0
    arrival_horizon_s: float = 60.0
    tau_factor: float | None = None
    payload_interval: float = 0.0
    qc_evidence_finality: bool = False

    def __post_init__(self) -> None:
        if self.protocol not in PROTOCOLS or self.n < 4 or self.n % 3 != 1 or self.minlen < 3:
            raise ValueError('invalid protocol, committee size or epoch length')
        if self.capacity < 1 or self.warmup < 0 or self.measured < 1:
            raise ValueError('invalid capacity or measurement window')
        if not 0 <= self.p < 1 or self.failure not in ('withhold', 'mute'):
            raise ValueError('invalid fault model')
        if self.rate <= 0 or math.isnan(self.rate) or self.observation_s <= 0 or self.arrival_horizon_s <= 0:
            raise ValueError('invalid rate or observation horizon')
        if self.duration_s is not None and self.duration_s < 0:
            raise ValueError('negative burst duration')
        if self.tau_factor is not None and self.tau_factor <= 0:
            raise ValueError('nonpositive timer factor')


@dataclass(frozen=True)
class Result:
    regime: str
    protocol: str
    seed: int
    n: int
    minlen: int
    rho: float | None
    p: float
    failure: str
    duration_s: float | None
    empty_blocks_per_handoff: float
    payload_blocks_above_boundary: float
    handoff_mean_s: float | None
    handoff_p50_s: float | None
    handoff_p95_s: float | None
    handoff_p99_s: float | None
    finalised_tx_per_s: float | None
    full_payload_blocks_to_clear: int | None
    drain_p95_s: float | None
    simulated_s: float
    wall_s: float
    epoch_proof_transmissions: int
    queue_cleared: bool | None
    payload_interval_ms: float = 0.0
    finality_observation: str = "proposal"
    measured_finalised_tx: int | None = None
    measurement_start_s: float | None = None
    measurement_end_s: float | None = None


def collector_for(cfg: Config) -> TraceCollector:
    collector = (FinalityGatedTraceCollector(cfg.rules, make_gamma(cfg)) if cfg.protocol == 'finality-gated'
                 else TraceCollector(GENESIS, cfg.rules, gamma=make_gamma(cfg)))
    collector.qc_evidence_finality = cfg.qc_evidence_finality
    return collector


class Progress:
    """Time/progress bound is independent of epoch-local versus global view numbering."""
    def __init__(self, collector: TraceCollector, cfg: Config, *, burst_end: float = 0.0) -> None:
        self.collector, self.cfg, self.burst_end = collector, cfg, burst_end
        self.last_final = 0.0
        self.height = 0
        self.drained: Digest | None = None
        self.max_cum = 0
        self.nonfull: set[Digest] = set()
        self.seen: set[Digest] = set()

    def step(self, now: float, node: int, inp: Input, outputs: Sequence[Output]) -> None:
        tree = self.collector._tree
        for out in outputs:
            if isinstance(out, Broadcast) and isinstance(out.msg, Propose):
                b = out.msg.block
                if now >= self.burst_end and b.payload < self.cfg.capacity:
                    is_drain = (tree.is_drain(b.digest) if isinstance(tree, FinalityGatedTree) else
                                not self.cfg.rules.payload_above_snapshot and tree.height(b.digest) > snapshot_height(b.estart, self.cfg.rules.minlen))
                    if not is_drain:
                        self.nonfull.add(b.digest)
            if isinstance(out, Finalised):
                if tree.height(out.digest) > self.height:
                    self.height, self.last_final = tree.height(out.digest), now
                at: Digest | None = out.digest
                while at is not None and at not in self.seen:
                    self.seen.add(at)
                    self.max_cum = max(self.max_cum, tree.cum(at))
                    if self.drained is None and at in self.nonfull:
                        self.drained = at
                    at = tree.parent(at)
        # Match the original sweeps' generous silence allowance without comparing
        # view numbers across Finality-gated epoch resets.
        if now - max(self.last_final, self.burst_end) > max(500 * self.cfg.delta, 10 * self.cfg.cap):
            raise AssertionError('finality progress watchdog')


def engine_for(cfg: Config, *, gst: float = 0.0, rules: Sequence[ScheduleRule] = ()) -> tuple[Engine, TraceCollector, Progress]:
    collector = collector_for(cfg)
    progress = Progress(collector, cfg, burst_end=gst)
    invariants = Invariants(GENESIS, cfg.rules)
    engine = build(cfg, (collector, progress, invariants))
    if rules:
        delay, delta = make_delay(cfg)
        network = ScheduledNetwork(delay, delta=delta, gst=gst, rules=rules)
        engine.network = network
        engine._observers = (network, *engine._observers)
    return engine, collector, progress


class Probe:
    def __init__(self, collector: TraceCollector, cfg: Config) -> None:
        self.collector, self.cfg = collector, cfg
        self.at: float | None = None
        self.digest: Digest | None = None

    def step(self, now: float, node: int, inp: Input, outputs: Sequence[Output]) -> None:
        tree = self.collector._tree
        for out in outputs:
            if isinstance(out, FormedQC):
                d = out.qc.digest
                if isinstance(tree, FinalityGatedTree):
                    boundary = tree.src(d) == 1 and tree.is_boundary(d)
                elif self.cfg.protocol == 'b0':
                    boundary = tree.height(d) == 2 * int(self.cfg.minlen) - 2
                else:
                    boundary = tree.src(d) == 1 and tree.height(d) == snapshot_height(tree.estart(d), self.cfg.minlen)
                if boundary and self.at is None:
                    self.at, self.digest = now, d


def run_case(case: Case) -> Result:
    started = time.perf_counter()
    base = Config(case.protocol, n=case.n, minlen=case.minlen, seed=case.seed,
                  delay_mode=case.delay_mode, capacity=case.capacity, jitter_frac=case.jitter_frac,
                  payload_interval=case.payload_interval, qc_evidence_finality=case.qc_evidence_finality)
    _, delta = make_delay(base)
    tau = (case.tau_factor if case.tau_factor is not None else (3.0 if case.duration_s is not None else 8.0)) * delta
    cfg = replace(base, delta=delta, tau=tau, slow=3*tau, cap=64*tau, rate=case.rate,
                  p=case.p, failure='mute' if case.failure == 'mute' else 'withhold')
    burst_end = 0.0
    snap_digest: Digest | None = None
    target_cum = 0
    queue_cleared: bool | None = None
    if case.duration_s is not None:
        probe_engine, probe_collector, _ = engine_for(cfg)
        probe = Probe(probe_collector, cfg)
        probe_engine._observers += (probe,)
        probe_engine.run_until(lambda: probe.at is not None, limit=1000)
        assert probe.at is not None and probe.digest is not None
        snap_digest = probe.digest
        burst_end = probe.at + case.duration_s
        rules = alternating_burst_rules(probe.at, burst_end, n=case.n,
                                         committee_pools=1 if case.protocol == 'b0' else 2)
        engine, collector, progress = engine_for(cfg, gst=burst_end, rules=rules)
        target_cum = math.floor(case.rate * (burst_end + case.arrival_horizon_s)) if math.isfinite(case.rate) else 0
        def done() -> bool:
            if engine.now < burst_end:
                return False
            if math.isfinite(case.rate):
                return progress.drained is not None and progress.max_cum >= target_cum
            if case.protocol == 'b0':
                return (any(b.proposed_at >= burst_end and b.final_at is not None and b.height >= 2*case.minlen
                        for b in collector.block_rows()))
            return any(h.epoch == 1 and h.first_new_final_at is not None for h in collector.handoff_rows())
        engine.run_until(done, limit=burst_end+case.observation_s)
        if not done():
            # Sustained overload can prevent queue clearance while consensus is live.
            # Still require the complete finite submission cohort to have finalized.
            assert math.isfinite(case.rate) and progress.max_cum >= target_cum, f'burst cohort did not finalize: {case}'
            assert engine.now - progress.last_final < max(5*cfg.tau, 1.0), f'finality stalled: {case}'
        if math.isfinite(case.rate):
            queue_cleared = progress.drained is not None
    else:
        engine, collector, progress = engine_for(cfg)
        def healthy_done() -> bool:
            return (progress.height >= (case.warmup+case.measured+2)*case.minlen+5
                    if case.protocol == 'b0' else collector.completed_handoffs() >= case.warmup+case.measured+2)
        # Large epochs can legitimately span more than 10,000 simulated seconds.
        engine.run_until(healthy_done, limit=max(10000.0,case.observation_s))
        assert healthy_done(), f'healthy/fault run did not finish: {case}'

    blocks = collector.block_rows()
    final = sorted((b for b in blocks if b.on_final_chain and b.final_at is not None), key=lambda b:b.height)
    tree: Tree = collector._tree
    handoffs = collector.handoff_rows()
    selected = [h for h in handoffs if case.warmup <= h.epoch < case.warmup+case.measured]
    cohort = []
    empty, payload, full_clear, drain_p95 = 0.0, 1.0 if case.protocol=='b0' else 0.0, None, None
    tx_per_s: float | None = None
    measured_tx: int | None = None
    measurement_start: float | None = None
    measurement_end: float | None = None
    if case.duration_s is None:
        if case.protocol == 'b0':
            window = [b for b in final if case.warmup*case.minlen < b.height <= (case.warmup+case.measured)*case.minlen]
            for ep in range(case.warmup,case.warmup+case.measured):
                snap = next(b for b in final if b.height == (ep+1)*case.minlen-2)
                first = next(b for b in final if b.height == (ep+1)*case.minlen)
                cohort += [b for b in final if snap.view < b.view <= first.view+8]
        else:
            assert len(selected)==case.measured
            empty = sum(h.empty_final_blocks for h in selected)/len(selected)
            payload = sum(h.handoff_finalised_payload for h in selected)/(cfg.capacity*len(selected))
            window = [b for b in final if (case.warmup<=b.src<case.warmup+case.measured and not (b.src==case.warmup and b.kind=='first')) or (b.src==case.warmup+case.measured and b.kind=='first')]
            for h in selected:
                first = next(b for b in final if b.src==h.epoch+1 and b.kind=='first')
                if case.protocol=='finality-gated':
                    cohort += [b for b in final if b.height>=first.height and b.kind!='drain'][:9]
                else:
                    assert h.snapshot_view is not None and h.first_new_view is not None
                    cohort += [b for b in final if h.snapshot_view<b.view<=h.first_new_view+8]
        previous = [b for b in final if b.height<window[0].height]
        start_time = previous[-1].final_at if previous else 0.0
        assert start_time is not None and window[-1].final_at is not None
        measured_tx = sum(b.payload for b in window)
        measurement_start, measurement_end = start_time, window[-1].final_at
        tx_per_s = measured_tx/max(1e-12,measurement_end-measurement_start)
    else:
        assert snap_digest is not None
        snap_h=tree.height(snap_digest)
        if case.protocol=='b0':
            first=next(b for b in final if b.height>=snap_h+2 and b.proposed_at>=burst_end)
            payload=float(sum(b.payload>0 for b in final if snap_h<b.height<first.height))
        else:
            h=next(h for h in handoffs if h.epoch==1)
            first=next(b for b in final if b.src==2 and b.kind=='first')
            empty=float(h.empty_final_blocks)
            payload=h.handoff_finalised_payload/cfg.capacity
        if math.isfinite(case.rate):
            post=[b for b in final if b.height>=first.height]
            end=next((i for i,b in enumerate(post) if b.kind!='drain' and b.payload<cfg.capacity), None)
            full_clear=sum(b.payload==cfg.capacity for b in post[:end]) if end is not None else None
            queue_cleared = end is not None
            cohort=[b for b in final if b.height>snap_h and b.cum-b.payload<target_cum]
            lat=compute_latency_stats(cohort,case.rate)
            assert lat is not None
            drain_p95=lat.p95
    lat=compute_latency_stats(cohort,case.rate)
    return Result(case.regime,case.protocol,case.seed,case.n,case.minlen,case.rho,case.p,case.failure,
                  case.duration_s,empty,payload,lat.mean if lat else None,lat.p50 if lat else None,
                  lat.p95 if lat else None,lat.p99 if lat else None,tx_per_s,full_clear,drain_p95,
                  engine.now,time.perf_counter()-started,engine.network.sent['EpochChange'],queue_cleared,case.payload_interval*1000,
                  'qc_evidence' if case.qc_evidence_finality else 'proposal',
                  measured_tx,measurement_start,measurement_end)


def cached_case(args: tuple[Case, Path]) -> Result:
    case, folder = args
    key = hashlib.sha256(repr(case).encode()).hexdigest()
    path = folder / f"{key}.json"
    if path.exists():
        return Result(**json.loads(path.read_text()))
    result = run_case(case)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(asdict(result), indent=2)+'\n')
    temporary.replace(path)
    return result


def run(out: Path, *, seeds: int | None=None, workers: int | None=None, config: Path | None=None) -> list[Result]:
    config = config or Path(__file__).with_name('finality_gated_comparison.toml')
    spec = tomllib.loads(config.read_text())
    seeds = int(spec['seeds']) if seeds is None else seeds
    workers = int(spec['workers']) if workers is None else workers
    if seeds < 1 or workers < 1:
        raise ValueError('seeds and workers must be positive')
    protocols = tuple(str(p) for p in spec['protocols'])
    if not protocols or any(p not in PROTOCOLS for p in protocols):
        raise ValueError('invalid protocol list')
    delay_mode = str(spec.get('delay_mode', 'aws8'))
    if delay_mode not in ('aws8', 'cloudping_archive', 'constant', 'jitter'):
        raise ValueError('invalid delay mode')
    shared: SharedSettings = {'capacity': int(spec.get('capacity', 100)), 'delay_mode': cast(DelayKind, delay_mode),
              'jitter_frac': float(spec.get('jitter_frac', 0.1)),
              'payload_interval': float(spec.get('payload_interval_ms', 0.0)) / 1000.0,
              'qc_evidence_finality': bool(spec.get('qc_evidence_finality', False))}
    load, burst = spec['healthy_load'], spec['burst_load']
    out.mkdir(parents=True, exist_ok=True)
    # Checkpoints belong to this exact source content, including uncommitted code.
    source_hash = hashlib.sha256()
    for path in sorted(SIM.rglob('*.py')):
        if '.venv' not in path.parts:
            source_hash.update(path.relative_to(SIM).as_posix().encode())
            source_hash.update(path.read_bytes())
    source_hash.update(config.read_bytes())
    if shared["delay_mode"] == "cloudping_archive":
        from torchsim.sim.wan import CLOUDPING_MATRIX_PATH
        source_hash.update(CLOUDPING_MATRIX_PATH.read_bytes())
    fingerprint = source_hash.hexdigest()
    cache = out/'checkpoints'/fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    calibration = cache/'calibration.json'
    if (shared['payload_interval'] > 0 or shared['qc_evidence_finality']) and not calibration.exists():
        means = {}
        for label, settings in (('healthy', load), ('burst', burst)):
            calibration_rates = [run_case(Case('healthy_capacity', 'b0', seed, n=int(settings['n']),
                                   minlen=int(settings['minlen']), warmup=3, measured=20,
                                   tau_factor=3 if label == 'burst' else 8, **shared)).finalised_tx_per_s
                      for seed in range(3)]
            assert all(v is not None for v in calibration_rates)
            means[label] = sum(v for v in calibration_rates if v is not None) / len(calibration_rates)
        calibration.write_text(json.dumps(means)+'\n')
    if calibration.exists():
        values=json.loads(calibration.read_text())
        mu,mu_burst=values['healthy'],values['burst']
    else:
        mu=calibrate_b0_capacity(n=int(load["n"]),minlen=int(load["minlen"]),seeds=3,workers=workers,capacity=shared["capacity"],delay_mode=shared["delay_mode"],jitter_frac=shared["jitter_frac"])
        mu_burst=calibrate_b0_capacity(n=int(burst["n"]),minlen=int(burst["minlen"]),seeds=3,tau_factor=3,workers=workers,capacity=shared["capacity"],delay_mode=shared["delay_mode"],jitter_frac=shared["jitter_frac"])
        calibration.write_text(json.dumps({'healthy':mu,'burst':mu_burst})+'\n')
    cases=[]
    for protocol in protocols:
        for seed in range(seeds):
            capacity = spec['healthy_capacity']
            cases.append(Case('healthy_capacity', protocol, seed, **capacity, **shared))
            for rho in load['rhos']:
                settings={k:v for k,v in load.items() if k!='rhos'}
                cases.append(Case('healthy_load',protocol,seed,rate=float(rho)*mu,rho=float(rho),**settings,**shared))
            fault=spec['failed_views']
            for p in fault['probabilities']:
                for failure in fault['failures']:
                    settings={k:v for k,v in fault.items() if k not in ('probabilities','failures')}
                    cases.append(Case('failed_views',protocol,seed,p=float(p),failure=str(failure),**settings,**shared))
            for duration in spec['burst_capacity']['durations_s']:
                settings={k:v for k,v in spec['burst_capacity'].items() if k!='durations_s'}
                cases.append(Case('burst_capacity',protocol,seed,duration_s=float(duration),**settings,**shared))
            for rho in burst['rhos']:
                settings={k:v for k,v in burst.items() if k!='rhos'}
                cases.append(Case('burst_load',protocol,seed,rate=float(rho)*mu_burst,rho=float(rho),**settings,**shared))
    t0=time.perf_counter()
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(cached_case,[(case,cache) for case in cases]):
            results.append(result)
            print(f'{len(results)}/{len(cases)} {result.regime} {result.protocol} seed={result.seed}',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'runs.csv',results)
    groups: dict[tuple[str,str,float|None,float,str,float|None],list[Result]]={}
    for r in results:
        groups.setdefault((r.regime,r.protocol,r.rho,r.p,r.failure,r.duration_s),[]).append(r)
    summaries=[]
    for key,bucket in groups.items():
        for metric in ('empty_blocks_per_handoff','payload_blocks_above_boundary','handoff_mean_s','handoff_p50_s','handoff_p95_s','handoff_p99_s','finalised_tx_per_s','full_payload_blocks_to_clear','drain_p95_s'):
            values=[float(v) for row in bucket if (v:=getattr(row,metric)) is not None]
            if values:
                s=median_ci(values)
                summaries.append(dict(zip(('regime','protocol','rho','p','failure','duration_s'),key))|{'metric':metric,'median':s.median,'ci_low':s.ci_low,'ci_high':s.ci_high,'seeds':len(bucket)})
    write_csv(out/'summary.csv',summaries)
    clearances = []
    for key, bucket in groups.items():
        if key[0] == 'burst_load':
            clearances.append({'protocol': key[1], 'rho': key[2], 'seeds': len(bucket),
                               'cleared': sum(r.queue_cleared is True for r in bucket),
                               'not_cleared': sum(r.queue_cleared is False for r in bucket)})
    write_csv(out/'queue_clearance.csv', clearances)
    # Source archives have no .git directory; provenance must not prevent a run.
    dirty: bool | None
    try:
        dirty = bool(subprocess.check_output(
            ['git', 'status', '--porcelain', '--', 'torchsim', 'experiments', 'tests'],
            cwd=SIM, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        dirty = None
    write_metadata(out/'metadata.json',{'source_commit':git_sha(),'source_dirty':dirty,'python':sys.version,'platform':platform.platform(),'source_sha256':fingerprint,'protocols':protocols,'config':spec,'seeds':seeds,'workers':workers,'total_runs':len(results),'mu_healthy':mu,'mu_burst':mu_burst,'wall_s':time.perf_counter()-t0,'cases':[asdict(c) for c in cases],'queue_observation_s':1000})
    return results


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results/finality_gated_comparison'))
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('finality_gated_comparison.toml'))
    parser.add_argument('--seeds',type=int,default=None)
    parser.add_argument('--workers',type=int,default=None)
    args=parser.parse_args()
    run(args.out,seeds=args.seeds,workers=args.workers,config=args.config)


if __name__=='__main__':main()
