"""Byzantine and crashed-leader fault wrappers and placement helpers (Experiment E4).

Models permanently crashed/silent-Byzantine validators (`SilentFault`) and selective
message-withholding validators (`TargetedFault`), plus BFT-bounded (`<= f` per committee of
size `n = 3f + 1`) placement helpers and a timed simulation driver (`run_with_byzantine`) that
attaches online safety invariants strictly to honest validators.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

from torchsim.chain import GENESIS, snapshot_height
from torchsim.fhs import EnteredView
from torchsim.gamma import Committee, PoolGamma
from torchsim.node import FormedQC, Input, Node, Output, static_node, torch_node
from torchsim.pacemaker import BackoffPacemaker
from torchsim.run import Config, make_delay, make_gamma
from torchsim.sim.engine import Engine
from torchsim.sim.faults import FailedLeader, failed_views
from torchsim.sim.network import Network
from torchsim.sim.observer import Invariants, Observer, Watchdog
from torchsim.sim.traces import BlockTraceRow, HandoffRow, TraceCollector
from torchsim.sim.workload import Workload
from torchsim.sync import IntentSynchroniser, Process
from torchsim.torch import Activated
from torchsim.types import (
    Broadcast,
    Digest,
    Intent,
    NewView,
    Propose,
    Send,
    ValidatorId,
    Vote,
    referenced,
)

# ---------------------------------------------------------------------------- fault wrappers


class SilentFault:
    """Permanently crashed or silent-Byzantine validator.

    Implements the `Process` protocol: every input is discarded and no proposals, votes,
    NewViews, intents, or timers are emitted. Up to `f` members per committee of size
    `n = 3f + 1` may be wrapped in `SilentFault`.
    """

    def __init__(self, inner: Process) -> None:
        self.inner = inner
        self.me: ValidatorId = inner.me

    def handle(self, now: float, inp: Input) -> list[Output]:
        return []


class TargetedFault:
    """Selective Byzantine fault wrapper around an honest `Node` or `Process`.

    Supports dropping specific message classes (`Propose`, `Vote`, `NewView`, `Intent`),
    dropping proposals/NewViews on views matching `drop_views`, withholding transition-attempt
    QCs formed as a single collector (`withhold_collector=True`), and suppressing proposals at
    boundary views (`withhold_boundary_proposals=True`).
    """

    def __init__(
        self,
        inner: Process,
        *,
        node: Node | None = None,
        drop_propose: bool = False,
        drop_vote: bool = False,
        drop_newview: bool = False,
        drop_intent: bool = False,
        withhold_collector: bool = False,
        withhold_boundary_proposals: bool = False,
        drop_views: Callable[[int], bool] | None = None,
    ) -> None:
        self.inner = inner
        self.me: ValidatorId = inner.me
        if node is not None:
            self.node: Node | None = node
        elif isinstance(inner, Node):
            self.node = inner
        elif isinstance(inner, IntentSynchroniser):
            self.node = inner.node
        else:
            self.node = None

        self.drop_propose = drop_propose
        self.drop_vote = drop_vote
        self.drop_newview = drop_newview
        self.drop_intent = drop_intent
        self.withhold_collector = withhold_collector
        self.withhold_boundary_proposals = withhold_boundary_proposals
        self._drop_views = drop_views

        # Attempt digests whose QC this validator formed and withheld as collector.
        self._withheld_attempts: set[Digest] = set()
        # Epochs for which this validator withheld its activating attempt QC.
        self._withheld_epochs: set[int] = set()
        # (epoch, view) pairs where this validator suppressed a boundary/dropped proposal.
        self._suppressed_led: set[tuple[int, int]] = set()

    def handle(self, now: float, inp: Input) -> list[Output]:
        raw = self.inner.handle(now, inp)
        kept: list[Output] = []
        for out in raw:
            if not self._should_drop(out):
                kept.append(out)
        return kept

    def _should_drop(self, output: Output) -> bool:
        node = self.node
        match output:
            case FormedQC(qc) if self.withhold_collector and node is not None:
                if qc.digest in node.tree and node.tree.is_attempt(qc.digest):
                    self._withheld_attempts.add(qc.digest)
                    target_epoch = node.tree.tgt(qc.digest)
                    self._withheld_epochs.add(target_epoch)
                    self._suppressed_led.add((target_epoch, qc.view + 1))
                    return True
                return False

            case Activated(epoch) if self.withhold_collector and epoch in self._withheld_epochs:
                return True

            case EnteredView(epoch, view) if (
                self.withhold_collector and (epoch, view) in self._suppressed_led
            ):
                return True

            case Broadcast(Propose(block)):
                if self.drop_propose:
                    return True
                if block.justif is not None and self.withhold_collector:
                    if any(d in self._withheld_attempts for d in referenced(block.justif)):
                        if node is not None:
                            epoch = node.tree.tgt(node.tree.qc_of(block.justif).digest)
                            self._suppressed_led.add((epoch, block.view))
                        return True
                if self._drop_views is not None and self._drop_views(block.view):
                    if node is not None and block.justif is not None:
                        epoch = node.tree.tgt(node.tree.qc_of(block.justif).digest)
                        self._suppressed_led.add((epoch, block.view))
                    return True
                if self.withhold_boundary_proposals and node is not None and block.justif is not None:
                    parent = node.tree.qc_of(block.justif).digest
                    src_epoch = node.tree.tgt(parent)
                    height = node.tree.height(parent) + 1
                    snap_h = snapshot_height(block.estart, node.tree.rules.minlen)
                    if src_epoch != block.tgt or height > snap_h:
                        self._suppressed_led.add((src_epoch, block.view))
                        return True
                return False

            case Send(_, Vote()):
                return self.drop_vote

            case Send(_, NewView(view=view, qc=qc)):
                if self.drop_newview:
                    return True
                if self.withhold_collector and qc.digest in self._withheld_attempts:
                    return True
                if node is not None and qc.digest in node.tree:
                    epoch = node.tree.tgt(qc.digest)
                    if (epoch, view) in self._suppressed_led:
                        return True
                if self._drop_views is not None and self._drop_views(view):
                    return True
                return False

            case Send(_, Intent(epoch=epoch)):
                if self.drop_intent:
                    return True
                if self.withhold_collector and epoch in self._withheld_epochs:
                    return True
                return False

            case _:
                return False


# ---------------------------------------------------------------------------- placement helpers


def check_bft_bound(pools: Sequence[Committee], faulty: frozenset[ValidatorId]) -> None:
    """Verify that every committee pool has at most `f = (n - 1) // 3` faulty members."""
    for idx, pool in enumerate(pools):
        count = sum(1 for member in pool.members if member in faulty)
        if count > pool.f:
            raise ValueError(
                f"pool {idx} (n={pool.n}, f={pool.f}) has {count} faulty members; exceeds BFT bound f={pool.f}"
            )


def _take_leaders(pool: Committee, views: Sequence[int], count: int) -> list[ValidatorId]:
    picked: list[ValidatorId] = []
    seen: set[ValidatorId] = set()
    for view in views:
        if len(picked) >= count:
            break
        leader = pool.leader(view)
        if leader not in seen:
            seen.add(leader)
            picked.append(leader)
    return picked


def worst_case_faulty(
    pools: Sequence[Committee],
    *,
    attempt_view: int,
    minlen: int,
) -> frozenset[ValidatorId]:
    """Select `f` Byzantine validators per committee placed at the worst boundary positions.

    - Outgoing pools (`idx % 2 == 0`): leaders of `attempt_view` and consecutive views up to `f`.
    - Incoming pools (`idx % 2 == 1`): the collector `leader(attempt_view + 1)` and consecutive
      incoming leaders up to `f`.
    """
    if minlen < 3:
        raise ValueError(f"minlen must be >= 3, got {minlen}")
    if attempt_view < 1:
        raise ValueError(f"attempt_view must be >= 1, got {attempt_view}")

    selected: set[ValidatorId] = set()
    for idx, pool in enumerate(pools):
        start_view = attempt_view if idx % 2 == 0 else attempt_view + 1
        views = [start_view + k for k in range(pool.n)]
        selected.update(_take_leaders(pool, views, pool.f))

    faulty = frozenset(selected)
    check_bft_bound(pools, faulty)
    return faulty


def incoming_collector_faulty(
    pools: Sequence[Committee],
    *,
    attempt_view: int,
) -> frozenset[ValidatorId]:
    """Select `f` Byzantine validators only in incoming pools, starting at `leader(attempt_view + 1)`.

    Leaves outgoing pools (`idx % 2 == 0`) completely honest so the first transition attempt
    occurs cleanly at `attempt_view` and targets the Byzantine incoming collector directly.
    """
    if attempt_view < 1:
        raise ValueError(f"attempt_view must be >= 1, got {attempt_view}")

    selected: set[ValidatorId] = set()
    for idx, pool in enumerate(pools):
        if idx % 2 == 1:
            views = [attempt_view + 1 + k for k in range(pool.n)]
            selected.update(_take_leaders(pool, views, pool.f))

    faulty = frozenset(selected)
    check_bft_bound(pools, faulty)
    return faulty


def collector_aligned_faulty(
    pools: Sequence[Committee],
    *,
    minlen: int,
) -> frozenset[ValidatorId]:
    """Select `<= f` Byzantine validators per committee aligned with the retry period.

    Under round-robin rotation with `n % 4 == 0` (including `n = 4, f = 1` and `n = 16, f = 5`),
    a stride-4 placement uses `n // 4 <= f` silent validators per pool so that:
    - every transition attempt from epoch 0 lands on a view `v` whose incoming single collector
      `Leader_in(v + 1)` is Byzantine; and
    - outgoing retry views hit a silent leader at `v + 2`, forcing the next attempt onto
      `v + 4 ≡ v (mod 4)`, locking `t-1c` indefinitely while `torch` activates on attempt 1.

    For other committee sizes, places `f` Byzantine incoming collectors at stride 2 from the
    first attempt's collector to block `f` consecutive `t-1c` retry attempts.
    """
    if minlen < 3:
        raise ValueError(f"minlen must be >= 3, got {minlen}")

    selected: set[ValidatorId] = set()
    even_m = minlen % 2 == 0
    for idx, pool in enumerate(pools):
        if pool.n % 4 == 0 and pool.n // 4 <= pool.f:
            count = pool.n // 4
            if idx % 2 == 0:
                base = 3 if even_m else 4
            else:
                base = 2 if even_m else 3
            views = [base + 4 * k for k in range(count)]
            selected.update(_take_leaders(pool, views, count))
        elif idx % 2 == 1:
            first_collector_view = minlen
            views = [first_collector_view + 2 * k for k in range(pool.n)]
            selected.update(_take_leaders(pool, views, pool.f))

    faulty = frozenset(selected)
    check_bft_bound(pools, faulty)
    return faulty


def random_faulty(pools: Sequence[Committee], *, seed: int) -> frozenset[ValidatorId]:
    """Deterministically select `f` distinct faulty validators from each pool."""
    rng = random.Random(seed)
    selected: set[ValidatorId] = set()
    for pool in pools:
        selected.update(rng.sample(pool.members, pool.f))
    faulty = frozenset(selected)
    check_bft_bound(pools, faulty)
    return faulty


# ---------------------------------------------------------------------------- timed driver


def run_with_byzantine(
    config: Config,
    faulty: frozenset[ValidatorId],
    *,
    target_handoffs: int,
    warmup_handoffs: int = 1,
    max_views: int = 200,
    fault_factory: Callable[[Node], Process] | None = None,
    observers: Sequence[Observer] = (),
) -> tuple[list[BlockTraceRow], list[HandoffRow], float, int]:
    """Run `config` with `faulty` validators wrapped in `SilentFault` (or `fault_factory`).

    Attaches `Invariants` strictly to honest nodes (`node.me not in faulty`), attaches
    `TraceCollector` and `Watchdog`, wraps honest nodes in `IntentSynchroniser` (when
    `config.sync == "intent"`), and runs until `warmup_handoffs + target_handoffs` handoffs
    complete (or raises `LivenessStall` / `InvariantViolation`).

    Returns `(block_rows, handoff_rows, sim_time, steps)`.
    """
    if target_handoffs < 1:
        raise ValueError(f"target_handoffs must be >= 1, got {target_handoffs}")
    if warmup_handoffs < 0:
        raise ValueError(f"warmup_handoffs must be >= 0, got {warmup_handoffs}")
    if max_views < 1:
        raise ValueError(f"max_views must be >= 1, got {max_views}")

    workload = Workload(config.rate, config.capacity)
    gamma = make_gamma(config)
    nodes: list[Node]
    match config.protocol:
        case "b0":
            committee = Committee(tuple(range(config.n)))
            check_bft_bound((committee,), faulty)
            nodes = [static_node(me, committee, payload=workload.payload) for me in committee.members]
        case "torch" | "b1" | "t-1c":
            assert isinstance(gamma, PoolGamma)
            check_bft_bound(gamma.pools, faulty)
            nodes = [
                torch_node(me, GENESIS, config.rules, gamma, payload=workload.payload)
                for pool in gamma.pools
                for me in pool.members
            ]
        case _:
            raise ValueError(f"unknown protocol {config.protocol!r}")

    honest_nodes = [node for node in nodes if node.me not in faulty]

    delay, max_delta = make_delay(config)
    eff_delta = max(config.delta, max_delta)
    max_silence = max(500.0 * eff_delta, 10.0 * config.cap)

    collector = TraceCollector(GENESIS, config.rules, gamma=gamma)
    invariants = Invariants(GENESIS, config.rules)
    watchdog = Watchdog(GENESIS, config.rules, max_views=max_views, max_silence=max_silence)

    all_observers: list[Observer] = [collector, invariants, watchdog, *observers]
    for obs in all_observers:
        if isinstance(obs, Invariants):
            obs.attach(honest_nodes)

    fails = failed_views(config.seed, config.p) if config.p > 0.0 else None
    slow = 3.0 * config.tau if config.slow is None else config.slow
    make_fault: Callable[[Node], Process] = SilentFault if fault_factory is None else fault_factory

    processes: list[Process] = []
    for node in nodes:
        if node.me in faulty:
            processes.append(make_fault(node))
            continue
        inner: Process = FailedLeader(node, fails, config.failure) if fails is not None else node
        if config.sync == "intent":
            processes.append(
                IntentSynchroniser(inner, node, tau=config.tau, slow=slow, beta=config.beta, cap=config.cap)
            )
        else:
            processes.append(inner)

    network = Network(delay)
    if config.sync == "intent":
        engine = Engine(processes, network, None, all_observers)
    else:

        def pacemaker() -> BackoffPacemaker:
            return BackoffPacemaker(config.tau, config.beta, config.cap)

        engine = Engine(processes, network, pacemaker, all_observers)

    total_needed = warmup_handoffs + target_handoffs
    minlen_int = int(config.minlen) if math.isfinite(config.minlen) else 10
    sim_limit = (total_needed + 20) * minlen_int * max(50.0 * eff_delta, 20.0 * config.tau)

    if config.protocol == "b0":
        target_height = (total_needed + 2) * minlen_int + 5
        engine.run_until(lambda: collector.finalised_height() >= target_height, limit=sim_limit)
    else:
        engine.run_until(lambda: collector.completed_handoffs() >= total_needed + 1, limit=sim_limit)

    watchdog.check_end(engine.now)
    return collector.block_rows(), collector.handoff_rows(), engine.now, engine.steps
