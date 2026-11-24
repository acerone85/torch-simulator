"""Lookahead-gated fixed-boundary baseline B3(W) over pipelined Fast-HotStuff.

B3(W) keeps a fixed nominal epoch boundary at `H = estart + L - 1` (with epoch length `L = M`),
reads the incoming committee `C_{e+1}` from a deeper lookahead snapshot at height
`snap_W = estart + L - 2 - W`, and gates handoff on finality of `snap_W`:

- Happy path (`W >= 1`, finality lag <= W): `snap_W` already has a two-chain finality witness
  on the branch by the time the chain reaches `H`, so block `H` carries full payload and hands
  over immediately with 0 empty blocks and a committee exposure window of `W + 2` views.
- Sustained finality lag (> W): when the chain reaches `H` without a two-chain finality witness
  above `snap_W`, B3(W) cannot advance into epoch `e + 1` and emits payload-free stall/drain
  blocks (`payload = 0`) at heights `>= H` until a two-chain forms above `snap_W`.

Built directly on `Tree`, `fhs.Instance`, `torch.Overlay`, `IntentSynchroniser`, and
`ScheduledNetwork` without modifying core simulator modules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import time

from torchsim import torch
from torchsim.chain import GENESIS, Anchor, Tags, Tree, epoch_start, source_epoch
from torchsim.fhs import Payload
from torchsim.gamma import Committees, Gamma, PoolGamma
from torchsim.node import Node, no_payload, torch_node
from torchsim.rules import INFINITY, Rules
from torchsim.run import Config, DelayKind, make_delay, make_gamma
from torchsim.sim.engine import Engine
from torchsim.sim.observer import Invariants, Watchdog
from torchsim.sim.scheduler import ScheduledNetwork, ScheduleRule, alternating_burst_rules
from torchsim.sim.traces import BlockTraceRow, TraceCollector
from torchsim.sim.workload import Workload
from torchsim.sync import IntentSynchroniser, Process
from torchsim.types import Digest, ValidatorId


def b3_snapshot_height(estart: int, minlen: float, lookahead: int) -> float:
    """Height of the lookahead committee-derivation snapshot: `estart + L - 2 - W`."""
    return estart + minlen - 2 - lookahead


def b3_rules(minlen: int, lookahead: int) -> Rules:
    """Construct `Rules` for B3(W) with epoch length `minlen` and lookahead window `lookahead`."""
    if lookahead < 0:
        raise ValueError(f"lookahead W must be >= 0, got {lookahead}")
    if minlen < lookahead + 3:
        raise ValueError(
            f"B3(W) requires minlen >= W + 3 so snap_W >= estart + 1 (got minlen={minlen}, W={lookahead})"
        )
    return Rules(minlen=minlen, payload_above_snapshot=True, snapshot_offset=-lookahead)


class B3Tree(Tree):
    """Block tree implementing the lookahead-gated fixed-boundary transition rule B3(W).

    A block `B` extending `parent` at `height = height(parent) + 1` becomes a transition
    attempt (`tgt = src + 1`) if and only if:
    1. `height >= estart + L - 1` (at or above the fixed nominal boundary `H`),
    2. `parent ->qc B` (`view(B) == view(parent) + 1`, preserving FHS two-chain locking), and
    3. the lookahead snapshot at `snap_W = estart + L - 2 - W` is finalised on `B`'s branch
       (there exists a direct two-chain witness `X ->qc Y -> Z` on `root -> ... -> parent -> B`
       with `height(X) >= snap_W`, or `snap_W <= height(root)`).
    """

    def __init__(self, root: Anchor, rules: Rules, *, lookahead: int) -> None:
        if lookahead < 0:
            raise ValueError(f"lookahead W must be >= 0, got {lookahead}")
        if rules.minlen != INFINITY:
            if int(rules.minlen) < lookahead + 3:
                raise ValueError(
                    f"B3(W) requires minlen >= W + 3 (got minlen={rules.minlen}, W={lookahead})"
                )
            if rules.snapshot_offset != -lookahead:
                raise ValueError(
                    f"B3Tree requires rules.snapshot_offset == -lookahead "
                    f"(got snapshot_offset={rules.snapshot_offset}, W={lookahead})"
                )
        super().__init__(root, rules)
        self.lookahead = lookahead

    def snapshot_finalised(self, parent: Digest, estart: int) -> bool:
        """Whether `snap_W = estart + L - 2 - W` has a two-chain witness on `parent -> B`."""
        if self.rules.minlen == INFINITY:
            return False
        snap_h = int(b3_snapshot_height(estart, self.rules.minlen, self.lookahead))
        root_h = self.height(self.root)
        if snap_h <= root_h:
            return True

        # Walk Y from `parent` downwards. For Y == parent, Z is the candidate block B extending
        # `parent` (so X ->qc parent -> B directly finalises X). For strict ancestors Y of
        # `parent`, Z is Y's child on `parent`'s branch.
        y: Digest | None = parent
        while y is not None:
            x = self.parent(y)
            if x is None or self.height(x) < snap_h:
                return False
            if self.qc_link(x, y):
                return True
            y = x
        return False

    def derive_tags(self, parent: Digest, view: int) -> Tags:
        """Epoch tags for a B3(W) block proposed at `view` extending `parent`."""
        height = self.height(parent) + 1
        src = source_epoch(self.tgt(parent))
        estart = epoch_start(src, self.src(parent), self.estart(parent), height)
        qc_link = view == self.view(parent) + 1
        at_or_above_boundary = estart + self.rules.minlen - 1 <= height
        if at_or_above_boundary and qc_link and self.snapshot_finalised(parent, estart):
            tgt = src + 1
        else:
            tgt = src
        return Tags(src=src, tgt=tgt, estart=estart)


def b3_drain(payload: Payload) -> Payload:
    """Payload policy for B3(W): empty stall blocks at heights `>= H` while `snap_W` is unfinalised."""

    def gated(now: float, tree: Tree, parent: Digest, tags: Tags) -> int:
        if not isinstance(tree, B3Tree):
            raise TypeError("b3_drain requires a B3Tree")
        height = tree.height(parent) + 1
        if height >= tags.estart + tree.rules.minlen - 1 and not tree.snapshot_finalised(
            parent, tags.estart
        ):
            return 0
        return payload(now, tree, parent, tags)

    return gated


def b3_node(
    me: ValidatorId,
    root: Anchor,
    rules: Rules,
    gamma: Gamma,
    *,
    lookahead: int,
    payload: Payload = no_payload,
) -> Node:
    """Construct a validator node running lookahead-gated fixed-boundary B3(W)."""
    tree = B3Tree(root, rules, lookahead=lookahead)
    committees = Committees(tree, gamma)
    return Node(me, tree, committees, torch.Overlay(me, tree, committees, b3_drain(payload)))


@dataclass(frozen=True, slots=True)
class B3BurstResult:
    """Measured metrics for one timed burst or happy-path trial of `torch`, `b1`, or `b3(W)`."""

    protocol: str
    base_protocol: str
    lookahead: int
    n: int
    minlen: int
    seed: int
    delay_mode: str
    delta: float
    tau: float
    duration_s: float
    burst_offset: int
    burst_start_s: float
    burst_end_s: float
    delayed_messages: int
    derivation_snapshot_height: int
    derivation_snapshot_view: int
    nominal_boundary_height: int
    first_new_view: int
    exposure_window_views: int
    exposure_window_s: float
    empty_stall_blocks: int
    handoff_payload_blocks: int
    handoff_payload_tx: int
    total_boundary_blocks: int
    attempts_proposed: int
    first_new_final_lag_s: float
    post_gst_recovery_s: float
    wall_s: float


def protocol_label(base_protocol: str, lookahead: int) -> str:
    """Canonical display label for a protocol/lookahead pair."""
    if base_protocol == "b3":
        return f"b3({lookahead})"
    return base_protocol


def _make_rules_and_gamma(
    base_protocol: str,
    *,
    n: int,
    minlen: int,
    lookahead: int,
    pools: int = 2,
) -> tuple[Rules, PoolGamma]:
    gamma = make_gamma(Config(protocol="torch", n=n, minlen=minlen, pools=pools))
    assert isinstance(gamma, PoolGamma)
    match base_protocol:
        case "torch":
            if lookahead != 0:
                raise ValueError(f"torch requires lookahead=0, got {lookahead}")
            return Rules(minlen=minlen), gamma
        case "b1":
            if lookahead != 0:
                raise ValueError(f"b1 requires lookahead=0, got {lookahead}")
            return Rules(minlen=minlen, payload_above_snapshot=False), gamma
        case "b3":
            return b3_rules(minlen, lookahead), gamma
        case _:
            raise ValueError(f"unsupported protocol {base_protocol!r}; expected torch, b1, or b3")


def _build_engine(
    *,
    base_protocol: str,
    n: int,
    minlen: int,
    lookahead: int,
    seed: int,
    delay_mode: DelayKind,
    delta: float,
    tau: float,
    slow: float,
    cap: float,
    capacity: int,
    gst: float,
    schedule_rules: Sequence[ScheduleRule],
    max_views: int,
    max_silence: float,
) -> tuple[Engine, ScheduledNetwork, TraceCollector, Watchdog]:
    rules, gamma = _make_rules_and_gamma(
        base_protocol, n=n, minlen=minlen, lookahead=lookahead
    )
    workload = Workload(INFINITY, capacity)

    nodes: list[Node]
    if base_protocol == "b3":
        nodes = [
            b3_node(me, GENESIS, rules, gamma, lookahead=lookahead, payload=workload.payload)
            for pool in gamma.pools
            for me in pool.members
        ]
    else:
        nodes = [
            torch_node(me, GENESIS, rules, gamma, payload=workload.payload)
            for pool in gamma.pools
            for me in pool.members
        ]

    invariants = Invariants(GENESIS, rules)
    invariants.attach(nodes)
    watchdog = Watchdog(
        GENESIS,
        rules,
        max_views=max_views,
        gst=gst,
        max_silence=max_silence,
    )
    collector = TraceCollector(GENESIS, rules, gamma=gamma)
    delay_cfg = Config(
        protocol="torch",
        n=n,
        minlen=minlen,
        delta=delta,
        seed=seed,
        delay_mode=delay_mode,
    )
    delay, _ = make_delay(delay_cfg)
    network = ScheduledNetwork(delay, delta=delta, gst=gst, rules=schedule_rules)

    processes: list[Process] = [
        IntentSynchroniser(node, node, tau=tau, slow=slow, beta=2.0, cap=cap) for node in nodes
    ]
    engine = Engine(processes, network, None, (network, collector, invariants, watchdog))
    return engine, network, collector, watchdog


def _probe_block_certified(
    *,
    base_protocol: str,
    n: int,
    minlen: int,
    lookahead: int,
    seed: int,
    delay_mode: DelayKind,
    delta: float,
    tau: float,
    slow: float,
    cap: float,
    capacity: int,
    target_epoch: int,
    relative_offset: int,
) -> tuple[float, int, int]:
    """Run a fault-free probe to find `(certified_at, block_height, estart)` at `estart + relative_offset`."""
    if relative_offset < 0 or relative_offset >= minlen - 1:
        raise ValueError(
            f"burst_offset must satisfy 0 <= offset <= minlen - 2 (got {relative_offset}, minlen={minlen})"
        )
    engine, _, collector, watchdog = _build_engine(
        base_protocol=base_protocol,
        n=n,
        minlen=minlen,
        lookahead=lookahead,
        seed=seed,
        delay_mode=delay_mode,
        delta=delta,
        tau=tau,
        slow=slow,
        cap=cap,
        capacity=capacity,
        gst=0.0,
        schedule_rules=(),
        max_views=250,
        max_silence=max(200.0 * tau, 60.0),
    )

    def _find_target() -> BlockTraceRow | None:
        for b in collector.block_rows():
            if (
                b.src == target_epoch
                and b.height == b.estart + relative_offset
                and b.certified_at is not None
            ):
                return b
        return None

    limit = max(200.0 * tau, 120.0)
    engine.run_until(lambda: _find_target() is not None, limit=limit)
    watchdog.check_end(engine.now)
    hit = _find_target()
    if hit is None or hit.certified_at is None:
        raise RuntimeError(
            f"{protocol_label(base_protocol, lookahead)} probe failed to certify block at "
            f"epoch={target_epoch}, offset={relative_offset}"
        )
    return hit.certified_at, hit.height, hit.estart


def run_b3_burst(
    *,
    protocol: str,
    lookahead: int = 0,
    n: int = 4,
    minlen: int = 20,
    seed: int = 0,
    duration_s: float = 0.0,
    burst_offset: int | None = None,
    delay_mode: DelayKind = "aws8",
    delta_override: float = 0.1,
    tau_factor: float = 3.0,
    capacity: int = 100,
    target_epoch: int = 1,
) -> B3BurstResult:
    """Run one timed trial of `torch`, `b1`, or `b3(W)` with an optional finality-lag burst.

    If `burst_offset` is `None`, the burst starts when the protocol's own committee-derivation
    snapshot at relative height `minlen - 2 - W` (`W = lookahead` for `b3`, `0` for `torch`/`b1`)
    is certified. Otherwise the burst starts when relative height `estart + burst_offset` in
    `target_epoch` is certified.
    """
    t0 = time.perf_counter()
    effective_w = lookahead if protocol == "b3" else 0
    if protocol != "b3" and lookahead != 0:
        raise ValueError(f"protocol {protocol!r} expects lookahead=0, got {lookahead}")

    rel_offset = (minlen - 2 - effective_w) if burst_offset is None else burst_offset

    probe_cfg = Config(
        protocol="torch",
        n=n,
        minlen=minlen,
        delta=delta_override,
        seed=seed,
        delay_mode=delay_mode,
        capacity=capacity,
    )
    _, delta = make_delay(probe_cfg)
    tau = tau_factor * delta
    slow = 3.0 * tau
    cap = 64.0 * tau

    burst_start, _, estart = _probe_block_certified(
        base_protocol=protocol,
        n=n,
        minlen=minlen,
        lookahead=effective_w,
        seed=seed,
        delay_mode=delay_mode,
        delta=delta,
        tau=tau,
        slow=slow,
        cap=cap,
        capacity=capacity,
        target_epoch=target_epoch,
        relative_offset=rel_offset,
    )
    burst_end = burst_start + duration_s
    schedule_rules = alternating_burst_rules(burst_start, burst_end, n=n, committee_pools=2)

    max_views = max(250, int(duration_s / max(delta, 0.05)) + 200)
    max_silence = max(50.0 * tau, 30.0)
    engine, network, collector, watchdog = _build_engine(
        base_protocol=protocol,
        n=n,
        minlen=minlen,
        lookahead=effective_w,
        seed=seed,
        delay_mode=delay_mode,
        delta=delta,
        tau=tau,
        slow=slow,
        cap=cap,
        capacity=capacity,
        gst=burst_end,
        schedule_rules=schedule_rules,
        max_views=max_views,
        max_silence=max_silence,
    )

    limit = burst_end + max(100.0 * tau, 60.0)
    engine.run_until(
        lambda: any(
            h.epoch == target_epoch and h.first_new_final_at is not None
            for h in collector.handoff_rows()
        ),
        limit=limit,
    )
    watchdog.check_end(engine.now)

    handoff = next((h for h in collector.handoff_rows() if h.epoch == target_epoch), None)
    if (
        handoff is None
        or handoff.first_new_final_at is None
        or handoff.first_new_view is None
        or handoff.activation_first_at is None
    ):
        raise RuntimeError(
            f"{protocol_label(protocol, effective_w)} failed to finalise epoch {target_epoch} "
            f"handoff (seed={seed}, duration={duration_s}, offset={rel_offset})"
        )

    blocks = collector.block_rows()
    epoch_blocks = [b for b in blocks if b.src == target_epoch]
    nominal_boundary = estart + minlen - 1
    deriv_snap_h = int(b3_snapshot_height(estart, minlen, effective_w))

    deriv_snap_block = next(
        (b for b in epoch_blocks if b.on_final_chain and b.height == deriv_snap_h),
        None,
    )
    if deriv_snap_block is None:
        raise RuntimeError(
            f"missing on-final-chain derivation snapshot at height {deriv_snap_h} "
            f"for {protocol_label(protocol, effective_w)}"
        )

    boundary_final = [
        b for b in epoch_blocks if b.on_final_chain and b.height >= nominal_boundary
    ]
    empty_stall = sum(1 for b in boundary_final if b.payload == 0)
    payload_blocks = sum(1 for b in boundary_final if b.payload > 0)
    payload_tx = sum(b.payload for b in boundary_final)

    wall_s = time.perf_counter() - t0
    return B3BurstResult(
        protocol=protocol_label(protocol, effective_w),
        base_protocol=protocol,
        lookahead=effective_w,
        n=n,
        minlen=minlen,
        seed=seed,
        delay_mode=delay_mode,
        delta=delta,
        tau=tau,
        duration_s=duration_s,
        burst_offset=rel_offset,
        burst_start_s=burst_start,
        burst_end_s=burst_end,
        delayed_messages=network.delayed_count,
        derivation_snapshot_height=deriv_snap_h,
        derivation_snapshot_view=deriv_snap_block.view,
        nominal_boundary_height=nominal_boundary,
        first_new_view=handoff.first_new_view,
        exposure_window_views=handoff.first_new_view - deriv_snap_block.view,
        exposure_window_s=handoff.activation_first_at - deriv_snap_block.proposed_at,
        empty_stall_blocks=empty_stall,
        handoff_payload_blocks=payload_blocks,
        handoff_payload_tx=payload_tx,
        total_boundary_blocks=len(boundary_final),
        attempts_proposed=handoff.attempts_proposed,
        first_new_final_lag_s=handoff.first_new_final_at - burst_start,
        post_gst_recovery_s=handoff.first_new_final_at - burst_end,
        wall_s=wall_s,
    )
