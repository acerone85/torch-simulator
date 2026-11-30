"""One timed run from a config.

    uv run python -m torchsim.run --protocol torch --n 4 --minlen 4 --views 50
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from torchsim.chain import GENESIS
from torchsim.gamma import Committee, Gamma, PoolGamma
from torchsim.node import Node, static_node, torch_node
from torchsim.pacemaker import BackoffPacemaker
from torchsim.rules import INFINITY, Rules
from torchsim.sim.accounting import MessageAccountant, SizeModel
from torchsim.sim.engine import Engine
from torchsim.sim.faults import FailedLeader, Form, failed_views
from torchsim.sim.network import ConstantDelay, DelayModel, JitterDelay, Network
from torchsim.sim.observer import Blocks, Invariants, Observer, Trace
from torchsim.sim.wan import aws_8region_delay
from torchsim.sim.workload import Workload
from torchsim.sync import IntentSynchroniser, Process

type SyncMode = Literal["intent", "backoff"]
type DelayKind = Literal["constant", "jitter", "aws8", "cloudping_archive"]


@dataclass(frozen=True, slots=True)
class Config:
    """`protocol` is "torch", "b1" (Torch with `payload_above_snapshot` false, the
    finality-gated baseline) or "b0" (static FHS). A committee has `n` members. Torch and B1
    rotate over `pools` disjoint pools of n validators, all of which run the overlay; b0 has
    one committee and ignores `minlen` and `pools`. Times are in one unit, that of `delta`.

    `seed` keys the common random numbers. Each view fails with probability `p`, in the form
    `failure` (design §5). With `jitter`, a link delay is drawn in (0, delta] instead of the
    constant delta. `sync` selects the quorum-gated intent synchroniser ("intent", default)
    or private exponential-backoff timers ("backoff")."""

    protocol: str
    n: int
    minlen: float = INFINITY
    pools: int = 2
    delta: float = 1.0
    tau: float = 8.0
    slow: float | None = None
    beta: float = 2.0
    cap: float = 512.0
    rate: float = INFINITY
    capacity: int = 100
    until: float = 100.0
    seed: int = 0
    p: float = 0.0
    failure: Form = "withhold"
    jitter: bool = False
    delay_mode: DelayKind = "constant"
    jitter_frac: float = 0.1
    sync: SyncMode = "intent"
    payload_interval: float = 0.0
    qc_evidence_finality: bool = False

    @property
    def rules(self) -> Rules:
        return replace(self._protocol_rules(), payload_interval=self.payload_interval)

    def _protocol_rules(self) -> Rules:
        match self.protocol:
            case "b0":
                return Rules(minlen=INFINITY)
            case "finality-gated":
                return Rules(minlen=self.minlen, payload_above_snapshot=False, handoff="finality-gated")
            case "b1":
                return Rules(minlen=self.minlen, payload_above_snapshot=False)
            case "t-1c":
                return Rules(minlen=self.minlen, boundary_fanout=False)
            case "torch":
                return Rules(minlen=self.minlen)
            case _:
                raise ValueError(f"unknown protocol {self.protocol!r}")


def make_gamma(config: Config) -> Gamma:
    """The committee derivation function for `config`."""
    n = config.n
    match config.protocol:
        case "b0":
            return PoolGamma((Committee(tuple(range(n))),))
        case "torch" | "b1" | "t-1c" | "finality-gated":
            pools = tuple(Committee(tuple(range(j * n, (j + 1) * n))) for j in range(config.pools))
            return PoolGamma(pools)
        case _:
            raise ValueError(f"unknown protocol {config.protocol!r}")


def make_delay(config: Config) -> tuple[DelayModel, float]:
    """Build the configured delay model and return `(model, max_delta)`."""
    if config.delay_mode == "cloudping_archive":
        from torchsim.sim.wan import archived_cloudping_delay
        archive_wan = archived_cloudping_delay(config.seed, jitter_frac=config.jitter_frac, pool_size=config.n)
        return archive_wan, archive_wan.max_delay
    if config.delay_mode == "aws8":
        wan = aws_8region_delay(config.seed, jitter_frac=config.jitter_frac, pool_size=config.n)
        return wan, wan.max_delay
    if config.delay_mode == "jitter" or config.jitter:
        return JitterDelay(config.delta, config.seed), config.delta
    return ConstantDelay(config.delta), config.delta


def build(
    config: Config,
    observers: Sequence[Observer] = (),
    *,
    accountant: MessageAccountant | None = None,
) -> Engine:
    workload = Workload(config.rate, config.capacity)
    n = config.n
    gamma = make_gamma(config)
    nodes: list[Node]
    match config.protocol:
        case "b0":
            committee = Committee(tuple(range(n)))
            nodes = [static_node(me, committee, payload=workload.payload, rules=config.rules) for me in committee.members]
        case "torch" | "b1" | "t-1c" | "finality-gated":
            assert isinstance(gamma, PoolGamma)
            nodes = [
                make_rotating_node(me, config, gamma, workload)
                for pool in gamma.pools
                for me in pool.members
            ]
        case _:
            raise ValueError(f"unknown protocol {config.protocol!r}")

    # The invariant checker reads the honest nodes' state (§9), never a fault wrapper's.
    for observer in observers:
        if isinstance(observer, Invariants):
            observer.attach(nodes)

    processes: Sequence[Process] = nodes
    if config.p > 0.0:
        fails = failed_views(config.seed, config.p)
        processes = [FailedLeader(node, fails, config.failure) for node in nodes]

    delay, _ = make_delay(config)
    network = Network(delay, accountant=accountant)

    if config.sync == "intent":
        slow = 3.0 * config.tau if config.slow is None else config.slow
        processes = [
            IntentSynchroniser(proc, node, tau=config.tau, slow=slow, beta=config.beta, cap=config.cap)
            for proc, node in zip(processes, nodes, strict=True)
        ]
        return Engine(processes, network, None, observers)

    def pacemaker() -> BackoffPacemaker:
        return BackoffPacemaker(config.tau, config.beta, config.cap)

    return Engine(processes, network, pacemaker, observers)


def make_rotating_node(me: int, config: Config, gamma: Gamma, workload: Workload) -> Node:
    if config.protocol == "finality-gated":
        from torchsim.finality_gated import finality_gated_node
        return finality_gated_node(me, config.rules, gamma, payload=workload.payload)
    return torch_node(me, GENESIS, config.rules, gamma, payload=workload.payload)


def make_accountant(config: Config, size_model: SizeModel | None = None) -> MessageAccountant:
    """Create a per-view accountant; Finality-gated comparisons report network send totals."""
    if config.protocol == "finality-gated":
        raise ValueError("Finality-gated resets views: use epoch-aware send totals from its comparison runner")
    return MessageAccountant(GENESIS, config.rules, make_gamma(config), config.n, size_model=size_model)


def simulate(config: Config, *observers: Observer) -> Engine:
    """Run `config` to its end and return the engine."""
    engine = build(config, observers)
    engine.run(config.until)
    return engine


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--protocol", choices=("torch", "b1", "b0", "t-1c", "finality-gated"), required=True)
    parser.add_argument("--n", type=int, required=True, help="committee size")
    parser.add_argument("--minlen", type=int, help="M; no handoffs if omitted")
    parser.add_argument("--pools", type=int, default=2)
    parser.add_argument("--tau", type=float, default=8.0, help="base timer, in delta")
    parser.add_argument("--rate", type=float, default=INFINITY, help="transactions per delta")
    parser.add_argument("--payload-interval-ms", type=float, default=0.0)
    parser.add_argument("--capacity", type=int, default=100, help="transactions per block")
    parser.add_argument("--views", type=int, required=True, help="run for this many good views")
    parser.add_argument("--seed", type=int, default=0, help="keys the common random numbers")
    parser.add_argument("--p", type=float, default=0.0, help="view-failure probability")
    parser.add_argument("--failure", choices=("withhold", "mute"), default="withhold")
    parser.add_argument("--jitter", action="store_true", help="link delays in (0, delta]")
    parser.add_argument("--digest", action="store_true", help="print a digest of the full trace")
    args = parser.parse_args(argv)

    config = Config(
        protocol=args.protocol,
        n=args.n,
        minlen=INFINITY if args.minlen is None else args.minlen,
        pools=args.pools,
        tau=args.tau,
        rate=args.rate,
        capacity=args.capacity,
        payload_interval=args.payload_interval_ms / 1000.0,
        until=2.0 * args.views,  # a good view lasts 2 delta
        seed=args.seed,
        p=args.p,
        failure=args.failure,
        jitter=args.jitter,
    )
    blocks, trace = Blocks(GENESIS, config.rules), Trace()
    invariants = Invariants(GENESIS, config.rules)
    started = time.perf_counter()
    engine = simulate(config, blocks, invariants, *([trace] if args.digest else []))
    wall = time.perf_counter() - started

    final = blocks.final()
    print(f"nodes       {len(engine.nodes)}")
    print(f"steps       {engine.steps}  ({wall:.2f} s, {engine.steps / wall:,.0f} per second)")
    print(f"messages    {dict(sorted(engine.network.sent.items()))}")
    print(f"blocks      {len(blocks.records)} proposed, {len(final)} final")
    print(f"epochs      {1 + max((r.src for r in final), default=0)}")
    print(f"payload     {sum(r.payload for r in final)} transactions final")
    if args.digest:
        print(f"trace       {trace.digest()}")


if __name__ == "__main__":
    main()
