"""Failed views (design §5): the two forms and what each one loses.

The scenario of §5 and §11: the view after the snapshot S fails, so the attempt it would
have carried is never proposed. Under `withhold` the failed leader's NewView still reports
QC(S), the next block is a churn block above S, and the epoch stretches by one block, which
Torch fills and B1 leaves empty. Under `mute` QC(S) is lost with the leader, the snapshot
height is proposed again on a rival branch, S is orphaned, and there is no stretch.

The tests inject the exact failed views; the seeded draw is tested separately.
"""

from __future__ import annotations

from collections.abc import Set

from tests.timed.runs import Steps, run
from torchsim.chain import GENESIS
from torchsim.gamma import Committee, PoolGamma
from torchsim.node import torch_node
from torchsim.pacemaker import BackoffPacemaker
from torchsim.run import Config
from torchsim.sim.engine import Engine
from torchsim.sim.faults import FailedLeader, Form, failed_views
from torchsim.sim.network import ConstantDelay, Network
from torchsim.sim.observer import Blocks, Invariants
from torchsim.sim.workload import Workload


def run_failing(
    protocol: str, failed: Set[int], form: Form, *, minlen: int = 4, until: float = 60.0
) -> tuple[Engine, Blocks, Steps]:
    """A timed run over two pools of four, with exactly `failed` as the failed views."""
    config = Config(protocol, n=4, minlen=minlen, until=until)
    workload = Workload(config.rate, config.capacity)
    pools = tuple(Committee(tuple(range(j * 4, (j + 1) * 4))) for j in range(2))
    nodes = [
        torch_node(me, GENESIS, config.rules, PoolGamma(pools), payload=workload.payload)
        for pool in pools
        for me in pool.members
    ]
    blocks, steps = Blocks(GENESIS, config.rules), Steps()
    invariants = Invariants(GENESIS, config.rules)
    invariants.attach(nodes)
    engine = Engine(
        [FailedLeader(node, failed.__contains__, form) for node in nodes],
        Network(ConstantDelay(config.delta)),
        lambda: BackoffPacemaker(config.tau, config.beta, config.cap),
        (blocks, steps, invariants),
    )
    engine.run(until)
    return engine, blocks, steps


# With M = 4 the snapshot S of epoch 0 sits at height 2, proposed at view 2, and the attempt
# would follow at view 3, height 3. View 3 fails.


def test_withhold_keeps_the_snapshots_qc_and_the_epoch_stretches() -> None:
    _, blocks, _ = run_failing("torch", {3}, "withhold")
    by_view = {r.view: r for r in blocks.records.values()}

    # The failed view carries no block: the proposal was discarded before it was sent.
    assert 3 not in by_view
    # QC(S) survives in the failed leader's NewView, so view 4 proposes a churn block above
    # S: the epoch stretches by one block, which Torch fills.
    churn = by_view[4]
    assert (churn.height, churn.src, churn.attempt, churn.payload) == (3, 0, False, 100)
    # The attempt follows at the next view, one height higher than in the happy path.
    attempt = by_view[5]
    assert (attempt.height, attempt.src, attempt.tgt, attempt.attempt) == (4, 0, 1, True)
    # S survives: the snapshot block proposed at view 2 is final.
    final = blocks.final()
    assert by_view[2].digest in {r.digest for r in final}
    assert churn.digest in {r.digest for r in final}


def test_mute_loses_the_snapshots_qc_and_the_height_is_proposed_again() -> None:
    _, blocks, _ = run_failing("torch", {3}, "mute")
    by_view = {r.view: r for r in blocks.records.values()}

    assert 3 not in by_view
    # QC(S) leaves with the muted leader: view 4 proposes a sibling of S at the same height,
    # and the epoch does not stretch.
    sibling = by_view[4]
    assert (sibling.height, sibling.src, sibling.attempt) == (2, 0, False)
    attempt = by_view[5]
    assert (attempt.height, attempt.src, attempt.tgt, attempt.attempt) == (3, 0, 1, True)
    # S is orphaned: the block proposed at view 2 is never final.
    assert by_view[2].digest not in {r.digest for r in blocks.final()}


def test_b1_leaves_the_stretch_block_empty() -> None:
    """The withhold scenario under B1: the stretch block Torch fills carries no payload,
    because it sits above the snapshot (§5: 'which Torch fills and B1 leaves empty')."""
    _, blocks, _ = run_failing("b1", {3}, "withhold")
    by_view = {r.view: r for r in blocks.records.values()}
    churn, attempt = by_view[4], by_view[5]
    assert (churn.height, churn.attempt, churn.payload) == (3, False, 0)
    assert (attempt.height, attempt.attempt, attempt.payload) == (4, True, 0)
    # The first block of the new epoch carries payload again.
    first = by_view[6]
    assert (first.src, first.estart, first.payload) == (1, 5, 100)


def test_failed_views_are_a_function_of_the_seed() -> None:
    fails = failed_views(seed=7, p=0.2)
    views = [v for v in range(1, 1001) if fails(v)]
    # The same seed draws the same views; another seed draws others; p = 0 draws none.
    assert views == [v for v in range(1, 1001) if failed_views(seed=7, p=0.2)(v)]
    assert views != [v for v in range(1, 1001) if failed_views(seed=8, p=0.2)(v)]
    assert 150 <= len(views) <= 250
    assert not any(failed_views(seed=7, p=0.0)(v) for v in range(1, 1001))


def test_a_run_with_faults_and_jitter_is_deterministic() -> None:
    config = Config("torch", n=4, minlen=4, seed=3, p=0.2, failure="mute", jitter=True, until=200.0)
    _, blocks_a, trace_a, _ = run(config)
    _, blocks_b, trace_b, _ = run(config)
    assert trace_a.digest() == trace_b.digest()
    assert blocks_a.records == blocks_b.records
    # The run makes progress through the failures. How much is M3's question.
    assert len(blocks_a.final()) >= 10
