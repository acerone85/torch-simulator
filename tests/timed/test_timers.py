"""The pacemaker and the timers the engine sets from it."""

from __future__ import annotations

from tests.timed.runs import run
from torchsim.fhs import EnteredView
from torchsim.node import Timeout
from torchsim.pacemaker import BackoffPacemaker
from torchsim.run import Config


def test_the_timer_doubles_on_each_timeout_and_resets_on_a_certificate() -> None:
    p = BackoffPacemaker(tau=3.0, beta=2.0, cap=20.0)
    assert p.duration(EnteredView(0, 1, timeout=False)) == 3.0
    assert p.duration(EnteredView(0, 2, timeout=True)) == 6.0
    assert p.duration(EnteredView(0, 3, timeout=True)) == 12.0
    assert p.duration(EnteredView(0, 4, timeout=True)) == 20.0  # the cap
    assert p.duration(EnteredView(0, 5, timeout=False)) == 3.0
    assert p.duration(EnteredView(0, 6, timeout=True)) == 6.0


def test_each_instance_has_its_own_backoff() -> None:
    p = BackoffPacemaker(tau=3.0)
    assert p.duration(EnteredView(0, 5, timeout=True)) == 6.0
    assert p.duration(EnteredView(1, 6, timeout=False)) == 3.0
    assert p.duration(EnteredView(0, 6, timeout=True)) == 12.0
    assert p.duration(EnteredView(1, 7, timeout=True)) == 6.0


def test_a_timer_shorter_than_a_view_fires_and_the_chain_still_grows() -> None:
    # A view needs 2 delta and the timer runs for 1.5 (testing BackoffPacemaker directly).
    _, blocks, _, steps = run(Config("b0", n=4, tau=1.5, until=200.0, sync="backoff"))
    nodes = [0, 1, 2, 3]

    # Every node leaves view 1 at 1.5 and sets the timer of view 2 to 3.
    first = [(now, node) for now, node, note in steps.timed_out() if note.view == 2]
    assert first == [(1.5, node) for node in nodes]
    assert [(now, node) for now, node, t in steps.inputs(Timeout) if t.view == 2] == [(4.5, node) for node in nodes]

    # The timer of a view the node has left does nothing.
    stale = [
        (now, node, inp)
        for now, node, inp, outputs in steps.rows
        if isinstance(inp, Timeout) and not outputs
    ]
    assert stale

    final = blocks.final()
    assert len(final) > 20
    assert [r.height for r in final] == list(range(1, len(final) + 1))
