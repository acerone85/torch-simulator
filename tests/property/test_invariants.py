"""Random schedules with the invariants on: the M2 completion test.

A schedule is a function of the drawn seed: link delays jitter in (0, delta], and each view
fails with probability p, in either form of §5. The invariants of §9 are checked at every
step of every run; a violation raises and fails the example, and hypothesis shrinks it.

n = 4 with M = 3 and M = 4, as the build order (design §12) asks. Progress is asserted only
at p = 0; liveness under failures is M3's question.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from tests.timed.runs import run
from torchsim.run import Config
from torchsim.sim.faults import Form

FORMS: tuple[Form, ...] = ("withhold", "mute")


@settings(max_examples=50, deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    minlen=st.sampled_from([3, 4]),
    p=st.sampled_from([0.0, 0.1, 0.3]),
    form=st.sampled_from(FORMS),
    protocol=st.sampled_from(["torch", "b1"]),
)
def test_invariants_hold_on_random_schedules(
    seed: int, minlen: int, p: float, form: Form, protocol: str
) -> None:
    config = Config(
        protocol,
        n=4,
        minlen=minlen,
        seed=seed,
        p=p,
        failure=form,
        jitter=True,
        rate=20.0,
        until=240.0,
    )
    _, blocks, _, _ = run(config)  # the invariants of §9 are on and raise on a violation

    if p == 0.0:
        # With no failures every view certifies a block: the chain finalises steadily and
        # the committee rotates with every epoch.
        final = blocks.final()
        assert len(final) >= 100
        assert final[-1].src >= 20
