"""Torch with minlen = infinity never hands off, and then it is static FHS."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.timed.runs import run
from torchsim.rules import INFINITY
from torchsim.run import Config


# With tau = 8 delta no view times out. With tau = 1.5 delta every view can.
@pytest.mark.parametrize("tau", [8.0, 1.5])
def test_torch_without_handoffs_matches_static_fhs(tau: float) -> None:
    b0 = Config("b0", n=4, tau=tau, rate=7.0, capacity=20, until=200.0)
    torch = replace(b0, protocol="torch", minlen=INFINITY, pools=1)

    static_engine, static_blocks, static_trace, static_steps = run(b0)
    torch_engine, torch_blocks, torch_trace, _ = run(torch)

    # The overlay adds one note, for the instance it creates at the start.
    rows = [row for row in torch_trace.rows if row[2] != ("Activated", 0)]
    assert len(rows) == len(torch_trace.rows) - 4
    assert rows == static_trace.rows
    assert torch_blocks.records == static_blocks.records
    assert torch_engine.network.sent == static_engine.network.sent

    assert len(static_blocks.final()) > 20
    assert bool(static_steps.timed_out()) == (tau == 1.5)
