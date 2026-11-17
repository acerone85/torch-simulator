"""Helpers for the timed runs."""

from __future__ import annotations

from collections.abc import Sequence

from torchsim.chain import GENESIS
from torchsim.fhs import EnteredView
from torchsim.node import Input, Output
from torchsim.run import Config, simulate
from torchsim.sim.engine import Engine
from torchsim.sim.observer import Blocks, Invariants, Trace
from torchsim.types import ValidatorId


class Steps:
    """Every step of a run, as the engine showed it."""

    def __init__(self) -> None:
        self.rows: list[tuple[float, ValidatorId, Input, tuple[Output, ...]]] = []

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        self.rows.append((now, node, inp, tuple(outputs)))

    def inputs[T](self, kind: type[T]) -> list[tuple[float, ValidatorId, T]]:
        return [(now, node, inp) for now, node, inp, _ in self.rows if isinstance(inp, kind)]

    def outputs[T](self, kind: type[T]) -> list[tuple[float, ValidatorId, T]]:
        return [(now, node, o) for now, node, _, outputs in self.rows for o in outputs if isinstance(o, kind)]

    def timed_out(self) -> list[tuple[float, ValidatorId, EnteredView]]:
        """The views entered by timeout."""
        return [row for row in self.outputs(EnteredView) if row[2].timeout]


def run(config: Config) -> tuple[Engine, Blocks, Trace, Steps]:
    """Run `config` with the invariants of §9 on: a violation fails the test."""
    blocks, trace, steps = Blocks(GENESIS, config.rules), Trace(), Steps()
    invariants = Invariants(GENESIS, config.rules)
    return simulate(config, blocks, trace, steps, invariants), blocks, trace, steps
