"""A run does not depend on the interpreter's hash seed."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[2]


def trace_digest(seed: int, *args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "torchsim.run", "--digest", *args],
        cwd=SIM,
        env={**os.environ, "PYTHONHASHSEED": str(seed)},
        capture_output=True,
        text=True,
        check=True,
    )
    (line,) = [line for line in done.stdout.splitlines() if line.startswith("trace")]
    return line.split()[1]


@pytest.mark.parametrize("tau", ["8", "1.5"])
def test_two_hash_seeds_give_the_same_trace(tau: str) -> None:
    args = ("--protocol", "torch", "--n", "4", "--minlen", "4", "--views", "100", "--tau", tau)
    assert trace_digest(1, *args) == trace_digest(2, *args)
