"""Timed tests for Experiment E8 (utilization sweep & post-burst backlog clearance).

Verifies:
1. At light utilization (`rho = 0.30`) on the happy path, Torch and B1 have identical
   handoff-window p95 submit-to-final latency (B1's first new-epoch block absorbs all
   displaced transactions without saturating).
2. At high utilization (`rho = 0.85`) on the happy path, B1's p95 handoff-recovery latency
   strictly exceeds Torch's due to N1 capacity spill into subsequent new-epoch blocks.
3. After a 10 s finality-lag burst at `rho = 0.75`, Torch finalises payload blocks during
   the burst, clears the post-burst backlog in strictly fewer full new-epoch blocks, and
   achieves strictly lower p95 submit-to-final latency than B1 over the identical arrival range.
4. `fig_e8_backlog.{csv,tex}` generates cleanly with balanced LaTeX environments, fixed tick
   formatting, generous panel spacing, and no NaN/placeholder tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
import csv
import importlib.util
import math
from pathlib import Path
import re
import sys
from typing import Any, Protocol, cast


class _RunE8Module(Protocol):
    BURST_DURATION_S: float
    BURST_MINLEN: int
    BURST_N: int
    BURST_TAU_FACTOR: float
    HAPPY_MINLEN: int
    HAPPY_N: int
    HAPPY_TAU_FACTOR: float
    BurstJob: type[Any]
    HappyJob: type[Any]

    def calibrate_b0_capacity(
        self,
        *,
        n: int,
        minlen: int,
        warmup: int = ...,
        measured: int = ...,
        tau_factor: float = ...,
        seeds: int = ...,
    ) -> float: ...

    def run_happy_single(self, job: Any) -> Any: ...

    def run_burst_single(self, job: Any) -> Any: ...

    def summarise_runs(self, runs: Sequence[Any]) -> list[Any]: ...

    def build_fig_e8_backlog(self, summaries: Sequence[Any], fig_out_dir: Path) -> tuple[Path, Path]: ...


def _load_e8_module() -> _RunE8Module:
    script_path = Path(__file__).resolve().parents[2] / "experiments" / "run_e8_load.py"
    spec = importlib.util.spec_from_file_location("run_e8_load", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return cast(_RunE8Module, module)


e8: _RunE8Module = _load_e8_module()

_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "NaN",
    "nan",
    "INF",
    "inf",
    "TODO",
    "FIXME",
    "TBD",
    "PLACEHOLDER",
)


def _check_balanced_latex(tex: str) -> None:
    """Assert balanced `\\begin{env}`/`\\end{env}` tags and braces in generated LaTeX."""
    stack: list[str] = []
    for match in re.finditer(r"\\(begin|end)\{([a-zA-Z*]+)\}", tex):
        kind, env = match.group(1), match.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            assert stack and stack[-1] == env, f"unmatched \\end{{{env}}} (stack={stack})"
            stack.pop()
    assert not stack, f"unclosed LaTeX environments: {stack}"

    depth = 0
    for i, ch in enumerate(tex):
        if i > 0 and tex[i - 1] == "\\":
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "closing brace without matching opening brace"
    assert depth == 0, f"unclosed braces in LaTeX (depth={depth})"


def test_happy_path_light_load_torch_matches_b1() -> None:
    """At rho = 0.30 (< 0.50), B1 absorbs displaced tx in N1 so p95 matches Torch."""
    mu = e8.calibrate_b0_capacity(
        n=e8.HAPPY_N,
        minlen=e8.HAPPY_MINLEN,
        warmup=2,
        measured=10,
        tau_factor=e8.HAPPY_TAU_FACTOR,
        seeds=2,
    )
    rho = 0.30
    rate = rho * mu

    torch_row = e8.run_happy_single(
        e8.HappyJob(protocol="torch", rho=rho, rate=rate, mu_calibrated=mu, seed=0, warmup=2, measured=10)
    )
    b1_row = e8.run_happy_single(
        e8.HappyJob(protocol="b1", rho=rho, rate=rate, mu_calibrated=mu, seed=0, warmup=2, measured=10)
    )

    assert torch_row.handoff_p95_s is not None and b1_row.handoff_p95_s is not None
    assert torch_row.handoff_mean_s is not None and b1_row.handoff_mean_s is not None
    assert torch_row.full_recovery_blocks_per_handoff == 0.0
    assert b1_row.full_recovery_blocks_per_handoff == 0.0
    assert math.isclose(b1_row.handoff_p95_s, torch_row.handoff_p95_s, rel_tol=1e-3, abs_tol=1e-3)
    assert math.isclose(b1_row.handoff_mean_s, torch_row.handoff_mean_s, rel_tol=1e-3, abs_tol=1e-3)


def test_happy_path_high_load_b1_spills_above_torch() -> None:
    """At rho = 0.85 (> 0.50), B1 saturates N1 and spills a multi-view wave above Torch."""
    mu = e8.calibrate_b0_capacity(
        n=e8.HAPPY_N,
        minlen=e8.HAPPY_MINLEN,
        warmup=2,
        measured=10,
        tau_factor=e8.HAPPY_TAU_FACTOR,
        seeds=2,
    )
    rho = 0.85
    rate = rho * mu

    torch_row = e8.run_happy_single(
        e8.HappyJob(protocol="torch", rho=rho, rate=rate, mu_calibrated=mu, seed=0, warmup=2, measured=10)
    )
    b1_row = e8.run_happy_single(
        e8.HappyJob(protocol="b1", rho=rho, rate=rate, mu_calibrated=mu, seed=0, warmup=2, measured=10)
    )

    assert torch_row.handoff_p95_s is not None and b1_row.handoff_p95_s is not None
    assert torch_row.handoff_mean_s is not None and b1_row.handoff_mean_s is not None
    assert b1_row.full_recovery_blocks_per_handoff is not None
    assert torch_row.full_recovery_blocks_per_handoff is not None

    # B1 saturates multiple recovery blocks per handoff while Torch does not.
    assert b1_row.full_recovery_blocks_per_handoff >= 3.0
    assert torch_row.full_recovery_blocks_per_handoff < 1.0
    assert b1_row.handoff_p95_s > torch_row.handoff_p95_s + 0.02
    assert b1_row.handoff_mean_s > torch_row.handoff_mean_s + 0.02


def test_post_burst_backlog_clearance_torch_beats_b1() -> None:
    """After a 10 s finality-lag burst at rho = 0.75, Torch drains faster with lower p95 than B1."""
    mu = e8.calibrate_b0_capacity(
        n=e8.BURST_N,
        minlen=e8.BURST_MINLEN,
        warmup=2,
        measured=10,
        tau_factor=e8.BURST_TAU_FACTOR,
        seeds=2,
    )
    rho = 0.75
    rate = rho * mu

    torch_row = e8.run_burst_single(
        e8.BurstJob(
            protocol="torch",
            rho=rho,
            rate=rate,
            mu_calibrated=mu,
            seed=0,
            duration_s=e8.BURST_DURATION_S,
        )
    )
    b1_row = e8.run_burst_single(
        e8.BurstJob(
            protocol="b1",
            rho=rho,
            rate=rate,
            mu_calibrated=mu,
            seed=0,
            duration_s=e8.BURST_DURATION_S,
        )
    )

    assert torch_row.burst_payload_blocks is not None and b1_row.burst_payload_blocks is not None
    assert torch_row.blocks_to_drain_backlog is not None and b1_row.blocks_to_drain_backlog is not None
    assert torch_row.drain_p95_s is not None and b1_row.drain_p95_s is not None
    assert torch_row.drain_mean_s is not None and b1_row.drain_mean_s is not None
    assert torch_row.drain_time_s is not None and b1_row.drain_time_s is not None

    assert b1_row.burst_payload_blocks == 0
    assert torch_row.burst_payload_blocks >= 1
    assert torch_row.blocks_to_drain_backlog < b1_row.blocks_to_drain_backlog
    assert torch_row.drain_time_s < b1_row.drain_time_s
    assert torch_row.drain_p95_s < b1_row.drain_p95_s
    assert torch_row.drain_mean_s < b1_row.drain_mean_s


def test_fig_e8_backlog_generation_clean(tmp_path: Path) -> None:
    """`fig_e8_backlog.{csv,tex}` emits balanced LaTeX, valid finite CSV rows, and no placeholders."""
    mu_happy = e8.calibrate_b0_capacity(
        n=e8.HAPPY_N,
        minlen=e8.HAPPY_MINLEN,
        warmup=2,
        measured=6,
        tau_factor=e8.HAPPY_TAU_FACTOR,
        seeds=1,
    )
    mu_burst = e8.calibrate_b0_capacity(
        n=e8.BURST_N,
        minlen=e8.BURST_MINLEN,
        warmup=2,
        measured=6,
        tau_factor=e8.BURST_TAU_FACTOR,
        seeds=1,
    )

    runs = []
    for rho in (0.30, 0.85):
        for proto in ("b0", "b1", "torch"):
            runs.append(
                e8.run_happy_single(
                    e8.HappyJob(
                        protocol=proto,
                        rho=rho,
                        rate=rho * mu_happy,
                        mu_calibrated=mu_happy,
                        seed=0,
                        warmup=2,
                        measured=6,
                    )
                )
            )
    for rho in (0.30, 0.75):
        for proto in ("b0", "b1", "torch"):
            runs.append(
                e8.run_burst_single(
                    e8.BurstJob(
                        protocol=proto,
                        rho=rho,
                        rate=rho * mu_burst,
                        mu_calibrated=mu_burst,
                        seed=0,
                        duration_s=5.0,
                        drain_horizon_s=30.0,
                    )
                )
            )

    summaries = e8.summarise_runs(runs)
    csv_path, tex_path = e8.build_fig_e8_backlog(summaries, tmp_path)

    assert csv_path.name == "fig_e8_backlog.csv" and csv_path.exists()
    assert tex_path.name == "fig_e8_backlog.tex" and tex_path.exists()

    csv_text = csv_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")

    # No NaN/inf/placeholder tokens in either artifact (word-boundary check).
    for token in _FORBIDDEN_TOKENS:
        pattern = re.compile(rf"\b{re.escape(token)}\b")
        assert not pattern.search(csv_text), f"forbidden token {token!r} in CSV"
        assert not pattern.search(tex_text), f"forbidden token {token!r} in TeX"

    # Every numeric cell in CSV parses as a finite float.
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    for row in rows:
        assert row["regime"] in ("happy", "burst")
        for key, val in row.items():
            if key == "regime":
                continue
            assert val != "", f"empty numeric cell for {key}"
            num = float(val)
            assert math.isfinite(num), f"non-finite value {val!r} for {key}"

    # LNCS pgfplots hygiene checks.
    _check_balanced_latex(tex_text)
    assert "\\usepackage{pgfplots}" in tex_text
    assert "\\usepgfplotslibrary{groupplots}" in tex_text
    sep_match = re.search(r"horizontal sep=([0-9.]+)cm", tex_text)
    assert sep_match is not None and float(sep_match.group(1)) >= 1.35
    assert "width=0.43\\textwidth" in tex_text
    assert "/pgf/number format/fixed" in tex_text
    assert "scaled y ticks=false" in tex_text
    assert "figures/fig_e8_backlog.csv" in tex_text
