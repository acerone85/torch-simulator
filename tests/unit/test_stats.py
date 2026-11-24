"""Unit tests for statistical aggregation, analytic reference formulas, and TOML sweep configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from torchsim.sim.stats import (
    AnalyticHandoff,
    AnalyticOverhead,
    Summary,
    analytic_happy_path,
    analytic_overhead,
    median_ci,
    percentile,
)
from torchsim.sim.sweep_config import SweepSpec, effective_handoffs, load_sweep

EXPERIMENTS_DIR = Path(__file__).resolve().parents[2] / "experiments"


# ---------------------------------------------------------------------------- percentile & median_ci


def test_percentile_linear_interpolation() -> None:
    vals = [10.0, 20.0, 30.0, 40.0]
    assert percentile(vals, 0.0) == 10.0
    assert percentile(vals, 1.0) == 40.0
    assert percentile(vals, 0.5) == 25.0
    assert percentile(vals, 0.25) == pytest.approx(17.5)
    assert percentile([42.0], 0.5) == 42.0


def test_percentile_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        percentile([], 0.5)
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], -0.01)
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], 1.01)


def test_median_ci_deterministic_and_ordered() -> None:
    values = [12.0, 3.0, 9.0, 15.0, 4.0, 11.0, 8.0, 10.0, 6.0, 14.0, 7.0, 13.0]
    first = median_ci(values, seed=42, resamples=2000)
    second = median_ci(values, seed=42, resamples=2000)

    assert isinstance(first, Summary)
    assert first == second
    assert first.n == len(values)
    assert first.median == pytest.approx(9.5)
    assert first.mean == pytest.approx(sum(values) / len(values))
    assert first.ci_low <= first.median <= first.ci_high
    assert first.p5 <= first.median <= first.p95
    assert first.ci_low < first.ci_high


def test_median_ci_single_and_constant_inputs() -> None:
    single = median_ci([5.25])
    assert single == Summary(
        n=1,
        median=5.25,
        ci_low=5.25,
        ci_high=5.25,
        mean=5.25,
        p5=5.25,
        p95=5.25,
    )

    constant = median_ci([7.5, 7.5, 7.5, 7.5, 7.5])
    assert constant == Summary(
        n=5,
        median=7.5,
        ci_low=7.5,
        ci_high=7.5,
        mean=7.5,
        p5=7.5,
        p95=7.5,
    )


def test_median_ci_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        median_ci([])
    with pytest.raises(ValueError):
        median_ci([1.0, 2.0], resamples=0)
    with pytest.raises(ValueError):
        median_ci([1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError):
        median_ci([1.0, 2.0], alpha=1.0)


# ---------------------------------------------------------------------------- analytic reference formulas


def test_analytic_happy_path() -> None:
    ref = analytic_happy_path()
    assert set(ref) == {"b0", "b1", "torch"}
    assert ref["b0"] == AnalyticHandoff(
        protocol="b0",
        empty_blocks_per_handoff=0.0,
        payload_blocks_above_snapshot=1.0,
        attempt_finality_delay_views=2,
        stretch_finality_delay_views=2,
        extra_rounds=0,
    )
    assert ref["b1"] == AnalyticHandoff(
        protocol="b1",
        empty_blocks_per_handoff=1.0,
        payload_blocks_above_snapshot=0.0,
        attempt_finality_delay_views=3,
        stretch_finality_delay_views=4,
        extra_rounds=0,
    )
    assert ref["torch"] == AnalyticHandoff(
        protocol="torch",
        empty_blocks_per_handoff=0.0,
        payload_blocks_above_snapshot=1.0,
        attempt_finality_delay_views=3,
        stretch_finality_delay_views=4,
        extra_rounds=0,
    )


def test_analytic_overhead_n64_m100() -> None:
    ov = analytic_overhead(64, 100)
    assert ov == AnalyticOverhead(
        n=64,
        minlen=100,
        ordinary_committee_msgs=128,
        attempt_extra_votes=4032,
        attempt_total_votes=4096,
        peak_inbound_ordinary=65,
        peak_inbound_attempt=64,
        amortised_extra_votes_per_view=40.32,
    )


@pytest.mark.parametrize("n", [4, 16, 127, 256])
def test_analytic_overhead_scaling(n: int) -> None:
    ov = analytic_overhead(n, 100)
    assert ov.ordinary_committee_msgs == 2 * n
    assert ov.attempt_total_votes == n * n
    assert ov.attempt_extra_votes == n * (n - 1)
    assert ov.peak_inbound_ordinary == n + 1
    assert ov.peak_inbound_attempt == n
    assert ov.amortised_extra_votes_per_view == pytest.approx(n * (n - 1) / 100)


def test_analytic_overhead_invalid() -> None:
    with pytest.raises(ValueError):
        analytic_overhead(0, 100)
    with pytest.raises(ValueError):
        analytic_overhead(64, 0)


# ---------------------------------------------------------------------------- checked-in TOML configs


def test_load_e1_happy() -> None:
    spec = load_sweep(EXPERIMENTS_DIR / "e1_happy.toml")
    assert spec.name == "e1_happy"
    assert spec.protocols == ("b0", "b1", "torch")
    assert spec.n_values == (64,)
    assert spec.minlen_values == (100,)
    assert spec.p_values == (0.0,)
    assert spec.failures == ("withhold",)
    assert spec.loads == ("light", "saturated")
    assert spec.delay_mode == "aws8"
    assert spec.seeds == 30
    assert spec.warmup_handoffs == 5
    assert spec.measured_handoffs == 50
    assert spec.window == 20
    assert spec.handoff_budget_views is None
    assert effective_handoffs(spec, 100) == 50


def test_load_e2_epoch_length() -> None:
    spec = load_sweep(EXPERIMENTS_DIR / "e2_epoch_length.toml")
    assert spec.name == "e2_epoch_length"
    assert spec.protocols == ("b0", "b1", "torch")
    assert spec.n_values == (16,)
    assert spec.minlen_values == (10, 25, 50, 100, 250, 1000)
    assert spec.p_values == (0.0, 0.1)
    assert spec.failures == ("withhold",)
    assert spec.loads == ("saturated",)
    assert spec.delay_mode == "aws8"
    assert spec.seeds == 30
    assert spec.warmup_handoffs == 2
    assert spec.measured_handoffs == 30
    assert spec.handoff_budget_views == 5000

    assert effective_handoffs(spec, 10) == 30
    assert effective_handoffs(spec, 25) == 30
    assert effective_handoffs(spec, 50) == 30
    assert effective_handoffs(spec, 100) == 30
    assert effective_handoffs(spec, 250) == 20
    assert effective_handoffs(spec, 1000) == 5
    assert effective_handoffs(spec, 2000) == 5


def test_load_e3a_failures() -> None:
    spec = load_sweep(EXPERIMENTS_DIR / "e3a_failures.toml")
    assert spec.name == "e3a_failures"
    assert spec.protocols == ("b0", "b1", "torch")
    assert spec.n_values == (16,)
    assert spec.minlen_values == (20,)
    assert spec.p_values == (0.0, 0.05, 0.1, 0.2, 0.3)
    assert spec.failures == ("withhold", "mute")
    assert spec.loads == ("light", "saturated")
    assert spec.delay_mode == "aws8"
    assert spec.seeds == 30
    assert spec.warmup_handoffs == 5
    assert spec.measured_handoffs == 30
    assert spec.jitter_frac == 0.1
    assert spec.tau_factor == 8.0
    assert spec.capacity == 100
    assert spec.light_fraction == 0.3
    assert spec.max_views_per_handoff == 200


def test_load_e5_overhead() -> None:
    spec = load_sweep(EXPERIMENTS_DIR / "e5_overhead.toml")
    assert spec.name == "e5_overhead"
    assert spec.protocols == ("b0", "b1", "torch")
    assert spec.n_values == (4, 16, 64, 127, 256)
    assert spec.minlen_values == (100,)
    assert spec.p_values == (0.0,)
    assert spec.failures == ("withhold",)
    assert spec.loads == ("saturated",)
    assert spec.delay_mode == "constant"
    assert spec.seeds == 1
    assert spec.warmup_handoffs == 1
    assert spec.measured_handoffs == 5


# ---------------------------------------------------------------------------- sweep config validation errors


_BASE_TOML = """\
name = "sample"
description = "valid base config"
protocols = ["torch"]
n_values = [4]
minlen_values = [10]
p_values = [0.0]
failures = ["withhold"]
loads = ["saturated"]
delay_mode = "constant"
seeds = 1
warmup_handoffs = 1
measured_handoffs = 5
"""


@pytest.mark.parametrize(
    ("replace_line", "replacement"),
    [
        pytest.param('protocols = ["torch"]', 'protocols = ["unknown"]', id="invalid-protocol"),
        pytest.param("n_values = [4]", "n_values = [5]", id="n-not-3f-plus-1"),
        pytest.param("n_values = [4]", "n_values = [1]", id="n-below-4"),
        pytest.param("minlen_values = [10]", "minlen_values = [2]", id="minlen-below-3"),
        pytest.param("p_values = [0.0]", "p_values = [-0.1]", id="p-negative"),
        pytest.param("p_values = [0.0]", "p_values = [1.0]", id="p-equals-one"),
        pytest.param('failures = ["withhold"]', 'failures = ["crash"]', id="invalid-failure"),
        pytest.param('loads = ["saturated"]', 'loads = ["heavy"]', id="invalid-load"),
        pytest.param('delay_mode = "constant"', 'delay_mode = "wan"', id="invalid-delay-mode"),
        pytest.param("seeds = 1", "seeds = 0", id="zero-seeds"),
        pytest.param("seeds = 1", "seeds = true", id="bool-as-int"),
        pytest.param("measured_handoffs = 5", "measured_handoffs = 0", id="zero-measured-handoffs"),
        pytest.param('name = "sample"', 'name = "   "', id="blank-name"),
    ],
)
def test_load_sweep_rejects_invalid_values(tmp_path: Path, replace_line: str, replacement: str) -> None:
    cfg = tmp_path / "bad.toml"
    cfg.write_text(_BASE_TOML.replace(replace_line, replacement), encoding="utf-8")
    with pytest.raises(ValueError):
        load_sweep(cfg)


def test_load_sweep_rejects_unknown_and_missing_keys(tmp_path: Path) -> None:
    unknown_cfg = tmp_path / "unknown.toml"
    unknown_cfg.write_text(_BASE_TOML + "extra_key = 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown"):
        load_sweep(unknown_cfg)

    missing_cfg = tmp_path / "missing.toml"
    missing_cfg.write_text(_BASE_TOML.replace("seeds = 1\n", ""), encoding="utf-8")
    with pytest.raises(ValueError, match="seeds"):
        load_sweep(missing_cfg)


def test_effective_handoffs_rejects_small_minlen() -> None:
    spec = SweepSpec(
        name="s",
        description="d",
        protocols=("torch",),
        n_values=(4,),
        minlen_values=(10,),
        p_values=(0.0,),
        failures=("withhold",),
        loads=("saturated",),
        delay_mode="constant",
        seeds=1,
        warmup_handoffs=1,
        measured_handoffs=5,
        handoff_budget_views=100,
    )
    with pytest.raises(ValueError):
        effective_handoffs(spec, 2)
