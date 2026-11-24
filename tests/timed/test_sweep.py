"""End-to-end tests of the M4 sweep runner against the analytic predictions of §2."""

from __future__ import annotations

from pathlib import Path

from torchsim.sim.stats import analytic_happy_path, analytic_overhead
from torchsim.sim.sweep import build_overhead_table, run_sweep
from torchsim.sim.sweep_config import SweepSpec


def test_happy_path_sweep_matches_analytic_predictions(tmp_path: Path) -> None:
    spec = SweepSpec(
        name="e1_test_happy",
        description="Happy-path smoke check against analytic table",
        protocols=("b0", "b1", "torch"),
        n_values=(4,),
        minlen_values=(10,),
        p_values=(0.0,),
        failures=("withhold",),
        loads=("light", "saturated"),
        delay_mode="aws8",
        seeds=2,
        warmup_handoffs=1,
        measured_handoffs=6,
        window=4,
    )
    runs, summaries = run_sweep(spec, tmp_path, workers=1, record_profile=True)
    assert len(runs) == 12
    assert (tmp_path / "runs.csv").exists()
    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / "boundary_profile.csv").exists()
    assert (tmp_path / "metadata.json").exists()

    ana = analytic_happy_path()
    sat = {(r.protocol, r.seed): r for r in runs if r.load == "saturated"}
    light = {(r.protocol, r.seed): r for r in runs if r.load == "light"}

    for seed in (0, 1):
        # Saturated: capacity & empty blocks match analytic table exactly.
        assert sat["torch", seed].empty_blocks_per_handoff == ana["torch"].empty_blocks_per_handoff
        assert sat["torch", seed].handoff_payload_blocks_per_handoff == ana["torch"].payload_blocks_above_snapshot
        assert sat["b1", seed].empty_blocks_per_handoff == ana["b1"].empty_blocks_per_handoff
        assert sat["b1", seed].handoff_payload_blocks_per_handoff == ana["b1"].payload_blocks_above_snapshot
        # Finality delay of attempt: 3 views in Torch/B1 vs 2 views in B0.
        assert sat["torch", seed].attempt_finality_delay_views == ana["torch"].attempt_finality_delay_views
        assert sat["b1", seed].attempt_finality_delay_views == ana["b1"].attempt_finality_delay_views
        assert sat["b0", seed].attempt_finality_delay_views == ana["b0"].attempt_finality_delay_views
        # Light load: Torch and B1 have identical submit-to-final latency!
        t_lat = light["torch", seed].latency_mean
        b_lat = light["b1", seed].latency_mean
        assert t_lat is not None and b_lat is not None
        assert abs(t_lat - b_lat) < 1e-9
        t_hlat = light["torch", seed].handoff_latency_mean
        b_hlat = light["b1", seed].handoff_latency_mean
        assert t_hlat is not None and b_hlat is not None
        assert abs(t_hlat - b_hlat) < 1e-9

    assert summaries


def test_overhead_sweep_matches_analytic_e5_formulas(tmp_path: Path) -> None:
    spec = SweepSpec(
        name="e5_test_overhead",
        description="Overhead smoke check against analytic formulas",
        protocols=("b0", "torch"),
        n_values=(4, 16),
        minlen_values=(10,),
        p_values=(0.0,),
        failures=("withhold",),
        loads=("saturated",),
        delay_mode="constant",
        seeds=1,
        warmup_handoffs=1,
        measured_handoffs=3,
    )
    runs, _ = run_sweep(spec, tmp_path, workers=1, record_messages=True)
    assert (tmp_path / "overhead.csv").exists()
    table = build_overhead_table(runs)
    by_key = {(r.protocol, r.n): r for r in table}

    for n in (4, 16):
        ana = analytic_overhead(n, 10)
        t_row = by_key["torch", n]
        assert t_row.measured_ordinary_msgs == ana.ordinary_committee_msgs
        assert t_row.measured_attempt_votes == ana.attempt_total_votes
        assert t_row.measured_extra_votes == ana.attempt_extra_votes
        assert t_row.measured_peak_inbound_ordinary == ana.peak_inbound_ordinary
        assert t_row.measured_peak_inbound_attempt_votes == ana.peak_inbound_attempt
        assert t_row.measured_amortised_extra_per_view == ana.amortised_extra_votes_per_view


def test_failure_sweep_distinguishes_withhold_from_mute(tmp_path: Path) -> None:
    spec = SweepSpec(
        name="e3a_test_failures",
        description="Failure smoke check for withhold vs mute",
        protocols=("b1", "torch"),
        n_values=(4,),
        minlen_values=(8,),
        p_values=(0.2,),
        failures=("withhold", "mute"),
        loads=("saturated",),
        delay_mode="aws8",
        seeds=3,
        warmup_handoffs=1,
        measured_handoffs=10,
    )
    runs, _ = run_sweep(spec, tmp_path, workers=2)
    t_wh = [r for r in runs if r.protocol == "torch" and r.failure == "withhold"]
    b1_wh = [r for r in runs if r.protocol == "b1" and r.failure == "withhold"]
    t_mu = [r for r in runs if r.protocol == "torch" and r.failure == "mute"]

    # Under withhold, Torch gains > 1 payload block per handoff on average (stretch + attempt),
    # while B1 finalises 0 above snapshot.
    assert sum(r.handoff_payload_blocks_per_handoff for r in t_wh) / len(t_wh) > 1.0
    assert all(r.handoff_payload_blocks_per_handoff == 0.0 for r in b1_wh)
    # Under mute, Torch stretches less than under withhold.
    assert (
        sum(r.surviving_stretch_per_handoff for r in t_wh)
        >= sum(r.surviving_stretch_per_handoff for r in t_mu)
    )
