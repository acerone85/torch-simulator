"""Unit tests for `experiments/build_figures.py` (Milestone M5)."""

from __future__ import annotations

import csv
import importlib.util
import math
from collections.abc import Sequence
from pathlib import Path
import re
import sys
from typing import Protocol, cast

import pytest


class _BuildFiguresModule(Protocol):
    def build_all(self, results_dir: Path, out_dir: Path) -> list[Path]: ...

    def main(self, argv: Sequence[str] | None = None) -> None: ...


def _load_build_figures() -> _BuildFiguresModule:
    script_path = Path(__file__).resolve().parents[2] / "experiments" / "build_figures.py"
    spec = importlib.util.spec_from_file_location("build_figures", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return cast(_BuildFiguresModule, module)


build_figures: _BuildFiguresModule = _load_build_figures()

EXPECTED_FILES: tuple[str, ...] = (
    "table_cost_per_handoff.csv",
    "table_cost_per_handoff.tex",
    "fig_e1_boundary.csv",
    "fig_e1_boundary.tex",
    "fig_e2_epoch_length.csv",
    "fig_e2_epoch_length.tex",
    "fig_e3a_failures.csv",
    "fig_e3a_failures.tex",
    "fig_e3a_latency.csv",
    "fig_e3a_latency.tex",
    "table_e5_overhead.csv",
    "table_e5_overhead.tex",
    "table_e6_shifted.csv",
    "table_e6_shifted.tex",
)

FORBIDDEN_TOKEN_RE = re.compile(r"\b(?:NaN|nan|TBD|TODO|FIXME|PLACEHOLDER)\b")
BEGIN_RE = re.compile(r"\\begin\{([^}]+)\}")
END_RE = re.compile(r"\\end\{([^}]+)\}")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _srow(
    protocol: str,
    n: int,
    minlen: int,
    p: float,
    failure: str,
    load: str,
    metric: str,
    med: float,
    lo: float | None = None,
    hi: float | None = None,
) -> dict[str, object]:
    low = med if lo is None else lo
    high = med if hi is None else hi
    return {
        "protocol": protocol,
        "n": n,
        "minlen": minlen,
        "p": p,
        "failure": failure,
        "load": load,
        "metric": metric,
        "seeds": 5,
        "median": med,
        "ci_low": low,
        "ci_high": high,
        "mean": med,
        "p5": low,
        "p95": high,
    }


def _populate_synthetic_results(root: Path) -> None:
    summary_fields = [
        "protocol",
        "n",
        "minlen",
        "p",
        "failure",
        "load",
        "metric",
        "seeds",
        "median",
        "ci_low",
        "ci_high",
        "mean",
        "p5",
        "p95",
    ]

    # --- E1 summary & boundary_profile
    e1_summary = [
        _srow("b0", 64, 100, 0.0, "withhold", "saturated", "empty_blocks_per_handoff", 0.0),
        _srow("b0", 64, 100, 0.0, "withhold", "saturated", "handoff_payload_blocks_per_handoff", 1.0),
        _srow("b0", 64, 100, 0.0, "withhold", "saturated", "attempt_finality_delay_views", 2.0),
        _srow("b0", 64, 100, 0.0, "withhold", "saturated", "ordinary_finality_delay_views", 2.0),
        _srow("b0", 64, 100, 0.0, "withhold", "saturated", "first_new_finality_delay_views", 2.0),
        _srow("b0", 64, 100, 0.0, "withhold", "light", "handoff_latency_mean", 0.42, 0.41, 0.43),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "empty_blocks_per_handoff", 1.0),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "handoff_payload_blocks_per_handoff", 0.0),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "attempt_finality_delay_views", 3.0),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "ordinary_finality_delay_views", 2.0),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "first_new_finality_delay_views", 2.0),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "rotation_latency_views", 2.0),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "rotation_latency_time", 0.30, 0.29, 0.31),
        _srow("b1", 64, 100, 0.0, "withhold", "saturated", "handoff_first_new_final_lag_time", 0.68, 0.67, 0.69),
        _srow("b1", 64, 100, 0.0, "withhold", "light", "handoff_latency_mean", 0.50, 0.49, 0.51),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "empty_blocks_per_handoff", 0.0),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "handoff_payload_blocks_per_handoff", 1.0),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "attempt_finality_delay_views", 3.0),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "ordinary_finality_delay_views", 2.0),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "first_new_finality_delay_views", 2.0),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "rotation_latency_views", 2.0),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "rotation_latency_time", 0.30, 0.29, 0.31),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "handoff_first_new_final_lag_time", 0.68, 0.67, 0.69),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "finalised_tx_per_view", 100.0),
        _srow("torch", 64, 100, 0.0, "withhold", "saturated", "finalised_tx_per_sec", 500.0),
        _srow("torch", 64, 100, 0.0, "withhold", "light", "handoff_latency_mean", 0.50, 0.49, 0.51),
    ]
    _write_csv(root / "e1_happy" / "summary.csv", summary_fields, e1_summary)

    boundary_fields = [
        "protocol",
        "load",
        "offset",
        "seeds",
        "payload_median",
        "payload_ci_low",
        "payload_ci_high",
        "delay_median",
        "delay_ci_low",
        "delay_ci_high",
        "latency_median",
        "latency_ci_low",
        "latency_ci_high",
    ]
    boundary_rows: list[dict[str, object]] = []
    for off in (-1, 0, 1, 2):
        for proto in ("b0", "b1", "torch"):
            sat_pay = 0.0 if (proto == "b1" and off == 1) else 100.0
            sat_del = 3.0 if (proto in ("b1", "torch") and off == 1) else 2.0
            boundary_rows.append(
                {
                    "protocol": proto,
                    "load": "saturated",
                    "offset": off,
                    "seeds": 5,
                    "payload_median": sat_pay,
                    "payload_ci_low": sat_pay,
                    "payload_ci_high": sat_pay,
                    "delay_median": sat_del,
                    "delay_ci_low": sat_del,
                    "delay_ci_high": sat_del,
                    "latency_median": "",
                    "latency_ci_low": "",
                    "latency_ci_high": "",
                }
            )
            lat: object = "" if (proto == "b1" and off == 1) else (0.59 if (proto == "torch" and off == 1) else 0.42)
            boundary_rows.append(
                {
                    "protocol": proto,
                    "load": "light",
                    "offset": off,
                    "seeds": 5,
                    "payload_median": 0.0 if (proto == "b1" and off == 1) else 30.0,
                    "payload_ci_low": 0.0 if (proto == "b1" and off == 1) else 29.0,
                    "payload_ci_high": 0.0 if (proto == "b1" and off == 1) else 31.0,
                    "delay_median": sat_del,
                    "delay_ci_low": sat_del,
                    "delay_ci_high": sat_del,
                    "latency_median": lat,
                    "latency_ci_low": lat,
                    "latency_ci_high": lat,
                }
            )
    _write_csv(root / "e1_happy" / "boundary_profile.csv", boundary_fields, boundary_rows)

    # --- E2 summary
    e2_summary: list[dict[str, object]] = []
    for m_val in (10, 50, 100):
        e2_summary.extend(
            [
                _srow("b1", 16, m_val, 0.0, "withhold", "saturated", "payload_overhead_vs_b0_view", 1.0 / m_val),
                _srow(
                    "b1",
                    16,
                    m_val,
                    0.1,
                    "withhold",
                    "saturated",
                    "payload_overhead_vs_b0_view",
                    1.05 / m_val,
                    1.0 / m_val,
                    1.1 / m_val,
                ),
                _srow("torch", 16, m_val, 0.0, "withhold", "saturated", "payload_overhead_vs_b0_view", 0.0),
                _srow("torch", 16, m_val, 0.1, "withhold", "saturated", "payload_overhead_vs_b0_view", -0.001, -0.002, 0.0005),
            ]
        )
    _write_csv(root / "e2_epoch_length" / "summary.csv", summary_fields, e2_summary)

    # --- E3(a) summary (p=0.0 has only withhold, just like sweep.py produces)
    e3a_summary: list[dict[str, object]] = [
        _srow("b0", 16, 20, 0.0, "withhold", "saturated", "empty_blocks_per_handoff", 0.0),
        _srow("b0", 16, 20, 0.0, "withhold", "saturated", "handoff_payload_blocks_per_handoff", 1.0),
        _srow("b0", 16, 20, 0.0, "withhold", "light", "handoff_latency_mean", 0.42, 0.41, 0.43),
        _srow("b1", 16, 20, 0.0, "withhold", "saturated", "empty_blocks_per_handoff", 1.0),
        _srow("b1", 16, 20, 0.0, "withhold", "saturated", "handoff_payload_blocks_per_handoff", 0.0),
        _srow("b1", 16, 20, 0.0, "withhold", "light", "handoff_latency_mean", 0.50, 0.49, 0.51),
        _srow("torch", 16, 20, 0.0, "withhold", "saturated", "empty_blocks_per_handoff", 0.0),
        _srow("torch", 16, 20, 0.0, "withhold", "saturated", "handoff_payload_blocks_per_handoff", 1.0),
        _srow("torch", 16, 20, 0.0, "withhold", "light", "handoff_latency_mean", 0.50, 0.49, 0.51),
    ]
    for fail, extra_blk, att_d, str_d, rot_v, rot_t, lag_t, lat_s in (
        ("withhold", 1.20, 4.10, 5.50, 2.90, 2.00, 6.20, 11.20),
        ("mute", 1.05, 4.50, 5.00, 2.80, 1.00, 5.60, 8.90),
    ):
        e3a_summary.extend(
            [
                _srow("b0", 16, 20, 0.2, fail, "saturated", "empty_blocks_per_handoff", 0.0),
                _srow("b0", 16, 20, 0.2, fail, "saturated", "handoff_payload_blocks_per_handoff", 1.0),
                _srow("b0", 16, 20, 0.2, fail, "saturated", "attempt_finality_delay_views", 2.8, 2.7, 2.9),
                _srow("b0", 16, 20, 0.2, fail, "saturated", "ordinary_finality_delay_views", 2.9, 2.8, 3.0),
                _srow("b0", 16, 20, 0.2, fail, "saturated", "first_new_finality_delay_views", 2.7, 2.6, 2.8),
                _srow("b0", 16, 20, 0.2, fail, "light", "handoff_latency_mean", lat_s - 0.5, lat_s - 1.0, lat_s),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "empty_blocks_per_handoff", extra_blk, extra_blk - 0.05, extra_blk + 0.05),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "handoff_payload_blocks_per_handoff", 0.0),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "attempt_finality_delay_views", att_d, att_d - 0.1, att_d + 0.1),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "stretch_finality_delay_views", str_d, str_d - 0.3, str_d + 0.3),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "ordinary_finality_delay_views", 2.85, 2.8, 2.9),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "first_new_finality_delay_views", 2.8, 2.7, 2.9),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "rotation_latency_views", rot_v, rot_v - 0.1, rot_v + 0.1),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "rotation_latency_time", rot_t, rot_t - 0.2, rot_t + 0.2),
                _srow("b1", 16, 20, 0.2, fail, "saturated", "handoff_first_new_final_lag_time", lag_t, lag_t - 0.4, lag_t + 0.4),
                _srow("b1", 16, 20, 0.2, fail, "light", "handoff_latency_mean", lat_s + 0.8, lat_s, lat_s + 1.5),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "empty_blocks_per_handoff", 0.0),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "handoff_payload_blocks_per_handoff", extra_blk, extra_blk - 0.05, extra_blk + 0.05),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "attempt_finality_delay_views", att_d, att_d - 0.1, att_d + 0.1),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "stretch_finality_delay_views", str_d, str_d - 0.3, str_d + 0.3),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "ordinary_finality_delay_views", 2.85, 2.8, 2.9),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "first_new_finality_delay_views", 2.8, 2.7, 2.9),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "rotation_latency_views", rot_v, rot_v - 0.1, rot_v + 0.1),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "rotation_latency_time", rot_t, rot_t - 0.2, rot_t + 0.2),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "handoff_first_new_final_lag_time", lag_t, lag_t - 0.4, lag_t + 0.4),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "finalised_tx_per_view", 75.0),
                _srow("torch", 16, 20, 0.2, fail, "saturated", "finalised_tx_per_sec", 50.0),
                _srow("torch", 16, 20, 0.2, fail, "light", "handoff_latency_mean", lat_s, lat_s - 1.0, lat_s + 1.0),
            ]
        )
    _write_csv(root / "e3a_failures" / "summary.csv", summary_fields, e3a_summary)

    # --- E5 overhead
    overhead_fields = [
        "protocol",
        "n",
        "minlen",
        "measured_ordinary_msgs",
        "analytic_ordinary_msgs",
        "measured_disseminate_msgs",
        "measured_attempt_votes",
        "analytic_attempt_votes",
        "measured_extra_votes",
        "analytic_extra_votes",
        "measured_peak_inbound_ordinary",
        "analytic_peak_inbound_ordinary",
        "measured_peak_inbound_attempt_votes",
        "analytic_peak_inbound_attempt_votes",
        "measured_amortised_extra_per_view",
        "analytic_amortised_extra_per_view",
        "measured_ordinary_bytes",
        "measured_attempt_vote_bytes",
    ]
    overhead_rows: list[dict[str, object]] = []
    for proto in ("b0", "b1", "torch"):
        for n_val in (4, 16, 64):
            is_b0 = proto == "b0"
            overhead_rows.append(
                {
                    "protocol": proto,
                    "n": n_val,
                    "minlen": 100,
                    "measured_ordinary_msgs": float(2 * n_val),
                    "analytic_ordinary_msgs": 2 * n_val,
                    "measured_disseminate_msgs": 0.0 if is_b0 else float(n_val),
                    "measured_attempt_votes": "" if is_b0 else float(n_val * n_val),
                    "analytic_attempt_votes": n_val * n_val,
                    "measured_extra_votes": "" if is_b0 else float(n_val * (n_val - 1)),
                    "analytic_extra_votes": n_val * (n_val - 1),
                    "measured_peak_inbound_ordinary": float(n_val + 1),
                    "analytic_peak_inbound_ordinary": n_val + 1,
                    "measured_peak_inbound_attempt_votes": "" if is_b0 else float(n_val),
                    "analytic_peak_inbound_attempt_votes": n_val,
                    "measured_amortised_extra_per_view": "" if is_b0 else (n_val * (n_val - 1)) / 100.0,
                    "analytic_amortised_extra_per_view": (n_val * (n_val - 1)) / 100.0,
                    "measured_ordinary_bytes": float(25_900 * n_val),
                    "measured_attempt_vote_bytes": "" if is_b0 else float(104 * n_val * n_val),
                }
            )
    _write_csv(root / "e5_overhead" / "overhead.csv", overhead_fields, overhead_rows)


def _assert_clean_outputs(out_dir: Path, expected: tuple[str, ...] = EXPECTED_FILES) -> None:
    for fname in expected:
        path = out_dir / fname
        assert path.is_file(), f"missing generated file: {path}"
        content = path.read_text(encoding="utf-8")
        assert content.strip(), f"empty generated file: {path}"
        assert not FORBIDDEN_TOKEN_RE.search(content), f"forbidden token found in {path}"

        if fname.endswith(".csv"):
            with path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                assert reader.fieldnames is not None and len(reader.fieldnames) >= 2
                rows = list(reader)
            assert rows, f"CSV has zero data rows: {path}"
            for row in rows:
                assert None not in row, f"extra columns in {path}: {row}"
                for val in row.values():
                    assert val is not None
        elif fname.endswith(".tex"):
            begins = BEGIN_RE.findall(content)
            ends = END_RE.findall(content)
            assert begins, f"no LaTeX environments in {path}"
            assert sorted(begins) == sorted(ends), f"unbalanced LaTeX environments in {path}: {begins} vs {ends}"
            assert "\\caption{" in content and "\\label{" in content


def test_build_all_synthetic(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "figures"
    _populate_synthetic_results(results_dir)

    generated = build_figures.build_all(results_dir, out_dir)
    assert len(generated) == len(EXPECTED_FILES)
    _assert_clean_outputs(out_dir)

    # Verify E2 analytic 1/M reference curve.
    with (out_dir / "fig_e2_epoch_length.csv").open("r", encoding="utf-8", newline="") as fh:
        e2_rows = list(csv.DictReader(fh))
    assert [int(r["minlen"]) for r in e2_rows] == [10, 50, 100]
    for r in e2_rows:
        m_val = int(r["minlen"])
        assert math.isclose(float(r["analytic_inv_m"]), 1.0 / m_val, rel_tol=1e-6)
        assert math.isclose(float(r["b1_p0_pct"]), 100.0 / m_val, rel_tol=1e-6)

    # Verify E3(a) mute curve inherits the p=0.0 baseline and error bars are non-negative.
    with (out_dir / "fig_e3a_failures.csv").open("r", encoding="utf-8", newline="") as fh:
        e3a_rows = list(csv.DictReader(fh))
    assert [float(r["p"]) for r in e3a_rows] == [0.0, 0.2]
    assert float(e3a_rows[0]["torch_payload_mute_med"]) == 1.0
    assert float(e3a_rows[0]["b1_empty_mute_med"]) == 1.0
    assert math.isclose(float(e3a_rows[1]["torch_payload_withhold_err_minus"]), 0.05, abs_tol=1e-5)
    assert math.isclose(float(e3a_rows[1]["torch_payload_withhold_err_plus"]), 0.05, abs_tol=1e-5)

    # Verify E5 communication counts.
    with (out_dir / "table_e5_overhead.csv").open("r", encoding="utf-8", newline="") as fh:
        e5_rows = list(csv.DictReader(fh))
    assert [int(r["n"]) for r in e5_rows] == [4, 16, 64]
    assert int(e5_rows[2]["extra_votes_measured"]) == 64 * 63
    assert math.isclose(float(e5_rows[2]["amortised_extra_per_view_measured"]), 40.32, rel_tol=1e-6)

    # Verify E6 shifted costs: T-deep adds +M views and M * (tx_per_view / tx_per_sec) seconds.
    with (out_dir / "table_e6_shifted.csv").open("r", encoding="utf-8", newline="") as fh:
        e6_rows = list(csv.DictReader(fh))
    happy_tdeep_act = next(
        r for r in e6_rows if r["section"] == "exposure_window" and r["scenario"] == "happy" and r["protocol"] == "t_deep" and r["item"] == "activation"
    )
    happy_tdeep_ret = next(
        r for r in e6_rows if r["section"] == "exposure_window" and r["scenario"] == "happy" and r["protocol"] == "t_deep" and r["item"] == "retirement"
    )
    # In synthetic E1: M=100, tx/view=100, tx/sec=500 -> 0.2 s/view -> +20.0 s for +100 views.
    assert math.isclose(float(happy_tdeep_act["views"]), 102.0, abs_tol=1e-6)
    assert math.isclose(float(happy_tdeep_act["time_s"]), 20.30, abs_tol=1e-6)
    assert math.isclose(float(happy_tdeep_ret["views"]), 104.0, abs_tol=1e-6)
    assert math.isclose(float(happy_tdeep_ret["time_s"]), 20.68, abs_tol=1e-6)

    # Verify E1 boundary offset +1 leaves B1 light latency blank (not NaN).
    with (out_dir / "fig_e1_boundary.csv").open("r", encoding="utf-8", newline="") as fh:
        b_rows = {int(r["offset"]): r for r in csv.DictReader(fh)}
    assert float(b_rows[1]["b1_sat_payload"]) == 0.0
    assert float(b_rows[1]["torch_sat_payload"]) == 100.0
    assert b_rows[1]["b1_light_latency"] == ""
    assert math.isclose(float(b_rows[1]["torch_light_latency"]), 0.59, abs_tol=1e-6)


def test_partial_results_skips_missing_and_empty_raises(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_results"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        build_figures.build_all(empty_dir, tmp_path / "empty_out")

    # Populate only E5 and verify only table_e5_overhead.{csv,tex} are emitted.
    partial_dir = tmp_path / "partial_results"
    full_tmp = tmp_path / "full_tmp"
    _populate_synthetic_results(full_tmp)
    (partial_dir / "e5_overhead").mkdir(parents=True)
    (partial_dir / "e5_overhead" / "overhead.csv").write_text(
        (full_tmp / "e5_overhead" / "overhead.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    partial_out = tmp_path / "partial_out"
    generated = build_figures.build_all(partial_dir, partial_out)
    assert {p.name for p in generated} == {"table_e5_overhead.csv", "table_e5_overhead.tex"}
    _assert_clean_outputs(partial_out, ("table_e5_overhead.csv", "table_e5_overhead.tex"))


def test_cli_main_entrypoint(tmp_path: Path) -> None:
    results_dir = tmp_path / "cli_results"
    out_dir = tmp_path / "cli_figures"
    _populate_synthetic_results(results_dir)

    build_figures.main(["--results", str(results_dir), "--out", str(out_dir)])
    _assert_clean_outputs(out_dir)


def test_build_against_checked_in_results(tmp_path: Path) -> None:
    sim_root = Path(__file__).resolve().parents[2]
    results_dir = sim_root / "results"
    if not (results_dir / "e1_happy" / "summary.csv").is_file():
        pytest.skip("checked-in sweep results not present")

    out_dir = tmp_path / "checked_in_figures"
    generated = build_figures.build_all(results_dir, out_dir)
    assert len(generated) == len(EXPECTED_FILES)
    _assert_clean_outputs(out_dir)

    with (out_dir / "fig_e1_boundary.csv").open("r", encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 41  # offsets -20..+20
    with (out_dir / "fig_e2_epoch_length.csv").open("r", encoding="utf-8", newline="") as fh:
        assert [int(r["minlen"]) for r in csv.DictReader(fh)] == [10, 25, 50, 100, 250, 1000]
    with (out_dir / "fig_e3a_failures.csv").open("r", encoding="utf-8", newline="") as fh:
        assert [float(r["p"]) for r in csv.DictReader(fh)] == [0.0, 0.05, 0.1, 0.2, 0.3]
    with (out_dir / "table_e5_overhead.csv").open("r", encoding="utf-8", newline="") as fh:
        e5_checked = {int(r["n"]): r for r in csv.DictReader(fh)}
    assert sorted(e5_checked) == [4, 16, 64, 127, 256]
    # Regression guard: digits=0 must preserve integer trailing zeros (not strip 103620 -> 10362).
    assert int(e5_checked[4]["ordinary_bytes_per_view"]) == 103620
    assert int(e5_checked[127]["ordinary_bytes_per_view"]) == 3291840
    # Regression guard: E3(a) snapshot rows are left blank (pooled under ordinary), not duplicated.
    with (out_dir / "table_e6_shifted.csv").open("r", encoding="utf-8", newline="") as fh:
        e6_checked = list(csv.DictReader(fh))
    e3a_snaps = [
        r for r in e6_checked if r["section"] == "finality_delay" and r["scenario"] != "happy" and r["item"] == "snapshot"
    ]
    assert e3a_snaps and all(r["views"] == "" for r in e3a_snaps)
