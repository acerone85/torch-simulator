"""Unit tests for `experiments/build_extended_figures.py`."""

from __future__ import annotations

from collections.abc import Sequence
import csv
import importlib.util
import math
from pathlib import Path
import re
import sys
from typing import Protocol, cast

import pytest


class _BuildExtendedModule(Protocol):
    def build_all(self, results_dir: Path, out_dir: Path) -> list[Path]: ...

    def main(self, argv: Sequence[str] | None = None) -> None: ...


def _load_build_extended() -> _BuildExtendedModule:
    script_path = Path(__file__).resolve().parents[2] / "experiments" / "build_extended_figures.py"
    spec = importlib.util.spec_from_file_location("build_extended_figures", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return cast(_BuildExtendedModule, module)


build_ext: _BuildExtendedModule = _load_build_extended()

EXPECTED_FILES: tuple[str, ...] = (
    "fig_main_headline.csv",
    "fig_main_headline.tex",
    "fig_e3b_burst.csv",
    "fig_e3b_burst.tex",
    "fig_e4_byzantine.csv",
    "fig_e4_byzantine.tex",
)

FORBIDDEN_TOKEN_RE = re.compile(r"\b(?:NaN|nan|None|TBD|TODO|FIXME|PLACEHOLDER)\b")
BEGIN_RE = re.compile(r"\\begin\{([^}]+)\}")
END_RE = re.compile(r"\\end\{([^}]+)\}")
HSEP_RE = re.compile(r"horizontal sep=([0-9.]+)cm")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _e3a_row(
    protocol: str,
    p: float,
    failure: str,
    metric: str,
    med: float,
    lo: float | None = None,
    hi: float | None = None,
) -> dict[str, object]:
    low = med if lo is None else lo
    high = med if hi is None else hi
    return {
        "protocol": protocol,
        "n": 16,
        "minlen": 20,
        "p": p,
        "failure": failure,
        "load": "saturated",
        "metric": metric,
        "seeds": 10,
        "median": med,
        "ci_low": low,
        "ci_high": high,
        "mean": med,
        "p5": low,
        "p95": high,
    }


def _populate_synthetic_results(root: Path) -> None:
    """Create minimal but structurally faithful E3(a), E3(b), and E4 summary CSVs."""
    # --- E3(a)
    e3a_fields = [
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
    e3a_rows: list[dict[str, object]] = [
        _e3a_row("torch", 0.0, "withhold", "handoff_payload_blocks_per_handoff", 1.0),
        _e3a_row("b1", 0.0, "withhold", "handoff_payload_blocks_per_handoff", 0.0),
        _e3a_row("torch", 0.05, "withhold", "handoff_payload_blocks_per_handoff", 1.03, 1.0, 1.05),
        _e3a_row("torch", 0.05, "mute", "handoff_payload_blocks_per_handoff", 1.0, 1.0, 1.0),
        _e3a_row("b1", 0.05, "withhold", "handoff_payload_blocks_per_handoff", 0.0),
        _e3a_row("torch", 0.1, "withhold", "handoff_payload_blocks_per_handoff", 1.08, 1.04, 1.12),
        _e3a_row("torch", 0.1, "mute", "handoff_payload_blocks_per_handoff", 1.01, 1.0, 1.04),
        _e3a_row("b1", 0.1, "withhold", "handoff_payload_blocks_per_handoff", 0.0),
        _e3a_row("torch", 0.2, "withhold", "handoff_payload_blocks_per_handoff", 1.18, 1.14, 1.22),
        _e3a_row("torch", 0.2, "mute", "handoff_payload_blocks_per_handoff", 1.04, 1.0, 1.08),
        _e3a_row("b1", 0.2, "withhold", "handoff_payload_blocks_per_handoff", 0.0),
        _e3a_row("torch", 0.3, "withhold", "handoff_payload_blocks_per_handoff", 1.30, 1.25, 1.35),
        _e3a_row("torch", 0.3, "mute", "handoff_payload_blocks_per_handoff", 1.12, 1.08, 1.16),
        _e3a_row("b1", 0.3, "withhold", "handoff_payload_blocks_per_handoff", 0.0),
    ]
    _write_csv(root / "e3a_failures" / "summary.csv", e3a_fields, e3a_rows)

    # --- E3(b)
    e3b_fields = [
        "protocol",
        "n",
        "minlen",
        "delay_mode",
        "duration_s",
        "seeds",
        "handoff_payload_blocks_median",
        "handoff_payload_blocks_mean",
        "handoff_payload_tx_median",
        "handoff_payload_tx_ci_low",
        "handoff_payload_tx_ci_high",
        "handoff_payload_tx_mean",
        "surviving_stretch_blocks_median",
        "surviving_stretch_blocks_mean",
        "orphaned_burst_blocks_median",
        "orphaned_burst_blocks_mean",
        "empty_drain_blocks_median",
        "empty_drain_blocks_mean",
        "first_new_final_lag_s_median",
        "first_new_final_lag_s_ci_low",
        "first_new_final_lag_s_ci_high",
        "first_new_final_lag_s_mean",
        "post_gst_recovery_s_median",
        "delayed_messages_median",
    ]
    e3b_rows: list[dict[str, object]] = []
    for d_s, b0_b, t_b, t_str, orph in (
        (0.0, 1.0, 1.0, 0.0, 0.0),
        (1.0, 1.0, 1.0, 0.0, 0.0),
        (2.0, 2.0, 2.0, 1.0, 1.0),
        (5.0, 3.0, 3.0, 2.0, 2.0),
        (10.0, 5.0, 4.0, 3.0, 3.0),
        (30.0, 14.0, 11.0, 10.0, 10.0),
    ):
        for proto, pay_b, surv, emp in (
            ("b0", b0_b, b0_b - 1.0, 0.0),
            ("b1", 0.0, t_str, t_b),
            ("torch", t_b, t_str, 0.0),
        ):
            e3b_rows.append(
                {
                    "protocol": proto,
                    "n": 4,
                    "minlen": 10,
                    "delay_mode": "aws8",
                    "duration_s": d_s,
                    "seeds": 5,
                    "handoff_payload_blocks_median": pay_b,
                    "handoff_payload_blocks_mean": pay_b,
                    "handoff_payload_tx_median": 100.0 * pay_b,
                    "handoff_payload_tx_ci_low": 100.0 * pay_b,
                    "handoff_payload_tx_ci_high": 100.0 * pay_b,
                    "handoff_payload_tx_mean": 100.0 * pay_b,
                    "surviving_stretch_blocks_median": surv,
                    "surviving_stretch_blocks_mean": surv,
                    "orphaned_burst_blocks_median": orph,
                    "orphaned_burst_blocks_mean": orph,
                    "empty_drain_blocks_median": emp,
                    "empty_drain_blocks_mean": emp,
                    "first_new_final_lag_s_median": d_s + 0.23,
                    "first_new_final_lag_s_ci_low": d_s + 0.22,
                    "first_new_final_lag_s_ci_high": d_s + 0.24,
                    "first_new_final_lag_s_mean": d_s + 0.23,
                    "post_gst_recovery_s_median": 0.23,
                    "delayed_messages_median": 2.0 * d_s,
                }
            )
    _write_csv(root / "e3b_burst" / "summary.csv", e3b_fields, e3b_rows)

    # --- E4
    e4_fields = [
        "placement",
        "delay_mode",
        "n",
        "f",
        "minlen",
        "protocol",
        "runs",
        "stalled_runs",
        "stall_rate",
        "completed_handoffs_median",
        "rotation_latency_views_median",
        "rotation_latency_views_ci_low",
        "rotation_latency_views_ci_high",
        "rotation_latency_views_mean",
        "handoff_final_views_median",
        "handoff_final_views_mean",
        "activation_latency_time_median",
        "activation_latency_time_ci_low",
        "activation_latency_time_ci_high",
        "activation_latency_time_mean",
        "handoff_final_time_median",
        "handoff_final_time_ci_low",
        "handoff_final_time_ci_high",
        "handoff_final_time_mean",
        "attempts_per_handoff_median",
        "attempts_per_handoff_mean",
        "empty_blocks_per_handoff_median",
        "empty_blocks_per_handoff_mean",
        "payload_free_views_per_handoff_median",
        "payload_free_views_per_handoff_mean",
    ]

    def _e4_row(
        placement: str,
        n: int,
        f: int,
        proto: str,
        stalled: int,
        act: tuple[float, float, float] | None,
        fin: tuple[float, float, float] | None,
    ) -> dict[str, object]:
        runs = 15
        return {
            "placement": placement,
            "delay_mode": "aws8",
            "n": n,
            "f": f,
            "minlen": n,
            "protocol": proto,
            "runs": runs,
            "stalled_runs": stalled,
            "stall_rate": stalled / runs,
            "completed_handoffs_median": 0.0 if stalled == runs else 13.0,
            "rotation_latency_views_median": "" if act is None else 3.0,
            "rotation_latency_views_ci_low": "" if act is None else 2.5,
            "rotation_latency_views_ci_high": "" if act is None else 3.5,
            "rotation_latency_views_mean": "" if act is None else 3.0,
            "handoff_final_views_median": "" if fin is None else 6.0,
            "handoff_final_views_mean": "" if fin is None else 6.0,
            "activation_latency_time_median": "" if act is None else act[0],
            "activation_latency_time_ci_low": "" if act is None else act[1],
            "activation_latency_time_ci_high": "" if act is None else act[2],
            "activation_latency_time_mean": "" if act is None else act[0],
            "handoff_final_time_median": "" if fin is None else fin[0],
            "handoff_final_time_ci_low": "" if fin is None else fin[1],
            "handoff_final_time_ci_high": "" if fin is None else fin[2],
            "handoff_final_time_mean": "" if fin is None else fin[0],
            "attempts_per_handoff_median": "" if act is None else 1.0,
            "attempts_per_handoff_mean": "" if act is None else 1.0,
            "empty_blocks_per_handoff_median": "" if act is None else (1.0 if proto == "b1" else 0.0),
            "empty_blocks_per_handoff_mean": "" if act is None else (1.0 if proto == "b1" else 0.0),
            "payload_free_views_per_handoff_median": "" if act is None else 0.0,
            "payload_free_views_per_handoff_mean": "" if act is None else 0.0,
        }

    e4_rows: list[dict[str, object]] = [
        _e4_row("collector_lock", 4, 1, "torch", 0, (0.16, 0.15, 0.17), (2.75, 2.74, 2.76)),
        _e4_row("collector_lock", 4, 1, "b1", 0, (0.16, 0.15, 0.17), (2.75, 2.74, 2.76)),
        _e4_row("collector_lock", 4, 1, "t-1c", 15, None, None),
        _e4_row("collector_lock", 16, 5, "torch", 0, (0.39, 0.38, 0.40), (3.53, 3.52, 3.54)),
        _e4_row("collector_lock", 16, 5, "b1", 0, (0.39, 0.38, 0.40), (3.53, 3.52, 3.54)),
        _e4_row("collector_lock", 16, 5, "t-1c", 15, None, None),
        _e4_row("random", 4, 1, "torch", 0, (0.16, 0.15, 0.19), (2.82, 2.75, 5.05)),
        _e4_row("random", 4, 1, "b1", 0, (0.16, 0.15, 0.19), (2.82, 2.75, 5.05)),
        _e4_row("random", 4, 1, "t-1c", 4, (0.21, 0.17, 0.22), (4.88, 2.80, 5.15)),
        _e4_row("random", 16, 5, "torch", 0, (0.42, 0.40, 0.44), (8.51, 7.63, 13.56)),
        _e4_row("random", 16, 5, "b1", 0, (0.42, 0.40, 0.44), (8.51, 7.63, 13.56)),
        _e4_row("random", 16, 5, "t-1c", 0, (4.94, 0.53, 11.79), (13.58, 10.74, 18.17)),
        _e4_row("worst", 16, 5, "torch", 0, (0.50, 0.49, 0.51), (12.64, 12.63, 12.65)),
        _e4_row("worst", 16, 5, "b1", 0, (0.50, 0.49, 0.51), (12.64, 12.63, 12.65)),
        _e4_row("worst", 16, 5, "t-1c", 0, (10.70, 10.69, 10.71), (30.35, 30.34, 30.36)),
    ]
    _write_csv(root / "e4_byzantine" / "summary.csv", e4_fields, e4_rows)


def _assert_clean_outputs(out_dir: Path, expected: tuple[str, ...] = EXPECTED_FILES) -> None:
    for fname in expected:
        path = out_dir / fname
        assert path.is_file(), f"missing generated file: {path}"
        content = path.read_text(encoding="utf-8")
        assert content.strip(), f"empty generated file: {path}"
        assert not FORBIDDEN_TOKEN_RE.search(content), f"forbidden token found in {path}"
        assert "reviews/" not in content, f"unexpected reviews/ reference in {path}"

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
            for required_env in ("figure", "tikzpicture", "groupplot"):
                assert required_env in begins, f"missing \\begin{{{required_env}}} in {path}"
            assert sorted(begins) == sorted(ends), (
                f"unbalanced LaTeX environments in {path}: {begins} vs {ends}"
            )
            assert "\\caption{" in content and "\\label{" in content
            assert "\\usepackage{pgfplots}" in content
            assert "\\usepgfplotslibrary{groupplots}" in content
            m_sep = HSEP_RE.search(content)
            assert m_sep is not None and float(m_sep.group(1)) >= 1.35


def test_build_all_synthetic(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    out_dir = tmp_path / "figures"
    _populate_synthetic_results(results_dir)

    generated = build_ext.build_all(results_dir, out_dir)
    assert len(generated) == len(EXPECTED_FILES)
    _assert_clean_outputs(out_dir)

    # Verify E3(b) burst CSV values
    with (out_dir / "fig_e3b_burst.csv").open("r", encoding="utf-8", newline="") as fh:
        e3b_rows = list(csv.DictReader(fh))
    assert [r["duration_s"] for r in e3b_rows] == ["0", "1", "2", "5", "10", "30"]
    assert [float(r["torch_payload_blocks"]) for r in e3b_rows] == [1.0, 1.0, 2.0, 3.0, 4.0, 11.0]
    assert [float(r["b1_payload_blocks"]) for r in e3b_rows] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert [float(r["b1_empty_drain"]) for r in e3b_rows] == [1.0, 1.0, 2.0, 3.0, 4.0, 11.0]
    assert [float(r["torch_empty_drain"]) for r in e3b_rows] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert [float(r["torch_orphaned_blocks"]) for r in e3b_rows] == [0.0, 0.0, 1.0, 2.0, 3.0, 10.0]

    # Verify unified headline CSV covers both panels cleanly with zero blank cells
    with (out_dir / "fig_main_headline.csv").open("r", encoding="utf-8", newline="") as fh:
        hl_rows = list(csv.DictReader(fh))
    assert {r["panel"] for r in hl_rows} == {"e3a", "e3b"}
    assert all(val != "" for r in hl_rows for val in r.values())

    # Verify fixed xtick formatting in headline figure
    hl_tex = (out_dir / "fig_main_headline.tex").read_text(encoding="utf-8")
    assert "xticklabel style={/pgf/number format/fixed}" in hl_tex
    assert "symbolic x coords={0,1,2,5,10,30}" in hl_tex

    # Verify E4 CSV stall rates and slowdown ratios
    with (out_dir / "fig_e4_byzantine.csv").open("r", encoding="utf-8", newline="") as fh:
        e4_by_key = {(r["placement"], int(r["n"])): r for r in csv.DictReader(fh)}
    assert math.isclose(float(e4_by_key[("collector_lock", 4)]["t1c_stall_pct"]), 100.0)
    assert math.isclose(float(e4_by_key[("collector_lock", 16)]["t1c_stall_pct"]), 100.0)
    assert math.isclose(float(e4_by_key[("random", 4)]["t1c_stall_pct"]), 100.0 * 4 / 15, rel_tol=1e-4)
    for row in e4_by_key.values():
        assert float(row["torch_stall_pct"]) == 0.0
        assert float(row["b1_stall_pct"]) == 0.0
    assert math.isclose(
        float(e4_by_key[("worst", 16)]["t1c_vs_torch_act_ratio"]), 10.70 / 0.50, rel_tol=1e-3
    )
    assert math.isclose(
        float(e4_by_key[("worst", 16)]["t1c_vs_torch_final_ratio"]), 30.35 / 12.64, rel_tol=1e-3
    )

    e4_tex = (out_dir / "fig_e4_byzantine.tex").read_text(encoding="utf-8")
    assert "symbolic x coords={Random,Worst}" in e4_tex
    assert "symbolic x coords={Lock (n=4),Lock (n=16),Rand (n=4),Worst (n=16)}" in e4_tex


def test_partial_results_and_empty_raises(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_results"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        build_ext.build_all(empty_dir, tmp_path / "empty_out")

    # Populate only E4 and verify only fig_e4_byzantine.{csv,tex} are emitted
    full_dir = tmp_path / "full_tmp"
    _populate_synthetic_results(full_dir)

    only_e4 = tmp_path / "only_e4"
    (only_e4 / "e4_byzantine").mkdir(parents=True)
    (only_e4 / "e4_byzantine" / "summary.csv").write_text(
        (full_dir / "e4_byzantine" / "summary.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    e4_out = tmp_path / "e4_out"
    generated_e4 = build_ext.build_all(only_e4, e4_out)
    assert {p.name for p in generated_e4} == {"fig_e4_byzantine.csv", "fig_e4_byzantine.tex"}
    _assert_clean_outputs(e4_out, ("fig_e4_byzantine.csv", "fig_e4_byzantine.tex"))

    # Populate only E3(b) and verify only fig_e3b_burst.{csv,tex} are emitted (headline skipped)
    only_e3b = tmp_path / "only_e3b"
    (only_e3b / "e3b_burst").mkdir(parents=True)
    (only_e3b / "e3b_burst" / "summary.csv").write_text(
        (full_dir / "e3b_burst" / "summary.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    e3b_out = tmp_path / "e3b_out"
    generated_e3b = build_ext.build_all(only_e3b, e3b_out)
    assert {p.name for p in generated_e3b} == {"fig_e3b_burst.csv", "fig_e3b_burst.tex"}
    _assert_clean_outputs(e3b_out, ("fig_e3b_burst.csv", "fig_e3b_burst.tex"))


def test_cli_main_entrypoint(tmp_path: Path) -> None:
    results_dir = tmp_path / "cli_results"
    out_dir = tmp_path / "cli_figures"
    _populate_synthetic_results(results_dir)

    build_ext.main(["--results", str(results_dir), "--out", str(out_dir)])
    _assert_clean_outputs(out_dir)


def test_build_against_checked_in_results(tmp_path: Path) -> None:
    sim_root = Path(__file__).resolve().parents[2]
    results_dir = sim_root / "results"
    required = (
        results_dir / "e3a_failures" / "summary.csv",
        results_dir / "e3b_burst" / "summary.csv",
        results_dir / "e4_byzantine" / "summary.csv",
    )
    if not all(p.is_file() for p in required):
        pytest.skip("checked-in E3(a)/E3(b)/E4 summary CSVs not present")

    out_dir = tmp_path / "checked_in_extended_figures"
    generated = build_ext.build_all(results_dir, out_dir)
    assert len(generated) == len(EXPECTED_FILES)
    _assert_clean_outputs(out_dir)

    with (out_dir / "fig_e3b_burst.csv").open("r", encoding="utf-8", newline="") as fh:
        e3b_rows = list(csv.DictReader(fh))
    assert [r["duration_s"] for r in e3b_rows] == ["0", "1", "2", "5", "10", "30"]
    last_e3b = e3b_rows[-1]
    assert float(last_e3b["b0_payload_blocks"]) == 14.0
    assert float(last_e3b["torch_payload_blocks"]) == 11.0
    assert float(last_e3b["b1_payload_blocks"]) == 0.0
    assert float(last_e3b["torch_orphaned_blocks"]) == 10.0
    assert float(last_e3b["b1_empty_drain"]) == 11.0
    assert float(last_e3b["torch_empty_drain"]) == 0.0

    with (out_dir / "fig_e4_byzantine.csv").open("r", encoding="utf-8", newline="") as fh:
        e4_by_key = {(r["placement"], int(r["n"])): r for r in csv.DictReader(fh)}
    assert math.isclose(float(e4_by_key[("collector_lock", 4)]["t1c_stall_pct"]), 100.0)
    assert math.isclose(float(e4_by_key[("collector_lock", 16)]["t1c_stall_pct"]), 100.0)
    assert math.isclose(float(e4_by_key[("random", 4)]["t1c_stall_pct"]), 100.0 * 4 / 15, rel_tol=1e-3)
    assert float(e4_by_key[("random", 16)]["t1c_vs_torch_act_ratio"]) > 11.0
    assert float(e4_by_key[("worst", 16)]["t1c_vs_torch_act_ratio"]) > 21.0
    assert float(e4_by_key[("worst", 16)]["t1c_vs_torch_final_ratio"]) > 2.3
