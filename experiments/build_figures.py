"""Generate pgfplots-ready summary CSVs and standalone LNCS LaTeX/pgfplots snippets.

    uv run python experiments/build_figures.py [--results results] [--out figures]

Reads sweep outputs from `<results>/{e1_happy,e2_epoch_length,e3a_failures,e5_overhead}/`,
gracefully skipping any missing experiment directory and raising `FileNotFoundError` only if
none of the expected experiment outputs are present. Uses Python 3.12+ standard library only.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys

# Allow direct invocation via `uv run python experiments/build_figures.py` from `sim/`.
_SIM_ROOT = Path(__file__).resolve().parent.parent
if str(_SIM_ROOT) not in sys.path:
    sys.path.insert(0, str(_SIM_ROOT))

from torchsim.sim.stats import analytic_happy_path, analytic_overhead  # noqa: E402

# ---------------------------------------------------------------------------- typed CSV records


@dataclass(frozen=True, slots=True)
class SummaryStat:
    """One aggregated metric row from `<experiment>/summary.csv`."""

    protocol: str
    n: int
    minlen: int
    p: float
    failure: str
    load: str
    metric: str
    seeds: int
    median: float
    ci_low: float
    ci_high: float
    mean: float
    p5: float
    p95: float


@dataclass(frozen=True, slots=True)
class BoundaryRow:
    """One row from `e1_happy/boundary_profile.csv`."""

    protocol: str
    load: str
    offset: int
    seeds: int
    payload_median: float
    payload_ci_low: float
    payload_ci_high: float
    delay_median: float
    delay_ci_low: float
    delay_ci_high: float
    latency_median: float | None
    latency_ci_low: float | None
    latency_ci_high: float | None


@dataclass(frozen=True, slots=True)
class OverheadRow:
    """One row from `e5_overhead/overhead.csv`."""

    protocol: str
    n: int
    minlen: int
    measured_ordinary_msgs: float
    analytic_ordinary_msgs: int
    measured_disseminate_msgs: float
    measured_attempt_votes: float | None
    analytic_attempt_votes: int
    measured_extra_votes: float | None
    analytic_extra_votes: int
    measured_peak_inbound_ordinary: float
    analytic_peak_inbound_ordinary: int
    measured_peak_inbound_attempt_votes: float | None
    analytic_peak_inbound_attempt_votes: int
    measured_amortised_extra_per_view: float | None
    analytic_amortised_extra_per_view: float
    measured_ordinary_bytes: float
    measured_attempt_vote_bytes: float | None


# ---------------------------------------------------------------------------- CSV readers & formatters


def _opt_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    val = float(s)
    if not math.isfinite(val):
        raise ValueError(f"non-finite numeric value in CSV: {raw!r}")
    return val


def _req_float(raw: str) -> float:
    val = _opt_float(raw)
    if val is None:
        raise ValueError("unexpected empty required float field")
    return val


def read_summary_csv(path: Path) -> list[SummaryStat]:
    """Read `<experiment>/summary.csv` into typed `SummaryStat` rows."""
    rows: list[SummaryStat] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                SummaryStat(
                    protocol=r["protocol"],
                    n=int(r["n"]),
                    minlen=int(r["minlen"]),
                    p=_req_float(r["p"]),
                    failure=r["failure"],
                    load=r["load"],
                    metric=r["metric"],
                    seeds=int(r["seeds"]),
                    median=_req_float(r["median"]),
                    ci_low=_req_float(r["ci_low"]),
                    ci_high=_req_float(r["ci_high"]),
                    mean=_req_float(r["mean"]),
                    p5=_req_float(r["p5"]),
                    p95=_req_float(r["p95"]),
                )
            )
    return rows


def read_boundary_csv(path: Path) -> list[BoundaryRow]:
    """Read `e1_happy/boundary_profile.csv` into typed `BoundaryRow` rows."""
    rows: list[BoundaryRow] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                BoundaryRow(
                    protocol=r["protocol"],
                    load=r["load"],
                    offset=int(r["offset"]),
                    seeds=int(r["seeds"]),
                    payload_median=_req_float(r["payload_median"]),
                    payload_ci_low=_req_float(r["payload_ci_low"]),
                    payload_ci_high=_req_float(r["payload_ci_high"]),
                    delay_median=_req_float(r["delay_median"]),
                    delay_ci_low=_req_float(r["delay_ci_low"]),
                    delay_ci_high=_req_float(r["delay_ci_high"]),
                    latency_median=_opt_float(r.get("latency_median")),
                    latency_ci_low=_opt_float(r.get("latency_ci_low")),
                    latency_ci_high=_opt_float(r.get("latency_ci_high")),
                )
            )
    return rows


def read_overhead_csv(path: Path) -> list[OverheadRow]:
    """Read `e5_overhead/overhead.csv` into typed `OverheadRow` rows."""
    rows: list[OverheadRow] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                OverheadRow(
                    protocol=r["protocol"],
                    n=int(r["n"]),
                    minlen=int(r["minlen"]),
                    measured_ordinary_msgs=_req_float(r["measured_ordinary_msgs"]),
                    analytic_ordinary_msgs=int(r["analytic_ordinary_msgs"]),
                    measured_disseminate_msgs=_req_float(r["measured_disseminate_msgs"]),
                    measured_attempt_votes=_opt_float(r.get("measured_attempt_votes")),
                    analytic_attempt_votes=int(r["analytic_attempt_votes"]),
                    measured_extra_votes=_opt_float(r.get("measured_extra_votes")),
                    analytic_extra_votes=int(r["analytic_extra_votes"]),
                    measured_peak_inbound_ordinary=_req_float(r["measured_peak_inbound_ordinary"]),
                    analytic_peak_inbound_ordinary=int(r["analytic_peak_inbound_ordinary"]),
                    measured_peak_inbound_attempt_votes=_opt_float(
                        r.get("measured_peak_inbound_attempt_votes")
                    ),
                    analytic_peak_inbound_attempt_votes=int(r["analytic_peak_inbound_attempt_votes"]),
                    measured_amortised_extra_per_view=_opt_float(
                        r.get("measured_amortised_extra_per_view")
                    ),
                    analytic_amortised_extra_per_view=_req_float(
                        r["analytic_amortised_extra_per_view"]
                    ),
                    measured_ordinary_bytes=_req_float(r["measured_ordinary_bytes"]),
                    measured_attempt_vote_bytes=_opt_float(r.get("measured_attempt_vote_bytes")),
                )
            )
    return rows


def _fmt_csv(value: float | int | str | None, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError(f"refusing to emit non-finite value: {value}")
    if value == 0.0:
        return "0"
    formatted = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _fmt_tex(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "--"
    if isinstance(value, int):
        return f"{value:,}"
    if not math.isfinite(value):
        raise ValueError(f"refusing to emit non-finite value: {value}")
    val = 0.0 if abs(value) < 10.0 ** (-(digits + 3)) else value
    return f"{val:,.{digits}f}"


def _fmt_tex_ci(stat: SummaryStat | None, digits: int = 2) -> str:
    if stat is None:
        return "--"
    med = _fmt_tex(stat.median, digits)
    lo = _fmt_tex(stat.ci_low, digits)
    hi = _fmt_tex(stat.ci_high, digits)
    if lo == hi == med:
        return med
    return f"{med} [{lo}, {hi}]"


def _fmt_tex_bytes(nbytes: float | None) -> str:
    if nbytes is None:
        return "--"
    if nbytes >= 1_000_000.0:
        return f"{nbytes / 1_000_000.0:.2f}\\,MB"
    if nbytes >= 1_000.0:
        return f"{nbytes / 1_000.0:.1f}\\,kB"
    return f"{nbytes:.0f}\\,B"


def _err_bounds(stat: SummaryStat | None, scale: float = 1.0) -> tuple[float | None, float | None]:
    if stat is None:
        return None, None
    minus = max(0.0, (stat.median - stat.ci_low) * scale)
    plus = max(0.0, (stat.ci_high - stat.median) * scale)
    return minus, plus


def _write_csv_dicts(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------- lookup helpers


type _SummaryIndex = dict[tuple[str, int, int, float, str, str, str], SummaryStat]


def _index_summary(rows: Sequence[SummaryStat]) -> _SummaryIndex:
    return {
        (r.protocol, r.n, r.minlen, round(r.p, 6), r.failure, r.load, r.metric): r
        for r in rows
    }


def _find_stat(
    index: _SummaryIndex,
    *,
    protocol: str,
    n: int,
    minlen: int,
    p: float,
    failure: str,
    load: str,
    metric: str,
    fallback_p0_withhold: bool = False,
) -> SummaryStat | None:
    pr = round(p, 6)
    hit = index.get((protocol, n, minlen, pr, failure, load, metric))
    if hit is not None:
        return hit
    if fallback_p0_withhold and pr == 0.0 and failure != "withhold":
        return index.get((protocol, n, minlen, 0.0, "withhold", load, metric))
    return None


def _proto_label(protocol: str) -> str:
    return {
        "b0": "B0 (static FHS)",
        "b1": "B1 (drain)",
        "torch": "Torch",
        "t_deep": "T-deep (analytic)",
    }.get(protocol, protocol)


# ---------------------------------------------------------------------------- 1. table_cost_per_handoff


def build_table_cost_per_handoff(
    e1_rows: Sequence[SummaryStat] | None,
    e3a_rows: Sequence[SummaryStat] | None,
    e5_rows: Sequence[OverheadRow] | None,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate `table_cost_per_handoff.{csv,tex}` comparing B0, B1, and Torch."""
    ana_hp = analytic_happy_path()

    # Lookup measured extra votes per attempt from E5 by (protocol, n), else closed-form n(n-1).
    e5_extra_by_pn: dict[tuple[str, int], int] = {}
    if e5_rows is not None:
        for ov in e5_rows:
            if ov.measured_extra_votes is not None:
                e5_extra_by_pn[ov.protocol, ov.n] = int(round(ov.measured_extra_votes))

    def _extra_msgs(proto: str, n_val: int, m_val: int) -> int:
        if proto == "b0":
            return 0
        if (proto, n_val) in e5_extra_by_pn:
            return e5_extra_by_pn[proto, n_val]
        return analytic_overhead(n_val, m_val).attempt_extra_votes

    extra_n64: dict[str, int] = {
        proto: _extra_msgs(proto, 64, 100) for proto in ("b0", "b1", "torch")
    }

    scenarios: list[tuple[str, str, _SummaryIndex, int, int, float, str, bool]] = []
    if e1_rows:
        idx1 = _index_summary(e1_rows)
        n1 = e1_rows[0].n
        m1 = e1_rows[0].minlen
        scenarios.append(("happy", f"Happy path (E1: $n={n1}, M={m1}, p=0$)", idx1, n1, m1, 0.0, "withhold", True))
    if e3a_rows:
        idx3 = _index_summary(e3a_rows)
        n3 = e3a_rows[0].n
        m3 = e3a_rows[0].minlen
        avail_p = sorted({round(r.p, 6) for r in e3a_rows})
        target_p = 0.2 if 0.2 in avail_p else max(avail_p)
        avail_failures = {r.failure for r in e3a_rows if round(r.p, 6) == target_p}
        for failure in ("withhold", "mute"):
            if failure in avail_failures:
                label = f"Failed views (E3(a): $n={n3}, M={m3}, p={target_p:g}$, {failure})"
                scenarios.append((f"e3a_{failure}_p{target_p:g}".replace(".", ""), label, idx3, n3, m3, target_p, failure, False))

    fieldnames = [
        "scenario",
        "protocol",
        "n",
        "minlen",
        "p",
        "failure",
        "analytic_empty_blocks_per_handoff",
        "measured_empty_blocks_per_handoff",
        "measured_empty_ci_low",
        "measured_empty_ci_high",
        "analytic_payload_blocks_above_snapshot",
        "measured_payload_blocks_above_snapshot",
        "measured_payload_ci_low",
        "measured_payload_ci_high",
        "analytic_attempt_finality_delay_views",
        "measured_attempt_finality_delay_views",
        "measured_attempt_delay_ci_low",
        "measured_attempt_delay_ci_high",
        "analytic_stretch_finality_delay_views",
        "measured_stretch_finality_delay_views",
        "measured_stretch_delay_ci_low",
        "measured_stretch_delay_ci_high",
        "extra_rounds",
        "extra_msgs_per_attempt",
        "extra_msgs_per_attempt_n64",
        "handoff_latency_mean_s",
        "handoff_latency_ci_low_s",
        "handoff_latency_ci_high_s",
    ]

    csv_rows: list[dict[str, str]] = []
    tex_lines: list[str] = [
        "% Auto-generated by experiments/build_figures.py -- do not edit manually.",
        "% Requires \\usepackage{booktabs} and \\usepackage{graphicx}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Primary per-handoff cost comparison for B0 (static FHS), B1 (finality-gated drain), and Torch. "
        "Values report across-seed medians with 95\\% bootstrap confidence intervals where non-degenerate; "
        "happy-path parentheses show closed-form predictions. Extra messages/attempt ($n(n-1)$) are cross-checked against E5.}",
        "\\label{tab:cost-per-handoff}",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\scriptsize",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}lccccccc@{}}",
        "\\toprule",
        "Protocol & Empty & Payload & Attempt & Stretch & Extra & Extra msgs & Handoff \\\\",
        " & blk/ho & $>\\mathrm{snap}$ & delay (v) & delay (v) & rounds & /attempt & lat.\\ (s) \\\\",
        "\\midrule",
    ]

    for s_idx, (sid, slabel, idx, n_val, m_val, p_val, fail_val, is_happy) in enumerate(scenarios):
        if s_idx > 0:
            tex_lines.append("\\midrule")
        tex_lines.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{slabel}}}}} \\\\")
        for proto in ("b0", "b1", "torch"):
            hp = ana_hp[proto] if is_happy else None
            empty = _find_stat(idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="empty_blocks_per_handoff")
            payload = _find_stat(idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="handoff_payload_blocks_per_handoff")
            att_d = _find_stat(idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="attempt_finality_delay_views")
            str_d = _find_stat(idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="stretch_finality_delay_views")
            lat = _find_stat(idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="light", metric="handoff_latency_mean")

            extra_scen = _extra_msgs(proto, n_val, m_val)
            csv_rows.append(
                {
                    "scenario": sid,
                    "protocol": proto,
                    "n": str(n_val),
                    "minlen": str(m_val),
                    "p": _fmt_csv(p_val, 4),
                    "failure": fail_val,
                    "analytic_empty_blocks_per_handoff": _fmt_csv(hp.empty_blocks_per_handoff if hp else None, 2),
                    "measured_empty_blocks_per_handoff": _fmt_csv(empty.median if empty else None),
                    "measured_empty_ci_low": _fmt_csv(empty.ci_low if empty else None),
                    "measured_empty_ci_high": _fmt_csv(empty.ci_high if empty else None),
                    "analytic_payload_blocks_above_snapshot": _fmt_csv(hp.payload_blocks_above_snapshot if hp else None, 2),
                    "measured_payload_blocks_above_snapshot": _fmt_csv(payload.median if payload else None),
                    "measured_payload_ci_low": _fmt_csv(payload.ci_low if payload else None),
                    "measured_payload_ci_high": _fmt_csv(payload.ci_high if payload else None),
                    "analytic_attempt_finality_delay_views": _fmt_csv(hp.attempt_finality_delay_views if hp else None),
                    "measured_attempt_finality_delay_views": _fmt_csv(att_d.median if att_d else None),
                    "measured_attempt_delay_ci_low": _fmt_csv(att_d.ci_low if att_d else None),
                    "measured_attempt_delay_ci_high": _fmt_csv(att_d.ci_high if att_d else None),
                    "analytic_stretch_finality_delay_views": _fmt_csv(hp.stretch_finality_delay_views if hp else None),
                    "measured_stretch_finality_delay_views": _fmt_csv(str_d.median if str_d else None),
                    "measured_stretch_delay_ci_low": _fmt_csv(str_d.ci_low if str_d else None),
                    "measured_stretch_delay_ci_high": _fmt_csv(str_d.ci_high if str_d else None),
                    "extra_rounds": "0",
                    "extra_msgs_per_attempt": str(extra_scen),
                    "extra_msgs_per_attempt_n64": str(extra_n64[proto]),
                    "handoff_latency_mean_s": _fmt_csv(lat.median if lat else None),
                    "handoff_latency_ci_low_s": _fmt_csv(lat.ci_low if lat else None),
                    "handoff_latency_ci_high_s": _fmt_csv(lat.ci_high if lat else None),
                }
            )

            empty_cell = (
                f"{_fmt_tex(empty.median, 2)} ({_fmt_tex(hp.empty_blocks_per_handoff, 0)})"
                if (hp is not None and empty is not None)
                else _fmt_tex_ci(empty, 2)
            )
            payload_cell = (
                f"{_fmt_tex(payload.median, 2)} ({_fmt_tex(hp.payload_blocks_above_snapshot, 0)})"
                if (hp is not None and payload is not None)
                else _fmt_tex_ci(payload, 2)
            )
            att_cell = (
                f"{_fmt_tex(att_d.median, 2)} ({hp.attempt_finality_delay_views})"
                if (hp is not None and att_d is not None)
                else _fmt_tex_ci(att_d, 2)
            )
            if str_d is not None:
                str_cell = _fmt_tex_ci(str_d, 2)
            elif hp is not None:
                str_cell = f"-- ({hp.stretch_finality_delay_views})"
            else:
                str_cell = "--"
            lat_digits = 3 if is_happy else 2
            lat_cell = _fmt_tex_ci(lat, lat_digits)
            extra_cell = _fmt_tex(extra_scen, 0)
            tex_lines.append(
                f"{_proto_label(proto)} & {empty_cell} & {payload_cell} & {att_cell} & "
                f"{str_cell} & 0 & {extra_cell} & {lat_cell} \\\\"
            )

    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
        "",
    ]

    csv_path = out_dir / "table_cost_per_handoff.csv"
    tex_path = out_dir / "table_cost_per_handoff.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, "\n".join(tex_lines))
    return csv_path, tex_path


# ---------------------------------------------------------------------------- 2. fig_e1_boundary


def build_fig_e1_boundary(boundary_rows: Sequence[BoundaryRow], out_dir: Path) -> tuple[Path, Path]:
    """Generate `fig_e1_boundary.{csv,tex}` for the E1 boundary profile (offsets -20..+20)."""
    by_key: dict[tuple[str, str, int], BoundaryRow] = {
        (r.protocol, r.load, r.offset): r for r in boundary_rows
    }
    offsets = sorted({r.offset for r in boundary_rows})

    fieldnames = [
        "offset",
        "b0_sat_payload",
        "b1_sat_payload",
        "torch_sat_payload",
        "b0_sat_delay",
        "b1_sat_delay",
        "torch_sat_delay",
        "b0_light_latency",
        "b0_light_latency_low",
        "b0_light_latency_high",
        "b1_light_latency",
        "b1_light_latency_low",
        "b1_light_latency_high",
        "torch_light_latency",
        "torch_light_latency_low",
        "torch_light_latency_high",
    ]

    csv_rows: list[dict[str, str]] = []
    for off in offsets:
        row: dict[str, str] = {"offset": str(off)}
        for proto in ("b0", "b1", "torch"):
            sat = by_key.get((proto, "saturated", off))
            lit = by_key.get((proto, "light", off))
            row[f"{proto}_sat_payload"] = _fmt_csv(sat.payload_median if sat else None, 4)
            row[f"{proto}_sat_delay"] = _fmt_csv(sat.delay_median if sat else None, 4)
            row[f"{proto}_light_latency"] = _fmt_csv(lit.latency_median if lit else None, 6)
            row[f"{proto}_light_latency_low"] = _fmt_csv(lit.latency_ci_low if lit else None, 6)
            row[f"{proto}_light_latency_high"] = _fmt_csv(lit.latency_ci_high if lit else None, 6)
        csv_rows.append(row)

    xmin = offsets[0] if offsets else -20
    xmax = offsets[-1] if offsets else 20

    tex = "\n".join(
        [
            "% Auto-generated by experiments/build_figures.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{groupplot}[",
            "  group style={group size=1 by 3, vertical sep=0.38cm, x descriptions at=edge bottom},",
            "  width=0.96\\textwidth,",
            "  height=3.2cm,",
            f"  xmin={xmin}, xmax={xmax},",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, draw=none, fill=none},",
            "  unbounded coords=jump,",
            "]",
            "% Panel (a): Saturated payload per view",
            "\\nextgroupplot[",
            "  ylabel={Payload (tx/view)},",
            "  ymin=-5, ymax=112,",
            "  ytick={0,25,50,75,100},",
            "  legend columns=3,",
            "  legend to name=leg:e1boundary,",
            "]",
            "\\addplot[color=black!65, densely dashed, line width=0.9pt] table[col sep=comma, x=offset, y=b0_sat_payload] {figures/fig_e1_boundary.csv};",
            "\\addlegendentry{B0 (static FHS)}",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.3pt, line width=0.9pt] table[col sep=comma, x=offset, y=b1_sat_payload] {figures/fig_e1_boundary.csv};",
            "\\addlegendentry{B1 (drain)}",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.3pt, line width=0.9pt] table[col sep=comma, x=offset, y=torch_sat_payload] {figures/fig_e1_boundary.csv};",
            "\\addlegendentry{Torch}",
            "\\draw[gray!70, dotted, line width=0.7pt] (axis cs:0,-5) -- (axis cs:0,112);",
            "\\draw[orange!80!black, dotted, line width=0.7pt] (axis cs:1,-5) -- (axis cs:1,112);",
            "",
            "% Panel (b): Finality delay in views",
            "\\nextgroupplot[",
            "  ylabel={Finality (views)},",
            "  ymin=1.6, ymax=3.4,",
            "  ytick={2,3},",
            "]",
            "\\addplot[color=black!65, densely dashed, line width=0.9pt] table[col sep=comma, x=offset, y=b0_sat_delay] {figures/fig_e1_boundary.csv};",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.3pt, line width=0.9pt] table[col sep=comma, x=offset, y=b1_sat_delay] {figures/fig_e1_boundary.csv};",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.3pt, line width=0.9pt] table[col sep=comma, x=offset, y=torch_sat_delay] {figures/fig_e1_boundary.csv};",
            "\\draw[gray!70, dotted, line width=0.7pt] (axis cs:0,1.6) -- (axis cs:0,3.4);",
            "\\draw[orange!80!black, dotted, line width=0.7pt] (axis cs:1,1.6) -- (axis cs:1,3.4);",
            "",
            "% Panel (c): Light-load mean submit-to-final latency",
            "\\nextgroupplot[",
            "  xlabel={View offset from snapshot ($0 = $ snapshot, $+1 = $ transition attempt)},",
            "  ylabel={Latency (s)},",
            "  ymin=0.38, ymax=0.63,",
            "  ytick={0.40,0.45,0.50,0.55,0.60},",
            "]",
            "\\addplot[color=black!65, densely dashed, line width=0.9pt] table[col sep=comma, x=offset, y=b0_light_latency] {figures/fig_e1_boundary.csv};",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.3pt, line width=0.9pt] table[col sep=comma, x=offset, y=b1_light_latency] {figures/fig_e1_boundary.csv};",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.3pt, line width=0.9pt] table[col sep=comma, x=offset, y=torch_light_latency] {figures/fig_e1_boundary.csv};",
            "\\draw[gray!70, dotted, line width=0.7pt] (axis cs:0,0.38) -- (axis cs:0,0.63);",
            "\\draw[orange!80!black, dotted, line width=0.7pt] (axis cs:1,0.38) -- (axis cs:1,0.63);",
            "\\end{groupplot}",
            "\\end{tikzpicture}",
            "\\vspace{2pt}",
            "\\pgfplotslegendfromname{leg:e1boundary}",
            "\\caption{E1 happy-path boundary profile ($n=64, M=100, p=0$, AWS-8 WAN) across view offsets around the snapshot. "
            "B1 drops payload to zero at the attempt ($+1$) and delays those transactions until the first new-epoch block ($+2$); "
            "Torch preserves full saturated payload at $+1$ while incurring the same $+1$-view finality shift at the attempt.}",
            "\\label{fig:e1-boundary}",
            "\\end{figure}",
            "",
        ]
    )

    csv_path = out_dir / "fig_e1_boundary.csv"
    tex_path = out_dir / "fig_e1_boundary.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, tex)
    return csv_path, tex_path


# ---------------------------------------------------------------------------- 3. fig_e3a_failures (+ companion latency)


def build_fig_e3a_failures(
    e3a_rows: Sequence[SummaryStat], out_dir: Path
) -> tuple[Path, Path, Path, Path]:
    """Generate `fig_e3a_failures.{csv,tex}` and companion `fig_e3a_latency.{csv,tex}`."""
    idx = _index_summary(e3a_rows)
    n_val = e3a_rows[0].n
    m_val = e3a_rows[0].minlen
    p_values = sorted({round(r.p, 6) for r in e3a_rows})

    # --- Primary headline figure: payload blocks above snapshot (Torch/B1) & empty blocks/handoff (B1/Torch)
    fail_fields = ["p"]
    for prefix in (
        "torch_payload_withhold",
        "torch_payload_mute",
        "b1_payload_withhold",
        "b1_payload_mute",
        "b1_empty_withhold",
        "b1_empty_mute",
        "torch_empty_withhold",
        "torch_empty_mute",
    ):
        fail_fields.extend(
            [f"{prefix}_med", f"{prefix}_low", f"{prefix}_high", f"{prefix}_err_minus", f"{prefix}_err_plus"]
        )

    fail_rows: list[dict[str, str]] = []
    for p_val in p_values:
        row: dict[str, str] = {"p": _fmt_csv(p_val, 4)}
        specs = (
            ("torch_payload_withhold", "torch", "withhold", "handoff_payload_blocks_per_handoff"),
            ("torch_payload_mute", "torch", "mute", "handoff_payload_blocks_per_handoff"),
            ("b1_payload_withhold", "b1", "withhold", "handoff_payload_blocks_per_handoff"),
            ("b1_payload_mute", "b1", "mute", "handoff_payload_blocks_per_handoff"),
            ("b1_empty_withhold", "b1", "withhold", "empty_blocks_per_handoff"),
            ("b1_empty_mute", "b1", "mute", "empty_blocks_per_handoff"),
            ("torch_empty_withhold", "torch", "withhold", "empty_blocks_per_handoff"),
            ("torch_empty_mute", "torch", "mute", "empty_blocks_per_handoff"),
        )
        for prefix, proto, failure, metric in specs:
            st = _find_stat(
                idx,
                protocol=proto,
                n=n_val,
                minlen=m_val,
                p=p_val,
                failure=failure,
                load="saturated",
                metric=metric,
                fallback_p0_withhold=True,
            )
            em, ep = _err_bounds(st)
            row[f"{prefix}_med"] = _fmt_csv(st.median if st else None)
            row[f"{prefix}_low"] = _fmt_csv(st.ci_low if st else None)
            row[f"{prefix}_high"] = _fmt_csv(st.ci_high if st else None)
            row[f"{prefix}_err_minus"] = _fmt_csv(em)
            row[f"{prefix}_err_plus"] = _fmt_csv(ep)
        fail_rows.append(row)

    major_p = [p for p in p_values if abs(p - 0.05) > 1e-6] or p_values
    p_ticks = ",".join(_fmt_csv(p, 4) for p in major_p)
    p_minor = ",".join(_fmt_csv(p, 4) for p in p_values if p not in major_p)
    minor_opt = f"  minor xtick={{{p_minor}}}," if p_minor else ""
    fail_tex = "\n".join(
        [
            "% Auto-generated by experiments/build_figures.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{groupplot}[",
            "  group style={group size=2 by 1, horizontal sep=1.35cm},",
            "  width=0.45\\textwidth,",
            "  height=4.5cm,",
            f"  xtick={{{p_ticks}}},",
            *([minor_opt] if minor_opt else []),
            "  xticklabel style={/pgf/number format/fixed},",
            "  xlabel={View-failure probability $p$},",
            "  ymin=-0.05, ymax=1.45,",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  title style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, draw=none, fill=none},",
            "  error bars/y dir=both,",
            "  error bars/y explicit,",
            "  error bars/error mark options={rotate=90, mark size=1.8pt, line width=0.6pt},",
            "]",
            "% Left panel: Finalised payload blocks above snapshot",
            "\\nextgroupplot[",
            "  title={(a) Payload blocks above snapshot},",
            "  ylabel={Blocks / handoff},",
            "  legend columns=2,",
            "  legend to name=leg:e3afailures,",
            "]",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.8pt, line width=1.0pt] "
            "table[col sep=comma, x=p, y=torch_payload_withhold_med, y error minus=torch_payload_withhold_err_minus, y error plus=torch_payload_withhold_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addlegendentry{Torch (withhold)}",
            "\\addplot[color=blue!55!cyan, densely dashed, mark=triangle*, mark size=1.9pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=torch_payload_mute_med, y error minus=torch_payload_mute_err_minus, y error plus=torch_payload_mute_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addlegendentry{Torch (mute)}",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=1.0pt] "
            "table[col sep=comma, x=p, y=b1_payload_withhold_med, y error minus=b1_payload_withhold_err_minus, y error plus=b1_payload_withhold_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addlegendentry{B1 (withhold)}",
            "\\addplot[color=red!55!orange, densely dashed, mark=diamond*, mark size=1.9pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=b1_payload_mute_med, y error minus=b1_payload_mute_err_minus, y error plus=b1_payload_mute_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addlegendentry{B1 (mute)}",
            "",
            "% Right panel: Empty blocks per handoff",
            "\\nextgroupplot[",
            "  title={(b) Empty blocks per handoff},",
            "  ylabel={Empty blocks / handoff},",
            "]",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=1.0pt] "
            "table[col sep=comma, x=p, y=b1_empty_withhold_med, y error minus=b1_empty_withhold_err_minus, y error plus=b1_empty_withhold_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addplot[color=red!55!orange, densely dashed, mark=diamond*, mark size=1.9pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=b1_empty_mute_med, y error minus=b1_empty_mute_err_minus, y error plus=b1_empty_mute_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.8pt, line width=1.0pt] "
            "table[col sep=comma, x=p, y=torch_empty_withhold_med, y error minus=torch_empty_withhold_err_minus, y error plus=torch_empty_withhold_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addplot[color=blue!55!cyan, densely dashed, mark=triangle*, mark size=1.9pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=torch_empty_mute_med, y error minus=torch_empty_mute_err_minus, y error plus=torch_empty_mute_err_plus] {figures/fig_e3a_failures.csv};",
            "\\end{groupplot}",
            "\\end{tikzpicture}",
            "\\vspace{2pt}",
            "\\pgfplotslegendfromname{leg:e3afailures}",
            f"\\caption{{E3(a) unreliable boundary views ($n={n_val}, M={m_val}$, AWS-8 WAN, saturated load, 95\\% bootstrap CIs). "
            "Under \\texttt{withhold} failures, surviving stretch blocks above the snapshot grow with $p$: Torch fills every block with payload while B1 leaves every block empty. "
            "Under \\texttt{mute} failures, QC loss re-proposes the snapshot height so the gap stays close to one block per handoff.}",
            "\\label{fig:e3a-failures}",
            "\\end{figure}",
            "",
        ]
    )

    # --- Companion light-load handoff latency figure
    lat_fields = ["p"]
    for proto in ("b0", "b1", "torch"):
        for failure in ("withhold", "mute"):
            prefix = f"{proto}_{failure}"
            lat_fields.extend(
                [f"{prefix}_med", f"{prefix}_low", f"{prefix}_high", f"{prefix}_err_minus", f"{prefix}_err_plus"]
            )

    lat_rows: list[dict[str, str]] = []
    for p_val in p_values:
        row = {"p": _fmt_csv(p_val, 4)}
        for proto in ("b0", "b1", "torch"):
            for failure in ("withhold", "mute"):
                prefix = f"{proto}_{failure}"
                st = _find_stat(
                    idx,
                    protocol=proto,
                    n=n_val,
                    minlen=m_val,
                    p=p_val,
                    failure=failure,
                    load="light",
                    metric="handoff_latency_mean",
                    fallback_p0_withhold=True,
                )
                em, ep = _err_bounds(st)
                row[f"{prefix}_med"] = _fmt_csv(st.median if st else None)
                row[f"{prefix}_low"] = _fmt_csv(st.ci_low if st else None)
                row[f"{prefix}_high"] = _fmt_csv(st.ci_high if st else None)
                row[f"{prefix}_err_minus"] = _fmt_csv(em)
                row[f"{prefix}_err_plus"] = _fmt_csv(ep)
        lat_rows.append(row)

    lat_tex = "\n".join(
        [
            "% Auto-generated by experiments/build_figures.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{groupplot}[",
            "  group style={group size=2 by 1, horizontal sep=1.35cm},",
            "  width=0.45\\textwidth,",
            "  height=4.3cm,",
            f"  xtick={{{p_ticks}}},",
            *([minor_opt] if minor_opt else []),
            "  xticklabel style={/pgf/number format/fixed},",
            "  xlabel={View-failure probability $p$},",
            "  ymin=0,",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  title style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, draw=none, fill=none},",
            "  error bars/y dir=both,",
            "  error bars/y explicit,",
            "  error bars/error mark options={rotate=90, mark size=1.8pt, line width=0.6pt},",
            "]",
            "\\nextgroupplot[",
            "  title={(a) \\texttt{withhold} failures},",
            "  ylabel={Handoff latency (s)},",
            "  legend columns=3,",
            "  legend to name=leg:e3alatency,",
            "]",
            "\\addplot[color=black!65, densely dashed, mark=o, mark size=1.7pt, line width=0.9pt] "
            "table[col sep=comma, x=p, y=b0_withhold_med, y error minus=b0_withhold_err_minus, y error plus=b0_withhold_err_plus] {figures/fig_e3a_latency.csv};",
            "\\addlegendentry{B0 (static FHS)}",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=b1_withhold_med, y error minus=b1_withhold_err_minus, y error plus=b1_withhold_err_plus] {figures/fig_e3a_latency.csv};",
            "\\addlegendentry{B1 (drain)}",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.7pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=torch_withhold_med, y error minus=torch_withhold_err_minus, y error plus=torch_withhold_err_plus] {figures/fig_e3a_latency.csv};",
            "\\addlegendentry{Torch}",
            "",
            "\\nextgroupplot[",
            "  title={(b) \\texttt{mute} failures},",
            "  ylabel={Handoff latency (s)},",
            "]",
            "\\addplot[color=black!65, densely dashed, mark=o, mark size=1.7pt, line width=0.9pt] "
            "table[col sep=comma, x=p, y=b0_mute_med, y error minus=b0_mute_err_minus, y error plus=b0_mute_err_plus] {figures/fig_e3a_latency.csv};",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=b1_mute_med, y error minus=b1_mute_err_minus, y error plus=b1_mute_err_plus] {figures/fig_e3a_latency.csv};",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.7pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=torch_mute_med, y error minus=torch_mute_err_minus, y error plus=torch_mute_err_plus] {figures/fig_e3a_latency.csv};",
            "\\end{groupplot}",
            "\\end{tikzpicture}",
            "\\vspace{2pt}",
            "\\pgfplotslegendfromname{leg:e3alatency}",
            f"\\caption{{E3(a) companion light-load submit-to-final handoff latency ($n={n_val}, M={m_val}$, AWS-8 WAN, 95\\% bootstrap CIs).}}",
            "\\label{fig:e3a-latency}",
            "\\end{figure}",
            "",
        ]
    )

    fail_csv_path = out_dir / "fig_e3a_failures.csv"
    fail_tex_path = out_dir / "fig_e3a_failures.tex"
    lat_csv_path = out_dir / "fig_e3a_latency.csv"
    lat_tex_path = out_dir / "fig_e3a_latency.tex"
    _write_csv_dicts(fail_csv_path, fail_fields, fail_rows)
    _write_text(fail_tex_path, fail_tex)
    _write_csv_dicts(lat_csv_path, lat_fields, lat_rows)
    _write_text(lat_tex_path, lat_tex)
    return fail_csv_path, fail_tex_path, lat_csv_path, lat_tex_path


# ---------------------------------------------------------------------------- 4. fig_e2_epoch_length


def build_fig_e2_epoch_length(e2_rows: Sequence[SummaryStat], out_dir: Path) -> tuple[Path, Path]:
    """Generate `fig_e2_epoch_length.{csv,tex}` for throughput overhead vs epoch length M."""
    idx = _index_summary(e2_rows)
    n_val = e2_rows[0].n
    m_values = sorted({r.minlen for r in e2_rows})
    p_values = sorted({round(r.p, 6) for r in e2_rows})
    p_hi = 0.1 if 0.1 in p_values else max(p_values)

    fieldnames = [
        "minlen",
        "analytic_inv_m",
        "analytic_inv_m_pct",
    ]
    series = (
        ("b1_p0", "b1", 0.0),
        ("b1_p01", "b1", p_hi),
        ("torch_p0", "torch", 0.0),
        ("torch_p01", "torch", p_hi),
    )
    for prefix, _, _ in series:
        fieldnames.extend(
            [
                f"{prefix}_med",
                f"{prefix}_low",
                f"{prefix}_high",
                f"{prefix}_pct",
                f"{prefix}_err_minus_pct",
                f"{prefix}_err_plus_pct",
            ]
        )

    csv_rows: list[dict[str, str]] = []
    for m_val in m_values:
        inv_m = 1.0 / m_val
        row: dict[str, str] = {
            "minlen": str(m_val),
            "analytic_inv_m": _fmt_csv(inv_m, 6),
            "analytic_inv_m_pct": _fmt_csv(100.0 * inv_m, 4),
        }
        for prefix, proto, p_val in series:
            st = _find_stat(
                idx,
                protocol=proto,
                n=n_val,
                minlen=m_val,
                p=p_val,
                failure="withhold",
                load="saturated",
                metric="payload_overhead_vs_b0_view",
            )
            em_pct, ep_pct = _err_bounds(st, scale=100.0)
            row[f"{prefix}_med"] = _fmt_csv(st.median if st else None, 6)
            row[f"{prefix}_low"] = _fmt_csv(st.ci_low if st else None, 6)
            row[f"{prefix}_high"] = _fmt_csv(st.ci_high if st else None, 6)
            row[f"{prefix}_pct"] = _fmt_csv(100.0 * st.median if st else None, 4)
            row[f"{prefix}_err_minus_pct"] = _fmt_csv(em_pct, 4)
            row[f"{prefix}_err_plus_pct"] = _fmt_csv(ep_pct, 4)
        csv_rows.append(row)

    m_ticks = ",".join(str(m) for m in m_values)
    tex = "\n".join(
        [
            "% Auto-generated by experiments/build_figures.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots}.",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{axis}[",
            "  width=0.92\\textwidth,",
            "  height=5.0cm,",
            "  xmode=log,",
            f"  xtick={{{m_ticks}}},",
            f"  xticklabels={{{m_ticks}}},",
            "  log ticks with fixed point,",
            "  xlabel={Minimum epoch length $M$ (blocks)},",
            "  ylabel={Throughput overhead vs.\\ B0 (\\%)},",
            "  ymin=-1.0, ymax=11.5,",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, at={(0.98,0.97)}, anchor=north east, fill=white, fill opacity=0.85, draw=gray!40},",
            "  error bars/y dir=both,",
            "  error bars/y explicit,",
            "  error bars/error mark options={rotate=90, mark size=1.8pt, line width=0.6pt},",
            "]",
            "\\addplot[color=black!75, densely dotted, line width=1.1pt] "
            "table[col sep=comma, x=minlen, y=analytic_inv_m_pct] {figures/fig_e2_epoch_length.csv};",
            "\\addlegendentry{Analytic $1/M$}",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.8pt, line width=0.95pt] "
            "table[col sep=comma, x=minlen, y=b1_p0_pct, y error minus=b1_p0_err_minus_pct, y error plus=b1_p0_err_plus_pct] {figures/fig_e2_epoch_length.csv};",
            "\\addlegendentry{B1 ($p=0$)}",
            "\\addplot[color=red!55!orange, densely dashed, mark=diamond*, mark size=2.0pt, line width=0.95pt] "
            "table[col sep=comma, x=minlen, y=b1_p01_pct, y error minus=b1_p01_err_minus_pct, y error plus=b1_p01_err_plus_pct] {figures/fig_e2_epoch_length.csv};",
            f"\\addlegendentry{{B1 ($p={p_hi:g}$)}}",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.8pt, line width=0.95pt] "
            "table[col sep=comma, x=minlen, y=torch_p0_pct, y error minus=torch_p0_err_minus_pct, y error plus=torch_p0_err_plus_pct] {figures/fig_e2_epoch_length.csv};",
            "\\addlegendentry{Torch ($p=0$)}",
            "\\addplot[color=blue!55!cyan, densely dashed, mark=triangle*, mark size=2.0pt, line width=0.95pt] "
            "table[col sep=comma, x=minlen, y=torch_p01_pct, y error minus=torch_p01_err_minus_pct, y error plus=torch_p01_err_plus_pct] {figures/fig_e2_epoch_length.csv};",
            f"\\addlegendentry{{Torch ($p={p_hi:g}$)}}",
            "\\end{axis}",
            "\\end{tikzpicture}",
            f"\\caption{{E2 throughput overhead relative to static FHS (B0) across minimum epoch length $M$ ($n={n_val}$, AWS-8 WAN, saturated load, 95\\% bootstrap CIs). "
            "B1 matches the analytic $1/M$ drain loss at $p=0$ and exceeds it slightly under failures; Torch tracks $0\\%$ across all epoch lengths.}",
            "\\label{fig:e2-epoch-length}",
            "\\end{figure}",
            "",
        ]
    )

    csv_path = out_dir / "fig_e2_epoch_length.csv"
    tex_path = out_dir / "fig_e2_epoch_length.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, tex)
    return csv_path, tex_path


# ---------------------------------------------------------------------------- 5. table_e5_overhead


def build_table_e5_overhead(e5_rows: Sequence[OverheadRow], out_dir: Path) -> tuple[Path, Path]:
    """Generate `table_e5_overhead.{csv,tex}` for E5 communication overhead across committee size n."""
    # Prefer Torch rows (B1 is identical in message counts; B0 matches ordinary_msgs with 0 handoff traffic).
    torch_rows = sorted((r for r in e5_rows if r.protocol == "torch"), key=lambda r: (r.n, r.minlen))
    if not torch_rows:
        torch_rows = sorted(e5_rows, key=lambda r: (r.n, r.minlen))

    fieldnames = [
        "n",
        "minlen",
        "ordinary_msgs_measured",
        "ordinary_msgs_analytic",
        "disseminate_msgs_measured",
        "attempt_votes_measured",
        "attempt_votes_analytic",
        "extra_votes_measured",
        "extra_votes_analytic",
        "peak_inbound_ordinary_measured",
        "peak_inbound_ordinary_analytic",
        "peak_inbound_attempt_votes_measured",
        "peak_inbound_attempt_votes_analytic",
        "amortised_extra_per_view_measured",
        "amortised_extra_per_view_analytic",
        "ordinary_bytes_per_view",
        "attempt_vote_bytes_per_attempt",
    ]

    csv_rows: list[dict[str, str]] = []
    tex_lines: list[str] = [
        "% Auto-generated by experiments/build_figures.py -- do not edit manually.",
        "% Requires \\usepackage{booktabs} and \\usepackage{graphicx}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{E5 committee communication overhead and wire volume for Torch at $M=100$ (B1 is identical; "
        "B0 matches ordinary committee messages with zero dissemination and zero attempt fanout). "
        "Parentheses show closed-form predictions ($2n$, $n^2$, $n(n-1)$, $n$, and $n(n-1)/M$).}",
        "\\label{tab:e5-overhead}",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\scriptsize",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{@{}rrrrrrrrr@{}}",
        "\\toprule",
        "$n$ & Ord.\\ msgs & Dissem. & Attempt votes & Extra votes & Peak in & Amort.\\ extra & Ord.\\ bytes & Attempt \\\\",
        " & /view ($2n$) & /view & ($n^2$) & ($n(n-1)$) & votes ($n$) & /view & /view & vote bytes \\\\",
        "\\midrule",
    ]

    for r in torch_rows:
        csv_rows.append(
            {
                "n": str(r.n),
                "minlen": str(r.minlen),
                "ordinary_msgs_measured": _fmt_csv(r.measured_ordinary_msgs, 2),
                "ordinary_msgs_analytic": str(r.analytic_ordinary_msgs),
                "disseminate_msgs_measured": _fmt_csv(r.measured_disseminate_msgs, 2),
                "attempt_votes_measured": _fmt_csv(r.measured_attempt_votes, 2),
                "attempt_votes_analytic": str(r.analytic_attempt_votes),
                "extra_votes_measured": _fmt_csv(r.measured_extra_votes, 2),
                "extra_votes_analytic": str(r.analytic_extra_votes),
                "peak_inbound_ordinary_measured": _fmt_csv(r.measured_peak_inbound_ordinary, 2),
                "peak_inbound_ordinary_analytic": str(r.analytic_peak_inbound_ordinary),
                "peak_inbound_attempt_votes_measured": _fmt_csv(r.measured_peak_inbound_attempt_votes, 2),
                "peak_inbound_attempt_votes_analytic": str(r.analytic_peak_inbound_attempt_votes),
                "amortised_extra_per_view_measured": _fmt_csv(r.measured_amortised_extra_per_view, 4),
                "amortised_extra_per_view_analytic": _fmt_csv(r.analytic_amortised_extra_per_view, 4),
                "ordinary_bytes_per_view": _fmt_csv(r.measured_ordinary_bytes, 0),
                "attempt_vote_bytes_per_attempt": _fmt_csv(r.measured_attempt_vote_bytes, 0),
            }
        )

        ord_str = f"{_fmt_tex(r.measured_ordinary_msgs, 0)} ({r.analytic_ordinary_msgs:,})"
        diss_str = _fmt_tex(r.measured_disseminate_msgs, 0)
        att_str = (
            f"{_fmt_tex(r.measured_attempt_votes, 0)} ({r.analytic_attempt_votes:,})"
            if r.measured_attempt_votes is not None
            else f"-- ({r.analytic_attempt_votes:,})"
        )
        ext_str = (
            f"{_fmt_tex(r.measured_extra_votes, 0)} ({r.analytic_extra_votes:,})"
            if r.measured_extra_votes is not None
            else f"-- ({r.analytic_extra_votes:,})"
        )
        peak_str = (
            f"{_fmt_tex(r.measured_peak_inbound_attempt_votes, 0)} ({r.analytic_peak_inbound_attempt_votes:,})"
            if r.measured_peak_inbound_attempt_votes is not None
            else f"-- ({r.analytic_peak_inbound_attempt_votes:,})"
        )
        amort_str = (
            f"{_fmt_tex(r.measured_amortised_extra_per_view, 2)} ({_fmt_tex(r.analytic_amortised_extra_per_view, 2)})"
            if r.measured_amortised_extra_per_view is not None
            else f"-- ({_fmt_tex(r.analytic_amortised_extra_per_view, 2)})"
        )
        tex_lines.append(
            f"{r.n} & {ord_str} & {diss_str} & {att_str} & {ext_str} & {peak_str} & "
            f"{amort_str} & {_fmt_tex_bytes(r.measured_ordinary_bytes)} & {_fmt_tex_bytes(r.measured_attempt_vote_bytes)} \\\\"
        )

    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
        "",
    ]

    csv_path = out_dir / "table_e5_overhead.csv"
    tex_path = out_dir / "table_e5_overhead.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, "\n".join(tex_lines))
    return csv_path, tex_path


# ---------------------------------------------------------------------------- 6. table_e6_shifted


def build_table_e6_shifted(
    e1_rows: Sequence[SummaryStat] | None,
    e1_boundary: Sequence[BoundaryRow] | None,
    e3a_rows: Sequence[SummaryStat] | None,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate `table_e6_shifted.{csv,tex}` for E6 shifted finality delays and exposure windows."""
    b_map: dict[tuple[str, str, int], BoundaryRow] = (
        {(r.protocol, r.load, r.offset): r for r in e1_boundary} if e1_boundary else {}
    )

    scenarios: list[tuple[str, str, _SummaryIndex, int, int, float, str, bool]] = []
    if e1_rows:
        idx1 = _index_summary(e1_rows)
        n1 = e1_rows[0].n
        m1 = e1_rows[0].minlen
        scenarios.append(("happy", f"E1 happy ($n={n1}, M={m1}, p=0$)", idx1, n1, m1, 0.0, "withhold", True))
    if e3a_rows:
        idx3 = _index_summary(e3a_rows)
        n3 = e3a_rows[0].n
        m3 = e3a_rows[0].minlen
        avail_p = sorted({round(r.p, 6) for r in e3a_rows})
        target_p = 0.2 if 0.2 in avail_p else max(avail_p)
        avail_failures = {r.failure for r in e3a_rows if round(r.p, 6) == target_p}
        for failure in ("withhold", "mute"):
            if failure in avail_failures:
                scenarios.append(
                    (
                        f"e3a_{failure}_p{target_p:g}".replace(".", ""),
                        f"E3(a) {failure} ($n={n3}, M={m3}, p={target_p:g}$)",
                        idx3,
                        n3,
                        m3,
                        target_p,
                        failure,
                        False,
                    )
                )

    fieldnames = [
        "section",
        "scenario",
        "protocol",
        "n",
        "minlen",
        "p",
        "failure",
        "item",
        "views",
        "views_ci_low",
        "views_ci_high",
        "time_s",
        "time_ci_low_s",
        "time_ci_high_s",
        "delta_views",
    ]

    csv_rows: list[dict[str, str]] = []
    panel_a_lines: list[str] = []
    panel_b_lines: list[str] = []

    positions = (
        ("ordinary", "ordinary_finality_delay_views"),
        ("snapshot", "snapshot"),
        ("stretch", "stretch_finality_delay_views"),
        ("attempt", "attempt_finality_delay_views"),
        ("first_new", "first_new_finality_delay_views"),
    )

    for s_idx, (sid, slabel, idx, n_val, m_val, p_val, fail_val, is_happy) in enumerate(scenarios):
        # --- Panel A: Finality delay by block position (B0 vs Torch)
        b0_vals: dict[str, tuple[float | None, float | None, float | None]] = {}
        torch_vals: dict[str, tuple[float | None, float | None, float | None]] = {}

        for pos, metric in positions:
            for proto, store in (("b0", b0_vals), ("torch", torch_vals)):
                if pos == "snapshot":
                    if is_happy and (proto, "saturated", 0) in b_map:
                        br = b_map[proto, "saturated", 0]
                        store[pos] = (br.delay_median, br.delay_ci_low, br.delay_ci_high)
                    else:
                        st = _find_stat(
                            idx,
                            protocol=proto,
                            n=n_val,
                            minlen=m_val,
                            p=p_val,
                            failure=fail_val,
                            load="saturated",
                            metric="ordinary_finality_delay_views",
                        )
                        store[pos] = (st.median, st.ci_low, st.ci_high) if st else (None, None, None)
                else:
                    st = _find_stat(
                        idx,
                        protocol=proto,
                        n=n_val,
                        minlen=m_val,
                        p=p_val,
                        failure=fail_val,
                        load="saturated",
                        metric=metric,
                    )
                    store[pos] = (st.median, st.ci_low, st.ci_high) if st else (None, None, None)

                med, lo, hi = store[pos]
                b0_med = b0_vals[pos][0] if pos in b0_vals else None
                delta = (med - b0_med) if (proto == "torch" and med is not None and b0_med is not None) else (0.0 if proto == "b0" and med is not None else None)
                csv_rows.append(
                    {
                        "section": "finality_delay",
                        "scenario": sid,
                        "protocol": proto,
                        "n": str(n_val),
                        "minlen": str(m_val),
                        "p": _fmt_csv(p_val, 4),
                        "failure": fail_val,
                        "item": pos,
                        "views": _fmt_csv(med, 4),
                        "views_ci_low": _fmt_csv(lo, 4),
                        "views_ci_high": _fmt_csv(hi, 4),
                        "time_s": "",
                        "time_ci_low_s": "",
                        "time_ci_high_s": "",
                        "delta_views": _fmt_csv(delta, 4),
                    }
                )

        if s_idx > 0:
            panel_a_lines.append("\\midrule")
        panel_a_lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{slabel}}}}} \\\\")
        for proto, store in (("b0", b0_vals), ("torch", torch_vals)):
            cells = [_fmt_tex(store[pos][0], 2) for pos, _ in positions]
            panel_a_lines.append(f"{_proto_label(proto)} & " + " & ".join(cells) + " \\\\")

        # --- Panel B: Rotation latency (snapshot -> activation) & exposure window (snapshot -> retirement)
        # Derive mean seconds per view from Torch saturated throughput: (tx/view) / (tx/sec).
        tx_view = _find_stat(
            idx, protocol="torch", n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="finalised_tx_per_view"
        )
        tx_sec = _find_stat(
            idx, protocol="torch", n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="finalised_tx_per_sec"
        )
        sec_per_view: float | None = (
            (tx_view.median / tx_sec.median)
            if (tx_view is not None and tx_sec is not None and tx_sec.median > 0.0)
            else None
        )

        if s_idx > 0:
            panel_b_lines.append("\\midrule")
        panel_b_lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{slabel}}}}} \\\\")

        torch_act_v: float | None = None
        torch_act_t: float | None = None
        torch_ret_v: float | None = None
        torch_ret_t: float | None = None

        for proto in ("torch", "b1", "t_deep"):
            if proto in ("torch", "b1"):
                rot_v = _find_stat(
                    idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="rotation_latency_views"
                )
                rot_t = _find_stat(
                    idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="rotation_latency_time"
                )
                fn_d = _find_stat(
                    idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="first_new_finality_delay_views"
                )
                ret_t_st = _find_stat(
                    idx, protocol=proto, n=n_val, minlen=m_val, p=p_val, failure=fail_val, load="saturated", metric="handoff_first_new_final_lag_time"
                )

                act_v = rot_v.median if rot_v else None
                act_v_lo = rot_v.ci_low if rot_v else None
                act_v_hi = rot_v.ci_high if rot_v else None
                act_t = rot_t.median if rot_t else None
                act_t_lo = rot_t.ci_low if rot_t else None
                act_t_hi = rot_t.ci_high if rot_t else None

                ret_v = (rot_v.median + fn_d.median) if (rot_v is not None and fn_d is not None) else None
                ret_v_lo = (rot_v.ci_low + fn_d.ci_low) if (rot_v is not None and fn_d is not None) else None
                ret_v_hi = (rot_v.ci_high + fn_d.ci_high) if (rot_v is not None and fn_d is not None) else None
                ret_t = ret_t_st.median if ret_t_st else None
                ret_t_lo = ret_t_st.ci_low if ret_t_st else None
                ret_t_hi = ret_t_st.ci_high if ret_t_st else None
                added_v = 0.0

                if proto == "torch":
                    torch_act_v, torch_act_t, torch_ret_v, torch_ret_t = act_v, act_t, ret_v, ret_t
            else:
                # T-deep reads the snapshot one full epoch (M views) earlier: +M views of notice/exposure.
                added_v = float(m_val)
                added_t = added_v * sec_per_view if sec_per_view is not None else None
                act_v = (torch_act_v + added_v) if torch_act_v is not None else None
                act_v_lo = act_v
                act_v_hi = act_v
                act_t = (torch_act_t + added_t) if (torch_act_t is not None and added_t is not None) else None
                act_t_lo = act_t
                act_t_hi = act_t
                ret_v = (torch_ret_v + added_v) if torch_ret_v is not None else None
                ret_v_lo = ret_v
                ret_v_hi = ret_v
                ret_t = (torch_ret_t + added_t) if (torch_ret_t is not None and added_t is not None) else None
                ret_t_lo = ret_t
                ret_t_hi = ret_t

            for item_name, v_med, v_lo, v_hi, t_med, t_lo, t_hi in (
                ("activation", act_v, act_v_lo, act_v_hi, act_t, act_t_lo, act_t_hi),
                ("retirement", ret_v, ret_v_lo, ret_v_hi, ret_t, ret_t_lo, ret_t_hi),
            ):
                csv_rows.append(
                    {
                        "section": "exposure_window",
                        "scenario": sid,
                        "protocol": proto,
                        "n": str(n_val),
                        "minlen": str(m_val),
                        "p": _fmt_csv(p_val, 4),
                        "failure": fail_val,
                        "item": item_name,
                        "views": _fmt_csv(v_med, 4),
                        "views_ci_low": _fmt_csv(v_lo, 4),
                        "views_ci_high": _fmt_csv(v_hi, 4),
                        "time_s": _fmt_csv(t_med, 6),
                        "time_ci_low_s": _fmt_csv(t_lo, 6),
                        "time_ci_high_s": _fmt_csv(t_hi, 6),
                        "delta_views": _fmt_csv(added_v, 2),
                    }
                )

            t_digits = 3 if is_happy else 2
            delta_str = f"$+{m_val}$" if proto == "t_deep" else "0"
            panel_b_lines.append(
                f"{_proto_label(proto)} & {_fmt_tex(act_v, 2)} & {_fmt_tex(act_t, t_digits)} & "
                f"{_fmt_tex(ret_v, 2)} & {_fmt_tex(ret_t, t_digits)} & {delta_str} \\\\"
            )

    tex_lines: list[str] = [
        "% Auto-generated by experiments/build_figures.py -- do not edit manually.",
        "% Requires \\usepackage{booktabs}.",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{E6 shifted costs derived from E1 and E3(a) traces. "
        "(a) Finality delay in views by block position (ordinary, snapshot, stretch, attempt, and first new-epoch block). "
        "(b) Rotation latency (snapshot to incoming activation) and committee exposure window (snapshot to outgoing retirement) "
        "for Torch, B1, and T-deep (analytically reading the snapshot one epoch earlier, adding $+M$ views of notice/exposure).}",
        "\\label{tab:e6-shifted}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\footnotesize",
        "\\textbf{(a) Finality delay by block position (views)}\\\\[2pt]",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "Protocol & Ordinary & Snapshot & Stretch & Attempt & First new \\\\",
        "\\midrule",
        *panel_a_lines,
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\vspace{6pt}",
        "\\textbf{(b) Rotation latency and committee exposure window from snapshot}\\\\[2pt]",
        "\\begin{tabular}{@{}lccccc@{}}",
        "\\toprule",
        "Protocol & Act.\\ (v) & Act.\\ (s) & Retire (v) & Retire (s) & Notice $\\Delta$ (v) \\\\",
        "\\midrule",
        *panel_b_lines,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]

    csv_path = out_dir / "table_e6_shifted.csv"
    tex_path = out_dir / "table_e6_shifted.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, "\n".join(tex_lines))
    return csv_path, tex_path


# ---------------------------------------------------------------------------- driver


def build_all(results_dir: Path, out_dir: Path) -> list[Path]:
    """Build all figures and tables whose source experiment directories exist under `results_dir`.

    Raises `FileNotFoundError` if none of the four expected experiment directories contain their
    required CSV inputs.
    """
    e1_summary_path = results_dir / "e1_happy" / "summary.csv"
    e1_boundary_path = results_dir / "e1_happy" / "boundary_profile.csv"
    e2_summary_path = results_dir / "e2_epoch_length" / "summary.csv"
    e3a_summary_path = results_dir / "e3a_failures" / "summary.csv"
    e5_overhead_path = results_dir / "e5_overhead" / "overhead.csv"

    e1_rows = read_summary_csv(e1_summary_path) if e1_summary_path.is_file() else None
    e1_boundary = read_boundary_csv(e1_boundary_path) if e1_boundary_path.is_file() else None
    e2_rows = read_summary_csv(e2_summary_path) if e2_summary_path.is_file() else None
    e3a_rows = read_summary_csv(e3a_summary_path) if e3a_summary_path.is_file() else None
    e5_rows = read_overhead_csv(e5_overhead_path) if e5_overhead_path.is_file() else None

    if all(x is None for x in (e1_rows, e1_boundary, e2_rows, e3a_rows, e5_rows)):
        raise FileNotFoundError(
            f"no experiment CSVs found under {results_dir} "
            "(expected e1_happy, e2_epoch_length, e3a_failures, or e5_overhead)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    if e1_rows is not None or e3a_rows is not None:
        generated.extend(build_table_cost_per_handoff(e1_rows, e3a_rows, e5_rows, out_dir))
        generated.extend(build_table_e6_shifted(e1_rows, e1_boundary, e3a_rows, out_dir))

    if e1_boundary is not None:
        generated.extend(build_fig_e1_boundary(e1_boundary, out_dir))

    if e3a_rows is not None:
        generated.extend(build_fig_e3a_failures(e3a_rows, out_dir))

    if e2_rows is not None:
        generated.extend(build_fig_e2_epoch_length(e2_rows, out_dir))

    if e5_rows is not None:
        generated.extend(build_table_e5_overhead(e5_rows, out_dir))

    return generated


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate pgfplots-ready CSVs and standalone LNCS LaTeX/pgfplots snippets."
    )
    parser.add_argument("--results", type=Path, default=Path("results"), help="Input results directory")
    parser.add_argument("--out", type=Path, default=Path("figures"), help="Output figures directory")
    args = parser.parse_args(argv)

    generated = build_all(args.results, args.out)
    print(f"Generated {len(generated)} files in {args.out}:")
    for path in generated:
        print(f"  {path}")


if __name__ == "__main__":
    main()
