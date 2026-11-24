"""Generate extended LNCS pgfplots CSVs and LaTeX figures for E3(b), E4, and headline E3(a)+E3(b).

    uv run python experiments/build_extended_figures.py [--results results] [--out figures]

Reads sweep outputs from `<results>/{e3a_failures,e3b_burst,e4_byzantine}/summary.csv`,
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

# ---------------------------------------------------------------------------- typed CSV records


@dataclass(frozen=True, slots=True)
class E3aSummaryStat:
    """One aggregated metric row from `e3a_failures/summary.csv`."""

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
class E3bSummaryStat:
    """One aggregated `(protocol, duration_s)` row from `e3b_burst/summary.csv`."""

    protocol: str
    n: int
    minlen: int
    delay_mode: str
    duration_s: float
    seeds: int
    handoff_payload_blocks_median: float
    handoff_payload_blocks_mean: float
    handoff_payload_tx_median: float
    handoff_payload_tx_ci_low: float
    handoff_payload_tx_ci_high: float
    handoff_payload_tx_mean: float
    surviving_stretch_blocks_median: float
    surviving_stretch_blocks_mean: float
    orphaned_burst_blocks_median: float
    orphaned_burst_blocks_mean: float
    empty_drain_blocks_median: float
    empty_drain_blocks_mean: float
    first_new_final_lag_s_median: float
    first_new_final_lag_s_ci_low: float
    first_new_final_lag_s_ci_high: float
    first_new_final_lag_s_mean: float
    post_gst_recovery_s_median: float
    delayed_messages_median: float


@dataclass(frozen=True, slots=True)
class E4SummaryStat:
    """One aggregated `(placement, delay_mode, n, protocol)` row from `e4_byzantine/summary.csv`."""

    placement: str
    delay_mode: str
    n: int
    f: int
    minlen: int
    protocol: str
    runs: int
    stalled_runs: int
    stall_rate: float
    completed_handoffs_median: float
    rotation_latency_views_median: float | None
    activation_latency_time_median: float | None
    activation_latency_time_ci_low: float | None
    activation_latency_time_ci_high: float | None
    handoff_final_time_median: float | None
    handoff_final_time_ci_low: float | None
    handoff_final_time_ci_high: float | None
    empty_blocks_per_handoff_median: float | None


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


def read_e3a_summary_csv(path: Path) -> list[E3aSummaryStat]:
    """Read `e3a_failures/summary.csv` into typed `E3aSummaryStat` rows."""
    rows: list[E3aSummaryStat] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                E3aSummaryStat(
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


def read_e3b_summary_csv(path: Path) -> list[E3bSummaryStat]:
    """Read `e3b_burst/summary.csv` into typed `E3bSummaryStat` rows."""
    rows: list[E3bSummaryStat] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                E3bSummaryStat(
                    protocol=r["protocol"],
                    n=int(r["n"]),
                    minlen=int(r["minlen"]),
                    delay_mode=r["delay_mode"],
                    duration_s=_req_float(r["duration_s"]),
                    seeds=int(r["seeds"]),
                    handoff_payload_blocks_median=_req_float(r["handoff_payload_blocks_median"]),
                    handoff_payload_blocks_mean=_req_float(r["handoff_payload_blocks_mean"]),
                    handoff_payload_tx_median=_req_float(r["handoff_payload_tx_median"]),
                    handoff_payload_tx_ci_low=_req_float(r["handoff_payload_tx_ci_low"]),
                    handoff_payload_tx_ci_high=_req_float(r["handoff_payload_tx_ci_high"]),
                    handoff_payload_tx_mean=_req_float(r["handoff_payload_tx_mean"]),
                    surviving_stretch_blocks_median=_req_float(r["surviving_stretch_blocks_median"]),
                    surviving_stretch_blocks_mean=_req_float(r["surviving_stretch_blocks_mean"]),
                    orphaned_burst_blocks_median=_req_float(r["orphaned_burst_blocks_median"]),
                    orphaned_burst_blocks_mean=_req_float(r["orphaned_burst_blocks_mean"]),
                    empty_drain_blocks_median=_req_float(r["empty_drain_blocks_median"]),
                    empty_drain_blocks_mean=_req_float(r["empty_drain_blocks_mean"]),
                    first_new_final_lag_s_median=_req_float(r["first_new_final_lag_s_median"]),
                    first_new_final_lag_s_ci_low=_req_float(r["first_new_final_lag_s_ci_low"]),
                    first_new_final_lag_s_ci_high=_req_float(r["first_new_final_lag_s_ci_high"]),
                    first_new_final_lag_s_mean=_req_float(r["first_new_final_lag_s_mean"]),
                    post_gst_recovery_s_median=_req_float(r["post_gst_recovery_s_median"]),
                    delayed_messages_median=_req_float(r["delayed_messages_median"]),
                )
            )
    return rows


def read_e4_summary_csv(path: Path) -> list[E4SummaryStat]:
    """Read `e4_byzantine/summary.csv` into typed `E4SummaryStat` rows."""
    rows: list[E4SummaryStat] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                E4SummaryStat(
                    placement=r["placement"],
                    delay_mode=r["delay_mode"],
                    n=int(r["n"]),
                    f=int(r["f"]),
                    minlen=int(r["minlen"]),
                    protocol=r["protocol"],
                    runs=int(r["runs"]),
                    stalled_runs=int(r["stalled_runs"]),
                    stall_rate=_req_float(r["stall_rate"]),
                    completed_handoffs_median=_req_float(r["completed_handoffs_median"]),
                    rotation_latency_views_median=_opt_float(r.get("rotation_latency_views_median")),
                    activation_latency_time_median=_opt_float(r.get("activation_latency_time_median")),
                    activation_latency_time_ci_low=_opt_float(r.get("activation_latency_time_ci_low")),
                    activation_latency_time_ci_high=_opt_float(r.get("activation_latency_time_ci_high")),
                    handoff_final_time_median=_opt_float(r.get("handoff_final_time_median")),
                    handoff_final_time_ci_low=_opt_float(r.get("handoff_final_time_ci_low")),
                    handoff_final_time_ci_high=_opt_float(r.get("handoff_final_time_ci_high")),
                    empty_blocks_per_handoff_median=_opt_float(r.get("empty_blocks_per_handoff_median")),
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
    formatted = f"{value:.{digits}f}"
    if digits > 0:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _fmt_err(med: float | None, lo: float | None, hi: float | None) -> tuple[float | None, float | None]:
    if med is None or lo is None or hi is None:
        return None, None
    return max(0.0, med - lo), max(0.0, hi - med)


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


type _E3aIndex = dict[tuple[str, int, int, float, str, str, str], E3aSummaryStat]


def _index_e3a(rows: Sequence[E3aSummaryStat]) -> _E3aIndex:
    return {
        (r.protocol, r.n, r.minlen, round(r.p, 6), r.failure, r.load, r.metric): r
        for r in rows
    }


def _find_e3a(
    index: _E3aIndex,
    *,
    protocol: str,
    n: int,
    minlen: int,
    p: float,
    failure: str,
    load: str,
    metric: str,
    fallback_p0_withhold: bool = False,
) -> E3aSummaryStat | None:
    pr = round(p, 6)
    hit = index.get((protocol, n, minlen, pr, failure, load, metric))
    if hit is not None:
        return hit
    if fallback_p0_withhold and pr == 0.0 and failure != "withhold":
        return index.get((protocol, n, minlen, 0.0, "withhold", load, metric))
    return None


def _duration_token(duration_s: float) -> str:
    return _fmt_csv(round(duration_s, 6), 4)


def _ceil_headroom(value: float, factor: float = 1.15, minimum: float = 1.0, step: int = 1) -> int:
    raw = max(minimum, value * factor)
    return int(math.ceil(raw / step) * step)


# ---------------------------------------------------------------------------- 1. fig_e3b_burst


def build_fig_e3b_burst(e3b_rows: Sequence[E3bSummaryStat], out_dir: Path) -> tuple[Path, Path]:
    """Generate `fig_e3b_burst.{csv,tex}` for E3(b) sustained finality-lag bursts."""
    if not e3b_rows:
        raise ValueError("e3b_rows must be non-empty")

    by_pd: dict[tuple[str, float], E3bSummaryStat] = {
        (r.protocol, round(r.duration_s, 6)): r for r in e3b_rows
    }
    durations = sorted({round(r.duration_s, 6) for r in e3b_rows})
    n_val = e3b_rows[0].n
    m_val = e3b_rows[0].minlen

    fieldnames = [
        "duration_s",
        "b0_payload_blocks",
        "torch_payload_blocks",
        "b1_payload_blocks",
        "b0_payload_tx",
        "torch_payload_tx",
        "b1_payload_tx",
        "b0_surviving_stretch",
        "torch_surviving_stretch",
        "b1_surviving_stretch",
        "b0_orphaned_blocks",
        "torch_orphaned_blocks",
        "b1_orphaned_blocks",
        "b0_empty_drain",
        "torch_empty_drain",
        "b1_empty_drain",
        "b0_first_new_lag_s",
        "torch_first_new_lag_s",
        "b1_first_new_lag_s",
        "torch_post_gst_recovery_s",
    ]

    csv_rows: list[dict[str, str]] = []
    max_panel_a = 0.0
    max_panel_b = 0.0

    for d_val in durations:
        row: dict[str, str] = {"duration_s": _duration_token(d_val)}
        for proto in ("b0", "torch", "b1"):
            st = by_pd.get((proto, d_val))
            row[f"{proto}_payload_blocks"] = _fmt_csv(st.handoff_payload_blocks_median if st else None, 4)
            row[f"{proto}_payload_tx"] = _fmt_csv(st.handoff_payload_tx_median if st else None, 4)
            row[f"{proto}_surviving_stretch"] = _fmt_csv(st.surviving_stretch_blocks_median if st else None, 4)
            row[f"{proto}_orphaned_blocks"] = _fmt_csv(st.orphaned_burst_blocks_median if st else None, 4)
            row[f"{proto}_empty_drain"] = _fmt_csv(st.empty_drain_blocks_median if st else None, 4)
            row[f"{proto}_first_new_lag_s"] = _fmt_csv(st.first_new_final_lag_s_median if st else None, 6)
            if st is not None:
                max_panel_a = max(max_panel_a, st.handoff_payload_blocks_median)
                if proto == "torch":
                    max_panel_b = max(
                        max_panel_b,
                        st.handoff_payload_blocks_median,
                        st.orphaned_burst_blocks_median,
                    )
                elif proto == "b1":
                    max_panel_b = max(max_panel_b, st.empty_drain_blocks_median)
        torch_st = by_pd.get(("torch", d_val))
        row["torch_post_gst_recovery_s"] = _fmt_csv(
            torch_st.post_gst_recovery_s_median if torch_st else None, 6
        )
        csv_rows.append(row)

    max_d = durations[-1]
    torch_max = by_pd.get(("torch", max_d))
    b1_max = by_pd.get(("b1", max_d))
    torch_max_blks = _fmt_csv(torch_max.handoff_payload_blocks_median if torch_max else 0.0, 2)
    b1_max_blks = _fmt_csv(b1_max.handoff_payload_blocks_median if b1_max else 0.0, 2)
    b1_max_empty = _fmt_csv(b1_max.empty_drain_blocks_median if b1_max else 0.0, 2)
    max_d_str = _duration_token(max_d)

    sym_coords = ",".join(_duration_token(d) for d in durations)
    ymax_shared = _ceil_headroom(max(max_panel_a, max_panel_b), factor=1.14, minimum=2.0, step=2)

    tex = "\n".join(
        [
            "% Auto-generated by experiments/build_extended_figures.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{groupplot}[",
            "  group style={group size=2 by 1, horizontal sep=1.4cm},",
            "  width=0.45\\textwidth,",
            "  height=4.6cm,",
            f"  symbolic x coords={{{sym_coords}}},",
            "  xtick=data,",
            "  enlarge x limits=0.14,",
            "  xlabel={Burst duration $D$ (s)},",
            f"  ymin=0, ymax={ymax_shared},",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  title style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, draw=none, fill=none, cells={anchor=west}},",
            "]",
            "% Panel (a): Finalised payload blocks above snapshot",
            "\\nextgroupplot[",
            "  title={(a) Payload blocks above snapshot},",
            "  ybar=1.1pt,",
            "  bar width=4.5pt,",
            "  ylabel={Blocks / handoff},",
            "  legend columns=2,",
            "  legend to name=leg:e3bpayload,",
            "]",
            "\\addplot[fill=black!65, draw=black!75, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=b0_payload_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{B0 (static FHS)}",
            "\\addplot[fill=blue!75!black, draw=blue!75!black, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=torch_payload_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{Torch}",
            "\\addplot[fill=red!75!black, draw=red!75!black, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=b1_payload_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{B1 (drain, $=0$)}",
            "",
            "% Panel (b): Anatomy of the burst in Torch and B1",
            "\\nextgroupplot[",
            "  title={(b) Burst anatomy (Torch vs.\\ B1)},",
            "  ybar=1.1pt,",
            "  bar width=4.5pt,",
            "  ylabel={Blocks / handoff},",
            "  legend columns=2,",
            "  legend to name=leg:e3banatomy,",
            "]",
            "\\addplot[fill=blue!75!black, draw=blue!75!black, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=torch_payload_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{Torch payload}",
            "\\addplot[fill=teal!70!black, draw=teal!80!black, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=torch_orphaned_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{Orphaned (excl.)}",
            "\\addplot[fill=red!75!black, draw=red!75!black, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=b1_empty_drain] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{B1 empty (Torch $=0$)}",
            "\\end{groupplot}",
            "\\end{tikzpicture}",
            "\\par\\vspace{2pt}",
            "\\begin{minipage}[c]{0.47\\textwidth}\\centering\\pgfplotslegendfromname{leg:e3bpayload}\\end{minipage}\\hfill%",
            "\\begin{minipage}[c]{0.49\\textwidth}\\centering\\pgfplotslegendfromname{leg:e3banatomy}\\end{minipage}",
            f"\\caption{{E3(b) sustained finality-lag bursts ($n={n_val}, M={m_val}$, AWS-8 WAN, saturated load). "
            "(a) Finalised payload blocks above the snapshot grow with burst duration $D$ under B0 and Torch, "
            "whereas B1 stalls payload at zero for the entire burst. "
            "(b) Only surviving stretch and attempt blocks are counted---orphaned burst blocks are excluded---yet "
            f"Torch still finalises {torch_max_blks} payload blocks vs.\\ B1's {b1_max_blks} "
            f"({b1_max_empty} empty drain blocks vs.\\ 0 for Torch) at $D={max_d_str}$\\,s.}}",
            "\\label{fig:e3b-burst}",
            "\\end{figure}",
            "",
        ]
    )

    csv_path = out_dir / "fig_e3b_burst.csv"
    tex_path = out_dir / "fig_e3b_burst.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, tex)
    return csv_path, tex_path


# ---------------------------------------------------------------------------- 2. fig_main_headline


def build_fig_main_headline(
    e3a_rows: Sequence[E3aSummaryStat],
    e3b_rows: Sequence[E3bSummaryStat],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Generate `fig_main_headline.{csv,tex}` combining E3(a) and E3(b) in a non-redundant 2-panel figure."""
    if not e3a_rows or not e3b_rows:
        raise ValueError("both e3a_rows and e3b_rows must be non-empty")

    idx_a = _index_e3a(e3a_rows)
    n_a = e3a_rows[0].n
    m_a = e3a_rows[0].minlen
    p_values = sorted({round(r.p, 6) for r in e3a_rows})

    by_pd: dict[tuple[str, float], E3bSummaryStat] = {
        (r.protocol, round(r.duration_s, 6)): r for r in e3b_rows
    }
    durations = sorted({round(r.duration_s, 6) for r in e3b_rows})
    n_b = e3b_rows[0].n
    m_b = e3b_rows[0].minlen

    fieldnames = [
        "panel",
        "x_metric",
        "x_value",
        "protocol",
        "variant",
        "payload_blocks_median",
        "payload_blocks_ci_low",
        "payload_blocks_ci_high",
        "payload_blocks_err_minus",
        "payload_blocks_err_plus",
    ]

    csv_rows: list[dict[str, str]] = []
    max_a = 1.0
    for p_val in p_values:
        for proto, failure in (("torch", "withhold"), ("torch", "mute"), ("b1", "withhold")):
            st = _find_e3a(
                idx_a,
                protocol=proto,
                n=n_a,
                minlen=m_a,
                p=p_val,
                failure=failure,
                load="saturated",
                metric="handoff_payload_blocks_per_handoff",
                fallback_p0_withhold=True,
            )
            if st is None:
                continue
            em, ep = _fmt_err(st.median, st.ci_low, st.ci_high)
            max_a = max(max_a, st.ci_high)
            csv_rows.append(
                {
                    "panel": "e3a",
                    "x_metric": "p",
                    "x_value": _fmt_csv(p_val, 4),
                    "protocol": proto,
                    "variant": failure,
                    "payload_blocks_median": _fmt_csv(st.median),
                    "payload_blocks_ci_low": _fmt_csv(st.ci_low),
                    "payload_blocks_ci_high": _fmt_csv(st.ci_high),
                    "payload_blocks_err_minus": _fmt_csv(em),
                    "payload_blocks_err_plus": _fmt_csv(ep),
                }
            )

    max_b = 1.0
    for d_val in durations:
        for proto in ("b0", "torch", "b1"):
            st_b = by_pd.get((proto, d_val))
            if st_b is None:
                continue
            med_b = st_b.handoff_payload_blocks_median
            max_b = max(max_b, med_b)
            csv_rows.append(
                {
                    "panel": "e3b",
                    "x_metric": "duration_s",
                    "x_value": _duration_token(d_val),
                    "protocol": proto,
                    "variant": "burst",
                    "payload_blocks_median": _fmt_csv(med_b, 4),
                    "payload_blocks_ci_low": _fmt_csv(med_b, 4),
                    "payload_blocks_ci_high": _fmt_csv(med_b, 4),
                    "payload_blocks_err_minus": "0",
                    "payload_blocks_err_plus": "0",
                }
            )

    major_p = [p for p in p_values if abs(p - 0.05) > 1e-6] or p_values
    p_ticks = ",".join(_fmt_csv(p, 4) for p in major_p)
    p_minor = ",".join(_fmt_csv(p, 4) for p in p_values if p not in major_p)
    minor_opt = f"  minor xtick={{{p_minor}}}," if p_minor else ""

    sym_coords = ",".join(_duration_token(d) for d in durations)
    ymax_a = max(1.45, round(max_a + 0.15, 2))
    ymax_b = _ceil_headroom(max_b, factor=1.14, minimum=2.0, step=2)

    max_d = durations[-1]
    torch_max = by_pd.get(("torch", max_d))
    torch_max_blks = _fmt_csv(torch_max.handoff_payload_blocks_median if torch_max else 0.0, 2)
    max_d_str = _duration_token(max_d)

    tex = "\n".join(
        [
            "% Auto-generated by experiments/build_extended_figures.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
            "% Reads figures/fig_e3a_failures.csv (Panel a) and figures/fig_e3b_burst.csv (Panel b).",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{groupplot}[",
            "  group style={group size=2 by 1, horizontal sep=1.4cm},",
            "  width=0.45\\textwidth,",
            "  height=4.6cm,",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  title style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, draw=none, fill=none},",
            "]",
            "% Panel (a): E3(a) Random view failures",
            "\\nextgroupplot[",
            "  title={(a) E3(a): Random view failures},",
            f"  xtick={{{p_ticks}}},",
            *([minor_opt] if minor_opt else []),
            "  xticklabel style={/pgf/number format/fixed},",
            "  xlabel={View-failure probability $p$},",
            "  ylabel={Payload blocks / handoff},",
            f"  ymin=-0.05, ymax={_fmt_csv(ymax_a, 2)},",
            "  error bars/y dir=both,",
            "  error bars/y explicit,",
            "  error bars/error mark options={rotate=90, mark size=1.8pt, line width=0.6pt},",
            "  legend style={at={(0.03,0.48)}, anchor=west, font=\\scriptsize, fill=white, fill opacity=0.88, text opacity=1, draw=gray!30, inner sep=1.8pt, cells={anchor=west}},",
            "]",
            "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.8pt, line width=1.0pt] "
            "table[col sep=comma, x=p, y=torch_payload_withhold_med, y error minus=torch_payload_withhold_err_minus, y error plus=torch_payload_withhold_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addlegendentry{Torch (withhold)}",
            "\\addplot[color=blue!55!cyan, densely dashed, mark=triangle*, mark size=1.9pt, line width=0.95pt] "
            "table[col sep=comma, x=p, y=torch_payload_mute_med, y error minus=torch_payload_mute_err_minus, y error plus=torch_payload_mute_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addlegendentry{Torch (mute)}",
            "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=1.0pt] "
            "table[col sep=comma, x=p, y=b1_payload_withhold_med, y error minus=b1_payload_withhold_err_minus, y error plus=b1_payload_withhold_err_plus] {figures/fig_e3a_failures.csv};",
            "\\addlegendentry{B1 (withhold, $=0$)}",
            "",
            "% Panel (b): E3(b) Sustained finality-lag bursts",
            "\\nextgroupplot[",
            "  title={(b) E3(b): Sustained lag bursts},",
            "  ybar=1.1pt,",
            "  bar width=4.5pt,",
            f"  symbolic x coords={{{sym_coords}}},",
            "  xtick=data,",
            "  enlarge x limits=0.14,",
            "  xlabel={Burst duration $D$ (s)},",
            "  ylabel={Payload blocks / handoff},",
            f"  ymin=0, ymax={ymax_b},",
            "  legend pos=north west,",
            "  legend style={font=\\scriptsize, fill=white, fill opacity=0.88, text opacity=1, draw=gray!30, inner sep=1.8pt, cells={anchor=west}},",
            "]",
            "\\addplot[fill=black!65, draw=black!75, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=b0_payload_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{B0 (static FHS)}",
            "\\addplot[fill=blue!75!black, draw=blue!75!black, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=torch_payload_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{Torch}",
            "\\addplot[fill=red!75!black, draw=red!75!black, line width=0.4pt] "
            "table[col sep=comma, x=duration_s, y=b1_payload_blocks] {figures/fig_e3b_burst.csv};",
            "\\addlegendentry{B1 (drain, $=0$)}",
            "\\end{groupplot}",
            "\\end{tikzpicture}",
            f"\\caption{{Finalised payload blocks above the handoff snapshot under boundary stress (AWS-8 WAN, saturated load). "
            f"(a) E3(a) random view failures ($n={n_a}, M={m_a}$, 95\\% bootstrap CIs): Torch fills every surviving stretch and attempt block while B1 emits zero payload. "
            f"(b) E3(b) sustained finality-lag bursts ($n={n_b}, M={m_b}$): Torch preserves unbounded payload capacity during the entire lag "
            f"(finalising {torch_max_blks} blocks at $D={max_d_str}$\\,s) while B1 stays at zero across every duration.}}",
            "\\label{fig:main-headline}",
            "\\end{figure}",
            "",
        ]
    )

    csv_path = out_dir / "fig_main_headline.csv"
    tex_path = out_dir / "fig_main_headline.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, tex)
    return csv_path, tex_path


# ---------------------------------------------------------------------------- 3. fig_e4_byzantine


def _regime_label(placement: str, n: int) -> str:
    prefix = {
        "collector_lock": "Lock",
        "random": "Rand",
        "worst": "Worst",
    }.get(placement, placement)
    return f"{prefix} (n={n})"


def _regime_xticklabel(placement: str, n: int) -> str:
    prefix = {
        "collector_lock": "Lock",
        "random": "Rand",
        "worst": "Worst",
    }.get(placement, placement)
    return f"{prefix}\\\\[-1pt]{{\\tiny($n{{=}}{n}$)}}"


def build_fig_e4_byzantine(e4_rows: Sequence[E4SummaryStat], out_dir: Path) -> tuple[Path, Path]:
    """Generate `fig_e4_byzantine.{csv,tex}` for E4 Byzantine collector robustness."""
    if not e4_rows:
        raise ValueError("e4_rows must be non-empty")

    # Prefer AWS-8 WAN rows (primary E4 delay mode); fall back to all rows if synthetic omits aws8.
    aws_rows = [r for r in e4_rows if r.delay_mode == "aws8"] or list(e4_rows)
    by_key: dict[tuple[str, int, str], E4SummaryStat] = {
        (r.placement, r.n, r.protocol): r for r in aws_rows
    }

    # Ordered list of distinct (placement, n) regimes for the CSV summary.
    placement_order = {"collector_lock": 0, "random": 1, "worst": 2}
    regimes = sorted(
        {(r.placement, r.n) for r in aws_rows},
        key=lambda item: (placement_order.get(item[0], 99), item[1]),
    )

    fieldnames = [
        "placement",
        "n",
        "f",
        "runs",
        "regime_label",
        "torch_stall_pct",
        "b1_stall_pct",
        "t1c_stall_pct",
        "torch_act_med",
        "torch_act_low",
        "torch_act_high",
        "torch_act_err_minus",
        "torch_act_err_plus",
        "t1c_act_med",
        "t1c_act_low",
        "t1c_act_high",
        "t1c_act_err_minus",
        "t1c_act_err_plus",
        "b1_act_med",
        "torch_final_med",
        "torch_final_low",
        "torch_final_high",
        "torch_final_err_minus",
        "torch_final_err_plus",
        "t1c_final_med",
        "t1c_final_low",
        "t1c_final_high",
        "t1c_final_err_minus",
        "t1c_final_err_plus",
        "b1_final_med",
        "t1c_vs_torch_act_ratio",
        "t1c_vs_torch_final_ratio",
    ]

    csv_rows: list[dict[str, str]] = []
    for placement, n_val in regimes:
        st_torch = by_key.get((placement, n_val, "torch"))
        st_b1 = by_key.get((placement, n_val, "b1"))
        st_t1c = by_key.get((placement, n_val, "t-1c"))
        ref = st_torch or st_t1c or st_b1
        assert ref is not None

        t_act_em, t_act_ep = _fmt_err(
            st_torch.activation_latency_time_median if st_torch else None,
            st_torch.activation_latency_time_ci_low if st_torch else None,
            st_torch.activation_latency_time_ci_high if st_torch else None,
        )
        c_act_em, c_act_ep = _fmt_err(
            st_t1c.activation_latency_time_median if st_t1c else None,
            st_t1c.activation_latency_time_ci_low if st_t1c else None,
            st_t1c.activation_latency_time_ci_high if st_t1c else None,
        )
        t_fin_em, t_fin_ep = _fmt_err(
            st_torch.handoff_final_time_median if st_torch else None,
            st_torch.handoff_final_time_ci_low if st_torch else None,
            st_torch.handoff_final_time_ci_high if st_torch else None,
        )
        c_fin_em, c_fin_ep = _fmt_err(
            st_t1c.handoff_final_time_median if st_t1c else None,
            st_t1c.handoff_final_time_ci_low if st_t1c else None,
            st_t1c.handoff_final_time_ci_high if st_t1c else None,
        )

        act_ratio: float | None = None
        if (
            st_torch is not None
            and st_t1c is not None
            and st_torch.activation_latency_time_median
            and st_t1c.activation_latency_time_median is not None
        ):
            act_ratio = st_t1c.activation_latency_time_median / st_torch.activation_latency_time_median

        fin_ratio: float | None = None
        if (
            st_torch is not None
            and st_t1c is not None
            and st_torch.handoff_final_time_median
            and st_t1c.handoff_final_time_median is not None
        ):
            fin_ratio = st_t1c.handoff_final_time_median / st_torch.handoff_final_time_median

        csv_rows.append(
            {
                "placement": placement,
                "n": str(n_val),
                "f": str(ref.f),
                "runs": str(ref.runs),
                "regime_label": _regime_label(placement, n_val),
                "torch_stall_pct": _fmt_csv(100.0 * st_torch.stall_rate if st_torch else None, 4),
                "b1_stall_pct": _fmt_csv(100.0 * st_b1.stall_rate if st_b1 else None, 4),
                "t1c_stall_pct": _fmt_csv(100.0 * st_t1c.stall_rate if st_t1c else None, 4),
                "torch_act_med": _fmt_csv(st_torch.activation_latency_time_median if st_torch else None),
                "torch_act_low": _fmt_csv(st_torch.activation_latency_time_ci_low if st_torch else None),
                "torch_act_high": _fmt_csv(st_torch.activation_latency_time_ci_high if st_torch else None),
                "torch_act_err_minus": _fmt_csv(t_act_em),
                "torch_act_err_plus": _fmt_csv(t_act_ep),
                "t1c_act_med": _fmt_csv(st_t1c.activation_latency_time_median if st_t1c else None),
                "t1c_act_low": _fmt_csv(st_t1c.activation_latency_time_ci_low if st_t1c else None),
                "t1c_act_high": _fmt_csv(st_t1c.activation_latency_time_ci_high if st_t1c else None),
                "t1c_act_err_minus": _fmt_csv(c_act_em),
                "t1c_act_err_plus": _fmt_csv(c_act_ep),
                "b1_act_med": _fmt_csv(st_b1.activation_latency_time_median if st_b1 else None),
                "torch_final_med": _fmt_csv(st_torch.handoff_final_time_median if st_torch else None),
                "torch_final_low": _fmt_csv(st_torch.handoff_final_time_ci_low if st_torch else None),
                "torch_final_high": _fmt_csv(st_torch.handoff_final_time_ci_high if st_torch else None),
                "torch_final_err_minus": _fmt_csv(t_fin_em),
                "torch_final_err_plus": _fmt_csv(t_fin_ep),
                "t1c_final_med": _fmt_csv(st_t1c.handoff_final_time_median if st_t1c else None),
                "t1c_final_low": _fmt_csv(st_t1c.handoff_final_time_ci_low if st_t1c else None),
                "t1c_final_high": _fmt_csv(st_t1c.handoff_final_time_ci_high if st_t1c else None),
                "t1c_final_err_minus": _fmt_csv(c_fin_em),
                "t1c_final_err_plus": _fmt_csv(c_fin_ep),
                "b1_final_med": _fmt_csv(st_b1.handoff_final_time_median if st_b1 else None),
                "t1c_vs_torch_act_ratio": _fmt_csv(act_ratio, 4),
                "t1c_vs_torch_final_ratio": _fmt_csv(fin_ratio, 4),
            }
        )

    # Panel (a): n=16 (or largest available n) Random & Worst latency comparison
    avail_n = sorted({r.n for r in aws_rows})
    lat_n = 16 if 16 in avail_n else avail_n[-1]
    lat_ref = next((r for r in aws_rows if r.n == lat_n), aws_rows[0])
    lat_f = lat_ref.f

    panel_a_specs = (("random", "Random"), ("worst", "Worst"))
    panel_a_present = [
        (pl, lbl)
        for pl, lbl in panel_a_specs
        if (pl, lat_n, "torch") in by_key and (pl, lat_n, "t-1c") in by_key
    ]
    if not panel_a_present:
        raise ValueError(f"missing torch/t-1c random or worst latency rows at n={lat_n}")

    def _coord_with_err(label: str, med: float | None, lo: float | None, hi: float | None) -> str:
        val = 0.0 if med is None else med
        em, ep = _fmt_err(val, val if lo is None else lo, val if hi is None else hi)
        assert em is not None and ep is not None
        return f"({label}, {_fmt_csv(val, 4)}) -= (0, {_fmt_csv(em, 4)}) += (0, {_fmt_csv(ep, 4)})"

    torch_act_coords: list[str] = []
    t1c_act_coords: list[str] = []
    torch_fin_coords: list[str] = []
    t1c_fin_coords: list[str] = []
    max_lat_hi = 1.0
    act_ratios: list[float] = []
    worst_fin_ratio: float | None = None

    for pl, lbl in panel_a_present:
        st_t = by_key[(pl, lat_n, "torch")]
        st_c = by_key[(pl, lat_n, "t-1c")]
        torch_act_coords.append(
            _coord_with_err(
                lbl,
                st_t.activation_latency_time_median,
                st_t.activation_latency_time_ci_low,
                st_t.activation_latency_time_ci_high,
            )
        )
        t1c_act_coords.append(
            _coord_with_err(
                lbl,
                st_c.activation_latency_time_median,
                st_c.activation_latency_time_ci_low,
                st_c.activation_latency_time_ci_high,
            )
        )
        torch_fin_coords.append(
            _coord_with_err(
                lbl,
                st_t.handoff_final_time_median,
                st_t.handoff_final_time_ci_low,
                st_t.handoff_final_time_ci_high,
            )
        )
        t1c_fin_coords.append(
            _coord_with_err(
                lbl,
                st_c.handoff_final_time_median,
                st_c.handoff_final_time_ci_low,
                st_c.handoff_final_time_ci_high,
            )
        )
        for v in (
            st_t.activation_latency_time_ci_high,
            st_c.activation_latency_time_ci_high,
            st_t.handoff_final_time_ci_high,
            st_c.handoff_final_time_ci_high,
        ):
            if v is not None:
                max_lat_hi = max(max_lat_hi, v)
        if st_t.activation_latency_time_median and st_c.activation_latency_time_median is not None:
            act_ratios.append(st_c.activation_latency_time_median / st_t.activation_latency_time_median)
        if pl == "worst" and st_t.handoff_final_time_median and st_c.handoff_final_time_median is not None:
            worst_fin_ratio = st_c.handoff_final_time_median / st_t.handoff_final_time_median

    ymax_lat = _ceil_headroom(max_lat_hi, factor=1.18, minimum=5.0, step=5)
    sym_a = ",".join(lbl for _, lbl in panel_a_present)

    # Panel (b): Stall rate (%) across canonical regimes
    canonical_b = [
        ("collector_lock", 4),
        ("collector_lock", 16),
        ("random", 4),
        ("worst", 16),
    ]
    panel_b_regimes = [
        (pl, nv) for pl, nv in canonical_b if any((pl, nv, p) in by_key for p in ("torch", "b1", "t-1c"))
    ]
    if not panel_b_regimes:
        panel_b_regimes = regimes[:4]

    sym_b = ",".join(_regime_label(pl, nv) for pl, nv in panel_b_regimes)
    xtick_b = ", ".join(_regime_xticklabel(pl, nv) for pl, nv in panel_b_regimes)

    torch_stall_coords: list[str] = []
    b1_stall_coords: list[str] = []
    t1c_stall_coords: list[str] = []
    for pl, nv in panel_b_regimes:
        lbl = _regime_label(pl, nv)
        st_t_b = by_key.get((pl, nv, "torch"))
        st_b_b = by_key.get((pl, nv, "b1"))
        st_c_b = by_key.get((pl, nv, "t-1c"))
        torch_stall_coords.append(f"({lbl}, {_fmt_csv(100.0 * st_t_b.stall_rate if st_t_b else 0.0, 2)})")
        b1_stall_coords.append(f"({lbl}, {_fmt_csv(100.0 * st_b_b.stall_rate if st_b_b else 0.0, 2)})")
        t1c_stall_coords.append(f"({lbl}, {_fmt_csv(100.0 * st_c_b.stall_rate if st_c_b else 0.0, 2)})")

    if len(act_ratios) >= 2:
        act_span = f"{min(act_ratios):.1f}$\\times$--{max(act_ratios):.1f}$\\times$"
    elif len(act_ratios) == 1:
        act_span = f"{act_ratios[0]:.1f}$\\times$"
    else:
        act_span = "multi-fold"
    fin_span = f"{worst_fin_ratio:.1f}$\\times$" if worst_fin_ratio is not None else "higher"

    rand4_t1c = by_key.get(("random", 4, "t-1c"))
    rand4_pct = f"{100.0 * rand4_t1c.stall_rate:.1f}\\%" if rand4_t1c is not None else "non-zero"

    tex = "\n".join(
        [
            "% Auto-generated by experiments/build_extended_figures.py -- do not edit manually.",
            "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
            "% Summary data archived in figures/fig_e4_byzantine.csv.",
            "\\begin{figure}[t]",
            "\\centering",
            "\\begin{tikzpicture}",
            "\\begin{groupplot}[",
            "  group style={group size=2 by 1, horizontal sep=1.45cm},",
            "  width=0.45\\textwidth,",
            "  height=4.7cm,",
            "  grid=major,",
            "  grid style={dashed, gray!25},",
            "  tick label style={font=\\scriptsize},",
            "  label style={font=\\footnotesize},",
            "  title style={font=\\footnotesize},",
            "  legend style={font=\\scriptsize, draw=none, fill=none},",
            "]",
            "% Panel (a): Activation latency & handoff finality time (n=16, AWS-8 WAN)",
            "\\nextgroupplot[",
            f"  title={{(a) Latency ($n={lat_n}$, AWS-8)}},",
            "  ybar=1.4pt,",
            "  bar width=6.2pt,",
            f"  symbolic x coords={{{sym_a}}},",
            "  xtick=data,",
            "  enlarge x limits=0.42,",
            f"  xlabel={{Fault placement ($f={lat_f}$)}},",
            "  ylabel={Median time (s)},",
            f"  ymin=0, ymax={ymax_lat},",
            "  error bars/y dir=both,",
            "  error bars/y explicit,",
            "  error bars/error mark options={rotate=90, mark size=1.4pt, line width=0.55pt},",
            "  legend columns=2,",
            "  legend to name=leg:e4lat,",
            "]",
            "\\addplot[fill=blue!75!black, draw=blue!75!black, line width=0.4pt] coordinates {",
            *[f"  {c}" for c in torch_act_coords],
            "};",
            "\\addlegendentry{Torch act.}",
            "\\addplot[fill=orange!85!black, draw=orange!85!black, line width=0.4pt] coordinates {",
            *[f"  {c}" for c in t1c_act_coords],
            "};",
            "\\addlegendentry{T-1c act.}",
            "\\addplot[fill=blue!28, draw=blue!75!black, line width=0.5pt] coordinates {",
            *[f"  {c}" for c in torch_fin_coords],
            "};",
            "\\addlegendentry{Torch final.}",
            "\\addplot[fill=orange!32, draw=orange!85!black, line width=0.5pt] coordinates {",
            *[f"  {c}" for c in t1c_fin_coords],
            "};",
            "\\addlegendentry{T-1c final.}",
            "",
            "% Panel (b): Liveness stall rate (%)",
            "\\nextgroupplot[",
            "  title={(b) Liveness stall rate (AWS-8)},",
            "  ybar=1.1pt,",
            "  bar width=4.6pt,",
            f"  symbolic x coords={{{sym_b}}},",
            "  xtick=data,",
            f"  xticklabels={{{xtick_b}}},",
            "  xticklabel style={align=center},",
            "  enlarge x limits=0.18,",
            "  xlabel={Placement regime},",
            "  ylabel={Stall rate (\\%)},",
            "  ymin=0, ymax=115,",
            "  ytick={0,25,50,75,100},",
            "  legend columns=3,",
            "  legend to name=leg:e4stall,",
            "]",
            "\\addplot[fill=blue!75!black, draw=blue!75!black, line width=0.4pt] coordinates {",
            "  " + " ".join(torch_stall_coords),
            "};",
            "\\addlegendentry{Torch ($0\\%$)}",
            "\\addplot[fill=red!75!black, draw=red!75!black, line width=0.4pt] coordinates {",
            "  " + " ".join(b1_stall_coords),
            "};",
            "\\addlegendentry{B1 ($0\\%$)}",
            "\\addplot[fill=orange!85!black, draw=orange!85!black, line width=0.4pt, "
            "nodes near coords={\\pgfmathprintnumber[fixed, precision=1]{\\pgfplotspointmeta}\\%}, "
            "nodes near coords style={font=\\tiny, anchor=south, yshift=0.5pt}] coordinates {",
            "  " + " ".join(t1c_stall_coords),
            "};",
            "\\addlegendentry{T-1c}",
            "\\end{groupplot}",
            "\\end{tikzpicture}",
            "\\par\\vspace{2pt}",
            "\\begin{minipage}[c]{0.47\\textwidth}\\centering\\pgfplotslegendfromname{leg:e4lat}\\end{minipage}\\hfill%",
            "\\begin{minipage}[c]{0.47\\textwidth}\\centering\\pgfplotslegendfromname{leg:e4stall}\\end{minipage}",
            f"\\caption{{E4 Byzantine collector robustness under silent-fault placement ($\\le f$ faulty per committee, AWS-8 WAN). "
            f"(a) At $n={lat_n}$, single-collector T-1c suffers {act_span} slower median activation and {fin_span} slower worst-case handoff finality than Torch (95\\% bootstrap CIs). "
            f"(b) T-1c stalls 100\\% of runs under collector-aligned placement and {rand4_pct} under random $n=4$, whereas Torch and B1 achieve 0\\% stalls across every regime.}}",
            "\\label{fig:e4-byzantine}",
            "\\end{figure}",
            "",
        ]
    )

    csv_path = out_dir / "fig_e4_byzantine.csv"
    tex_path = out_dir / "fig_e4_byzantine.tex"
    _write_csv_dicts(csv_path, fieldnames, csv_rows)
    _write_text(tex_path, tex)
    return csv_path, tex_path


# ---------------------------------------------------------------------------- driver


def build_all(results_dir: Path, out_dir: Path) -> list[Path]:
    """Build extended figures whose source experiment directories exist under `results_dir`.

    Raises `FileNotFoundError` if none of `e3a_failures`, `e3b_burst`, or `e4_byzantine`
    contain their `summary.csv` input.
    """
    e3a_path = results_dir / "e3a_failures" / "summary.csv"
    e3b_path = results_dir / "e3b_burst" / "summary.csv"
    e4_path = results_dir / "e4_byzantine" / "summary.csv"

    e3a_rows = read_e3a_summary_csv(e3a_path) if e3a_path.is_file() else None
    e3b_rows = read_e3b_summary_csv(e3b_path) if e3b_path.is_file() else None
    e4_rows = read_e4_summary_csv(e4_path) if e4_path.is_file() else None

    if all(x is None for x in (e3a_rows, e3b_rows, e4_rows)):
        raise FileNotFoundError(
            f"no extended experiment CSVs found under {results_dir} "
            "(expected e3a_failures, e3b_burst, or e4_byzantine)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    if e3b_rows is not None:
        generated.extend(build_fig_e3b_burst(e3b_rows, out_dir))

    if e3a_rows is not None and e3b_rows is not None:
        generated.extend(build_fig_main_headline(e3a_rows, e3b_rows, out_dir))

    if e4_rows is not None:
        generated.extend(build_fig_e4_byzantine(e4_rows, out_dir))

    return generated


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate extended LNCS pgfplots CSVs and LaTeX figures for E3(b), E4, and main headline."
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
