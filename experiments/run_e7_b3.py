"""Experiment E7: Lookahead-gated fixed-boundary baseline B3(W) vs. Torch and B1.

Evaluates the Pareto trade-off between committee rotation latency (adaptive-corruption exposure
window from snapshot to activation) and burst stall cost (empty blocks lost under sustained
finality-lag bursts) at `n = 4, L = M = 20` on the AWS-8 WAN delay model:

- Sweep 1 (`duration`): burst duration `D in (0, 2, 5, 10, 20, 30)` s starting right when each
  protocol's committee-derivation snapshot `snap_W` is certified.
- Sweep 2 (`offset_15s` and `offset_30s`): burst starting at relative epoch heights
  `estart + {4, 8, 12, 16, 18}` for fixed burst durations `D = 15 s` and `D = 30 s`.

Writes `runs.csv`, `summary.csv`, `pareto.csv`, and `metadata.json` to `--out`, and generates
LNCS pgfplots figure artifacts `fig_e7_lookahead.csv` and `fig_e7_lookahead.tex` in `--fig-out`.

Usage:
    uv run python experiments/run_e7_b3.py [--out results/e7_lookahead] [--fig-out figures] [--seeds 5]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

_SIM_ROOT = str(Path(__file__).resolve().parent.parent)
if _SIM_ROOT not in sys.path:
    sys.path.insert(0, _SIM_ROOT)

from torchsim.run import DelayKind  # noqa: E402
from torchsim.sim.b3 import B3BurstResult, protocol_label, run_b3_burst  # noqa: E402
from torchsim.sim.stats import median_ci  # noqa: E402
from torchsim.sim.traces import git_sha, write_csv, write_metadata  # noqa: E402

DEFAULT_DURATIONS: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0)
DEFAULT_OFFSETS: tuple[int, ...] = (4, 8, 12, 16, 18)
DEFAULT_LOOKAHEADS: tuple[int, ...] = (2, 5, 10)
OFFSET_BURST_D15: float = 15.0
OFFSET_BURST_D30: float = 30.0


@dataclass(frozen=True, slots=True)
class E7RunRow:
    """One recorded E7 simulation run across either Sweep 1 or Sweep 2."""

    sweep: str
    protocol: str
    base_protocol: str
    lookahead: int
    n: int
    minlen: int
    seed: int
    delay_mode: str
    delta: float
    tau: float
    duration_s: float
    burst_offset: int
    burst_start_s: float
    burst_end_s: float
    delayed_messages: int
    derivation_snapshot_height: int
    derivation_snapshot_view: int
    nominal_boundary_height: int
    first_new_view: int
    exposure_window_views: int
    exposure_window_s: float
    empty_stall_blocks: int
    handoff_payload_blocks: int
    handoff_payload_tx: int
    total_boundary_blocks: int
    attempts_proposed: int
    first_new_final_lag_s: float
    post_gst_recovery_s: float
    wall_s: float


@dataclass(frozen=True, slots=True)
class E7SummaryRow:
    """Per-`(sweep, protocol, duration_s, burst_offset)` aggregate across seeds."""

    sweep: str
    protocol: str
    base_protocol: str
    lookahead: int
    n: int
    minlen: int
    delay_mode: str
    duration_s: float
    burst_offset: int
    seeds: int
    exposure_window_views_median: float
    exposure_window_s_median: float
    empty_stall_blocks_median: float
    empty_stall_blocks_ci_low: float
    empty_stall_blocks_ci_high: float
    empty_stall_blocks_mean: float
    handoff_payload_blocks_median: float
    handoff_payload_blocks_mean: float
    handoff_payload_tx_median: float
    handoff_payload_tx_ci_low: float
    handoff_payload_tx_ci_high: float
    first_new_final_lag_s_median: float
    post_gst_recovery_s_median: float
    delayed_messages_median: float


@dataclass(frozen=True, slots=True)
class E7ParetoRow:
    """Pareto trade-off summary for one protocol: exposure window vs. burst stall cost."""

    protocol: str
    base_protocol: str
    lookahead: int
    exposure_views_happy: float
    exposure_s_happy: float
    happy_empty_blocks: float
    happy_payload_blocks: float
    d15_worst_empty_blocks: float
    d15_mean_empty_blocks: float
    d15_worst_payload_blocks: float
    d30_worst_empty_blocks: float
    d30_mean_empty_blocks: float
    d30_snap_empty_blocks: float
    d30_snap_payload_blocks: float


def _to_run_row(sweep: str, res: B3BurstResult) -> E7RunRow:
    return E7RunRow(
        sweep=sweep,
        protocol=res.protocol,
        base_protocol=res.base_protocol,
        lookahead=res.lookahead,
        n=res.n,
        minlen=res.minlen,
        seed=res.seed,
        delay_mode=res.delay_mode,
        delta=res.delta,
        tau=res.tau,
        duration_s=res.duration_s,
        burst_offset=res.burst_offset,
        burst_start_s=res.burst_start_s,
        burst_end_s=res.burst_end_s,
        delayed_messages=res.delayed_messages,
        derivation_snapshot_height=res.derivation_snapshot_height,
        derivation_snapshot_view=res.derivation_snapshot_view,
        nominal_boundary_height=res.nominal_boundary_height,
        first_new_view=res.first_new_view,
        exposure_window_views=res.exposure_window_views,
        exposure_window_s=res.exposure_window_s,
        empty_stall_blocks=res.empty_stall_blocks,
        handoff_payload_blocks=res.handoff_payload_blocks,
        handoff_payload_tx=res.handoff_payload_tx,
        total_boundary_blocks=res.total_boundary_blocks,
        attempts_proposed=res.attempts_proposed,
        first_new_final_lag_s=res.first_new_final_lag_s,
        post_gst_recovery_s=res.post_gst_recovery_s,
        wall_s=res.wall_s,
    )


def protocol_specs(lookaheads: Sequence[int] = DEFAULT_LOOKAHEADS) -> tuple[tuple[str, int], ...]:
    """Ordered `(base_protocol, lookahead)` list for E7."""
    return (("torch", 0), ("b1", 0), *(("b3", w) for w in lookaheads))


def summarise_e7(
    runs: Sequence[E7RunRow], *, lookaheads: Sequence[int] = DEFAULT_LOOKAHEADS
) -> list[E7SummaryRow]:
    """Aggregate `E7RunRow` records per `(sweep, protocol, duration_s, burst_offset)`."""
    grouped: dict[tuple[str, str, float, int], list[E7RunRow]] = defaultdict(list)
    for row in runs:
        grouped[(row.sweep, row.protocol, row.duration_s, row.burst_offset)].append(row)

    order = {protocol_label(bp, w): idx for idx, (bp, w) in enumerate(protocol_specs(lookaheads))}
    sweep_order = {"duration": 0, "offset_15s": 1, "offset_30s": 2}
    keys = sorted(
        grouped,
        key=lambda k: (sweep_order.get(k[0], 99), k[2], k[3], order.get(k[1], 99), k[1]),
    )

    rows: list[E7SummaryRow] = []
    for key in keys:
        bucket = grouped[key]
        first = bucket[0]
        exp_v = median_ci([float(r.exposure_window_views) for r in bucket], seed=0)
        exp_s = median_ci([r.exposure_window_s for r in bucket], seed=1)
        empty = median_ci([float(r.empty_stall_blocks) for r in bucket], seed=2)
        p_blk = median_ci([float(r.handoff_payload_blocks) for r in bucket], seed=3)
        p_tx = median_ci([float(r.handoff_payload_tx) for r in bucket], seed=4)
        lag = median_ci([r.first_new_final_lag_s for r in bucket], seed=5)
        post = median_ci([r.post_gst_recovery_s for r in bucket], seed=6)
        delayed = median_ci([float(r.delayed_messages) for r in bucket], seed=7)

        rows.append(
            E7SummaryRow(
                sweep=first.sweep,
                protocol=first.protocol,
                base_protocol=first.base_protocol,
                lookahead=first.lookahead,
                n=first.n,
                minlen=first.minlen,
                delay_mode=first.delay_mode,
                duration_s=first.duration_s,
                burst_offset=first.burst_offset,
                seeds=len(bucket),
                exposure_window_views_median=exp_v.median,
                exposure_window_s_median=exp_s.median,
                empty_stall_blocks_median=empty.median,
                empty_stall_blocks_ci_low=empty.ci_low,
                empty_stall_blocks_ci_high=empty.ci_high,
                empty_stall_blocks_mean=empty.mean,
                handoff_payload_blocks_median=p_blk.median,
                handoff_payload_blocks_mean=p_blk.mean,
                handoff_payload_tx_median=p_tx.median,
                handoff_payload_tx_ci_low=p_tx.ci_low,
                handoff_payload_tx_ci_high=p_tx.ci_high,
                first_new_final_lag_s_median=lag.median,
                post_gst_recovery_s_median=post.median,
                delayed_messages_median=delayed.median,
            )
        )
    return rows


def build_pareto_summary(
    summaries: Sequence[E7SummaryRow],
    *,
    lookaheads: Sequence[int] = DEFAULT_LOOKAHEADS,
) -> list[E7ParetoRow]:
    """Compute the Pareto frontier rows (exposure window vs. burst stall loss) per protocol."""
    by_proto_sweep: dict[tuple[str, str], list[E7SummaryRow]] = defaultdict(list)
    for row in summaries:
        by_proto_sweep[(row.protocol, row.sweep)].append(row)

    pareto: list[E7ParetoRow] = []
    for base_proto, w in protocol_specs(lookaheads):
        label = protocol_label(base_proto, w)
        dur_rows = by_proto_sweep[(label, "duration")]
        off15_rows = by_proto_sweep[(label, "offset_15s")]
        off30_rows = by_proto_sweep[(label, "offset_30s")]

        happy = next((r for r in dur_rows if r.duration_s == 0.0), None)
        if happy is None:
            raise ValueError(f"missing D=0 happy-path summary row for {label}")
        max_dur = max(dur_rows, key=lambda r: r.duration_s)

        if not off15_rows or not off30_rows:
            raise ValueError(f"missing offset sweep summary rows for {label}")

        d15_worst_empty = max(r.empty_stall_blocks_median for r in off15_rows)
        d15_mean_empty = math.fsum(r.empty_stall_blocks_median for r in off15_rows) / len(off15_rows)
        d15_worst_pay = min(r.handoff_payload_blocks_median for r in off15_rows)

        d30_worst_empty = max(r.empty_stall_blocks_median for r in off30_rows)
        d30_mean_empty = math.fsum(r.empty_stall_blocks_median for r in off30_rows) / len(off30_rows)

        pareto.append(
            E7ParetoRow(
                protocol=label,
                base_protocol=base_proto,
                lookahead=w,
                exposure_views_happy=happy.exposure_window_views_median,
                exposure_s_happy=happy.exposure_window_s_median,
                happy_empty_blocks=happy.empty_stall_blocks_median,
                happy_payload_blocks=happy.handoff_payload_blocks_median,
                d15_worst_empty_blocks=d15_worst_empty,
                d15_mean_empty_blocks=d15_mean_empty,
                d15_worst_payload_blocks=d15_worst_pay,
                d30_worst_empty_blocks=d30_worst_empty,
                d30_mean_empty_blocks=d30_mean_empty,
                d30_snap_empty_blocks=max_dur.empty_stall_blocks_median,
                d30_snap_payload_blocks=max_dur.handoff_payload_blocks_median,
            )
        )
    return pareto


def _fmt_csv(value: float | int | str | None, digits: int = 4) -> str:
    if value is None:
        return "nan"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise ValueError(f"non-finite value in figure CSV: {value}")
    if value == 0.0:
        return "0"
    formatted = f"{value:.{digits}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _col_prefix(label: str) -> str:
    return label.replace("(", "_").replace(")", "")


def write_e7_figure(
    summaries: Sequence[E7SummaryRow],
    pareto: Sequence[E7ParetoRow],
    *,
    fig_out: Path,
    n: int,
    minlen: int,
    lookaheads: Sequence[int] = DEFAULT_LOOKAHEADS,
) -> tuple[Path, Path]:
    """Write `fig_e7_lookahead.csv` and LNCS-ready `fig_e7_lookahead.tex` into `fig_out`."""
    fig_out.mkdir(parents=True, exist_ok=True)
    dur_rows = [r for r in summaries if r.sweep == "duration"]
    durations = sorted({r.duration_s for r in dur_rows})
    idx_dur: dict[tuple[str, float], E7SummaryRow] = {
        (r.protocol, r.duration_s): r for r in dur_rows
    }

    specs = protocol_specs(lookaheads)
    labels = [protocol_label(bp, w) for bp, w in specs]

    fixed_boundary_pareto = sorted(
        (p for p in pareto if p.base_protocol != "torch"),
        key=lambda p: p.exposure_views_happy,
    )
    torch_pareto = next(p for p in pareto if p.base_protocol == "torch")

    fieldnames: list[str] = ["duration_s"]
    for label in labels:
        pre = _col_prefix(label)
        fieldnames.extend(
            [
                f"{pre}_empty_med",
                f"{pre}_empty_err_minus",
                f"{pre}_empty_err_plus",
                f"{pre}_payload_med",
            ]
        )
    fieldnames.extend(
        [
            "fb_exposure_views",
            "fb_exposure_s",
            "fb_d15_worst_empty",
            "fb_d15_mean_empty",
            "fb_d30_worst_empty",
            "fb_d30_mean_empty",
            "torch_exposure_views",
            "torch_d15_worst_empty",
            "torch_d30_worst_empty",
        ]
    )

    n_rows = max(len(durations), len(fixed_boundary_pareto))
    csv_rows: list[dict[str, str]] = []
    for i in range(n_rows):
        row: dict[str, str] = {}
        if i < len(durations):
            d_val = durations[i]
            row["duration_s"] = _fmt_csv(d_val, 2)
            for label in labels:
                pre = _col_prefix(label)
                st = idx_dur.get((label, d_val))
                if st is None:
                    row[f"{pre}_empty_med"] = "nan"
                    row[f"{pre}_empty_err_minus"] = "nan"
                    row[f"{pre}_empty_err_plus"] = "nan"
                    row[f"{pre}_payload_med"] = "nan"
                else:
                    row[f"{pre}_empty_med"] = _fmt_csv(st.empty_stall_blocks_median, 3)
                    row[f"{pre}_empty_err_minus"] = _fmt_csv(
                        max(0.0, st.empty_stall_blocks_median - st.empty_stall_blocks_ci_low), 3
                    )
                    row[f"{pre}_empty_err_plus"] = _fmt_csv(
                        max(0.0, st.empty_stall_blocks_ci_high - st.empty_stall_blocks_median), 3
                    )
                    row[f"{pre}_payload_med"] = _fmt_csv(st.handoff_payload_blocks_median, 3)
        else:
            row["duration_s"] = "nan"
            for label in labels:
                pre = _col_prefix(label)
                row[f"{pre}_empty_med"] = "nan"
                row[f"{pre}_empty_err_minus"] = "nan"
                row[f"{pre}_empty_err_plus"] = "nan"
                row[f"{pre}_payload_med"] = "nan"

        if i < len(fixed_boundary_pareto):
            fp = fixed_boundary_pareto[i]
            row["fb_exposure_views"] = _fmt_csv(fp.exposure_views_happy, 2)
            row["fb_exposure_s"] = _fmt_csv(fp.exposure_s_happy, 4)
            row["fb_d15_worst_empty"] = _fmt_csv(fp.d15_worst_empty_blocks, 3)
            row["fb_d15_mean_empty"] = _fmt_csv(fp.d15_mean_empty_blocks, 3)
            row["fb_d30_worst_empty"] = _fmt_csv(fp.d30_worst_empty_blocks, 3)
            row["fb_d30_mean_empty"] = _fmt_csv(fp.d30_mean_empty_blocks, 3)
        else:
            row["fb_exposure_views"] = "nan"
            row["fb_exposure_s"] = "nan"
            row["fb_d15_worst_empty"] = "nan"
            row["fb_d15_mean_empty"] = "nan"
            row["fb_d30_worst_empty"] = "nan"
            row["fb_d30_mean_empty"] = "nan"

        if i == 0:
            row["torch_exposure_views"] = _fmt_csv(torch_pareto.exposure_views_happy, 2)
            row["torch_d15_worst_empty"] = _fmt_csv(torch_pareto.d15_worst_empty_blocks, 3)
            row["torch_d30_worst_empty"] = _fmt_csv(torch_pareto.d30_worst_empty_blocks, 3)
        else:
            row["torch_exposure_views"] = "nan"
            row["torch_d15_worst_empty"] = "nan"
            row["torch_d30_worst_empty"] = "nan"

        csv_rows.append(row)

    csv_path = fig_out / "fig_e7_lookahead.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    d_ticks = ",".join(_fmt_csv(d, 0) for d in durations if d != 2.0)
    if not d_ticks:
        d_ticks = ",".join(_fmt_csv(d, 0) for d in durations)
    max_y_a = max(
        (r.empty_stall_blocks_ci_high for r in dur_rows),
        default=12.0,
    )
    ymax_a = max(12.0, math.ceil(max_y_a + 1.5))

    max_y_b = max(
        (max(p.d15_worst_empty_blocks, p.d30_worst_empty_blocks) for p in pareto),
        default=12.0,
    )
    ymax_b = max(18.5, math.ceil(max_y_b + 6.5))
    max_x_b = max((p.exposure_views_happy for p in pareto), default=12.0)
    xmax_b = max(13.8, max_x_b + 1.8)

    # Point annotations for Panel (b) positioned cleanly without colliding with curves or borders.
    fb_annotations: list[str] = []
    for fp in fixed_boundary_pareto:
        x_val = fp.exposure_views_happy
        y15 = fp.d15_worst_empty_blocks
        y30 = fp.d30_worst_empty_blocks
        short = "B1" if fp.base_protocol == "b1" else f"B3({fp.lookahead})"
        if fp.base_protocol == "b1":
            fb_annotations.append(
                f"\\node[font=\\tiny, color=red!75!black, anchor=west] at (axis cs:{x_val + 0.35:.2f},{y15 + 0.35:.2f}) {{{short}}};"
            )
        elif fp.lookahead == 2:
            fb_annotations.append(
                f"\\node[font=\\tiny, color=orange!85!black, anchor=south west] at (axis cs:{x_val + 0.20:.2f},{y15 + 0.15:.2f}) {{{short}}};"
            )
        elif fp.lookahead == 5:
            fb_annotations.append(
                f"\\node[font=\\tiny, color=teal!70!black, anchor=south] at (axis cs:{x_val + 0.35:.2f},{y15 + 0.55:.2f}) {{{short}}};"
            )
        else:
            fb_annotations.append(
                f"\\node[font=\\tiny, color=black!75, anchor=south] at (axis cs:{x_val - 0.35:.2f},{y30 + 0.55:.2f}) {{{short}}};"
            )
    fb_annotations.append(
        f"\\node[font=\\tiny\\bfseries, color=blue!75!black, anchor=west] "
        f"at (axis cs:{torch_pareto.exposure_views_happy + 0.40:.2f},{torch_pareto.d15_worst_empty_blocks + 0.10:.2f}) {{Torch}};"
    )

    b3_styles = (
        ("orange!85!black", "densely dashed", "triangle*", "1.9pt"),
        ("teal!70!black", "dashdotted", "diamond*", "1.9pt"),
        ("violet!75!black", "densely dotted", "pentagon*", "1.8pt"),
    )

    panel_a_plots: list[str] = [
        "\\addplot[color=blue!75!black, solid, mark=*, mark size=1.8pt, line width=1.05pt] "
        "table[col sep=comma, x=duration_s, y=torch_empty_med, "
        "y error minus=torch_empty_err_minus, y error plus=torch_empty_err_plus] "
        "{figures/fig_e7_lookahead.csv};",
        "\\addlegendentry{Torch}",
        "\\addplot[color=red!75!black, solid, mark=square*, mark size=1.6pt, line width=1.0pt] "
        "table[col sep=comma, x=duration_s, y=b1_empty_med, "
        "y error minus=b1_empty_err_minus, y error plus=b1_empty_err_plus] "
        "{figures/fig_e7_lookahead.csv};",
        "\\addlegendentry{B1}",
    ]
    for idx_w, w in enumerate(lookaheads):
        color, dash, mark, msize = b3_styles[idx_w % len(b3_styles)]
        pre = _col_prefix(protocol_label("b3", w))
        panel_a_plots.append(
            f"\\addplot[color={color}, {dash}, mark={mark}, mark size={msize}, line width=0.95pt] "
            f"table[col sep=comma, x=duration_s, y={pre}_empty_med, "
            f"y error minus={pre}_empty_err_minus, y error plus={pre}_empty_err_plus] "
            "{figures/fig_e7_lookahead.csv};"
        )
        panel_a_plots.append(f"\\addlegendentry{{B3($W={w}$)}}")

    exp_ticks = ",".join(_fmt_csv(p.exposure_views_happy, 0) for p in fixed_boundary_pareto)

    tex_lines: list[str] = [
        "% Auto-generated by experiments/run_e7_b3.py -- do not edit manually.",
        "% Requires \\usepackage{pgfplots} and \\usepgfplotslibrary{groupplots}.",
        "\\begin{figure}[t]",
        "\\centering",
        "\\begin{tikzpicture}",
        "\\begin{groupplot}[",
        "  group style={group size=2 by 1, horizontal sep=1.45cm},",
        "  width=0.43\\textwidth,",
        "  height=4.4cm,",
        "  xticklabel style={/pgf/number format/fixed},",
        "  yticklabel style={/pgf/number format/fixed},",
        "  grid=major,",
        "  grid style={dashed, gray!25},",
        "  tick label style={font=\\scriptsize},",
        "  label style={font=\\footnotesize},",
        "  title style={font=\\footnotesize},",
        "  legend style={font=\\scriptsize, draw=none, fill=none},",
        "  unbounded coords=discard,",
        "]",
        "% Panel (a): Empty stall blocks vs. finality-lag burst duration at snapshot",
        "\\nextgroupplot[",
        "  title={(a) Burst at snapshot ($\\mathrm{snap}_W$)},",
        "  xlabel={Burst duration $D$ (s)},",
        "  ylabel={Empty blocks / handoff},",
        f"  xtick={{{d_ticks}}},",
        f"  ymin=-0.5, ymax={ymax_a:.1f},",
        "  error bars/y dir=both,",
        "  error bars/y explicit,",
        "  error bars/error mark options={rotate=90, mark size=1.6pt, line width=0.6pt},",
        "  legend columns=5,",
        "  legend to name=leg:e7lookahead,",
        "]",
        *panel_a_plots,
        "",
        "% Panel (b): Pareto frontier of committee exposure vs. worst-case burst stall",
        "\\nextgroupplot[",
        "  title={(b) Exposure vs.\\ burst stall Pareto},",
        "  xlabel={Committee exposure (views)},",
        "  ylabel={Worst-case empty blocks},",
        f"  xtick={{{exp_ticks}}},",
        f"  xmin=1.0, xmax={xmax_b:.1f},",
        f"  ymin=-0.8, ymax={ymax_b:.1f},",
        "  ytick={0,5,10,15},",
        "  legend style={font=\\tiny, at={(0.98,0.98)}, anchor=north east, fill=white, fill opacity=0.90, draw=gray!35, inner sep=1.2pt, row sep=-1pt},",
        "]",
        "\\addplot[color=orange!85!black, solid, mark=square*, mark size=1.7pt, line width=0.95pt] "
        "table[col sep=comma, x=fb_exposure_views, y=fb_d15_worst_empty] "
        "{figures/fig_e7_lookahead.csv};",
        "\\addlegendentry{B1/B3 ($D=15$\\,s)}",
        "\\addplot[color=red!75!black, densely dashed, mark=diamond*, mark size=1.8pt, line width=0.95pt] "
        "table[col sep=comma, x=fb_exposure_views, y=fb_d30_worst_empty] "
        "{figures/fig_e7_lookahead.csv};",
        "\\addlegendentry{B1/B3 ($D=30$\\,s)}",
        "\\addplot[color=blue!75!black, only marks, mark=*, mark size=2.6pt] "
        "table[col sep=comma, x=torch_exposure_views, y=torch_d15_worst_empty] "
        "{figures/fig_e7_lookahead.csv};",
        "\\addlegendentry{Torch (all $D$)}",
        *fb_annotations,
        "\\end{groupplot}",
        "\\end{tikzpicture}",
        "\\vspace{2pt}",
        "\\pgfplotslegendfromname{leg:e7lookahead}",
        f"\\caption{{E7 lookahead-gated fixed-boundary baseline B3($W$) vs.\\ B1 and Torch ($n={n}, L=M={minlen}$, AWS-8 WAN). "
        "(a) Empty stall blocks when a finality-lag burst of duration $D$ hits each protocol's committee-derivation snapshot $\\mathrm{snap}_W$: "
        "B1 stalls immediately, while B3($W$) delays stalling until the burst outlasts its $W$-block lookahead buffer and then stalls on empty blocks; "
        "Torch remains at zero empty blocks for all $D$. "
        "(b) Pareto trade-off between happy-path committee exposure ($W+2$ views) and worst-case empty blocks across burst offsets "
        "$\\mathrm{estart}+\\{4,8,12,16,18\\}$: avoiding stalls under $D=15$\\,s forces B3($W$) to $6\\times$ exposure ($W=10$, 12 views), "
        "and even B3(10) still stalls under $D=30$\\,s, whereas Torch alone occupies the bottom-left Pareto-optimal corner $(2,0)$.}",
        "\\label{fig:e7-lookahead}",
        "\\end{figure}",
        "",
    ]

    tex_path = fig_out / "fig_e7_lookahead.tex"
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")
    return csv_path, tex_path


def run_e7(
    *,
    out_dir: Path,
    fig_out: Path,
    n: int = 4,
    minlen: int = 20,
    seeds: int = 5,
    durations: Sequence[float] = DEFAULT_DURATIONS,
    offsets: Sequence[int] = DEFAULT_OFFSETS,
    lookaheads: Sequence[int] = DEFAULT_LOOKAHEADS,
    delay_mode: DelayKind = "aws8",
    delta_override: float = 0.1,
    tau_factor: float = 3.0,
    capacity: int = 100,
    target_epoch: int = 1,
) -> tuple[list[E7RunRow], list[E7SummaryRow], list[E7ParetoRow], tuple[Path, Path]]:
    """Run the full E7 sweeps, write result artifacts, and build `fig_e7_lookahead.{csv,tex}`."""
    t_start = time.perf_counter()
    specs = protocol_specs(lookaheads)
    runs: list[E7RunRow] = []

    # Sweep 1: burst duration D starting right at each protocol's derivation snapshot snap_W.
    for duration_s in durations:
        for base_proto, w in specs:
            for seed in range(seeds):
                res = run_b3_burst(
                    protocol=base_proto,
                    lookahead=w,
                    n=n,
                    minlen=minlen,
                    seed=seed,
                    duration_s=duration_s,
                    burst_offset=None,
                    delay_mode=delay_mode,
                    delta_override=delta_override,
                    tau_factor=tau_factor,
                    capacity=capacity,
                    target_epoch=target_epoch,
                )
                runs.append(_to_run_row("duration", res))

    # Sweep 2: burst offset sweep at fixed D = 15 s and D = 30 s across estart + offsets.
    for sweep_name, dur_s in (("offset_15s", OFFSET_BURST_D15), ("offset_30s", OFFSET_BURST_D30)):
        for off in offsets:
            for base_proto, w in specs:
                for seed in range(seeds):
                    res = run_b3_burst(
                        protocol=base_proto,
                        lookahead=w,
                        n=n,
                        minlen=minlen,
                        seed=seed,
                        duration_s=dur_s,
                        burst_offset=off,
                        delay_mode=delay_mode,
                        delta_override=delta_override,
                        tau_factor=tau_factor,
                        capacity=capacity,
                        target_epoch=target_epoch,
                    )
                    runs.append(_to_run_row(sweep_name, res))

    summaries = summarise_e7(runs, lookaheads=lookaheads)
    pareto = build_pareto_summary(summaries, lookaheads=lookaheads)
    total_wall_s = time.perf_counter() - t_start

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", runs)
    write_csv(out_dir / "summary.csv", summaries)
    write_csv(out_dir / "pareto.csv", pareto)
    write_metadata(
        out_dir / "metadata.json",
        {
            "experiment": "e7_lookahead",
            "description": "Lookahead-gated fixed-boundary baseline B3(W) vs. Torch and B1",
            "protocols": [protocol_label(bp, w) for bp, w in specs],
            "lookaheads": list(lookaheads),
            "n": n,
            "minlen": minlen,
            "seeds": seeds,
            "durations_s": list(durations),
            "offsets": list(offsets),
            "offset_sweep_durations_s": [OFFSET_BURST_D15, OFFSET_BURST_D30],
            "delay_mode": delay_mode,
            "delta_override": delta_override,
            "tau_factor": tau_factor,
            "capacity": capacity,
            "target_epoch": target_epoch,
            "total_runs": len(runs),
            "wall_s": round(total_wall_s, 3),
            "git_sha": git_sha(),
        },
    )

    fig_paths = write_e7_figure(
        summaries,
        pareto,
        fig_out=fig_out,
        n=n,
        minlen=minlen,
        lookaheads=lookaheads,
    )
    return runs, summaries, pareto, fig_paths


def _parse_durations(raw: str) -> tuple[float, ...]:
    vals = tuple(float(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals or any(v < 0.0 for v in vals):
        raise argparse.ArgumentTypeError("durations must be non-negative comma-separated floats")
    return vals


def _parse_offsets(raw: str) -> tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals or any(v < 0 for v in vals):
        raise argparse.ArgumentTypeError("offsets must be non-negative comma-separated ints")
    return vals


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/e7_lookahead"))
    parser.add_argument("--fig-out", type=Path, default=Path("figures"))
    parser.add_argument("--n", type=int, default=4, help="committee size (3f + 1)")
    parser.add_argument("--minlen", type=int, default=20, help="epoch length L = M")
    parser.add_argument("--seeds", type=int, default=5, help="number of CRN seeds")
    parser.add_argument(
        "--durations",
        type=_parse_durations,
        default=DEFAULT_DURATIONS,
        help="comma-separated Sweep 1 burst durations in seconds",
    )
    parser.add_argument(
        "--offsets",
        type=_parse_offsets,
        default=DEFAULT_OFFSETS,
        help="comma-separated Sweep 2 burst offsets relative to estart",
    )
    parser.add_argument(
        "--delay-mode",
        choices=("aws8", "constant", "jitter"),
        default="aws8",
        help="underlying link delay model",
    )
    parser.add_argument("--tau-factor", type=float, default=3.0, help="tau / delta multiplier")
    parser.add_argument("--capacity", type=int, default=100, help="transactions per block")
    args = parser.parse_args(argv)

    _, summaries, pareto, (fig_csv, fig_tex) = run_e7(
        out_dir=args.out,
        fig_out=args.fig_out,
        n=args.n,
        minlen=args.minlen,
        seeds=args.seeds,
        durations=args.durations,
        offsets=args.offsets,
        delay_mode=args.delay_mode,
        tau_factor=args.tau_factor,
        capacity=args.capacity,
    )

    print("=== Sweep 1: Burst at snapshot (snap_W) ===")
    print(f"{'D(s)':>5s} {'proto':7s} {'off':>3s} {'empty':>6s} {'pay_blk':>7s} {'exp_v':>6s} {'lag(s)':>7s}")
    for s in summaries:
        if s.sweep != "duration":
            continue
        print(
            f"{s.duration_s:5.1f} {s.protocol:7s} {s.burst_offset:3d} "
            f"{s.empty_stall_blocks_median:6.1f} {s.handoff_payload_blocks_median:7.1f} "
            f"{s.exposure_window_views_median:6.1f} {s.first_new_final_lag_s_median:7.2f}"
        )

    print("\n=== Pareto Summary ===")
    print(
        f"{'proto':7s} {'exp_v':>5s} {'exp_s':>7s} {'D0_emp':>6s} {'D15_max':>7s} {'D15_avg':>7s} "
        f"{'D30_max':>7s} {'D30_avg':>7s} {'D30_snap':>8s}"
    )
    for p in pareto:
        print(
            f"{p.protocol:7s} {p.exposure_views_happy:5.1f} {p.exposure_s_happy:7.4f} "
            f"{p.happy_empty_blocks:6.1f} {p.d15_worst_empty_blocks:7.1f} "
            f"{p.d15_mean_empty_blocks:7.2f} {p.d30_worst_empty_blocks:7.1f} "
            f"{p.d30_mean_empty_blocks:7.2f} {p.d30_snap_empty_blocks:8.1f}"
        )

    print(
        f"\nWrote {args.out / 'runs.csv'}, {args.out / 'summary.csv'}, {args.out / 'pareto.csv'}, "
        f"{args.out / 'metadata.json'}, {fig_csv}, {fig_tex}"
    )


if __name__ == "__main__":
    main()
