"""Reproduce the overview figure and longer-epoch table from per-run outputs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics

PROTOCOLS = ('torch', 'finality-gated', 'b0')
COHORTS = ('during_stall', 'first_recovery')


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def paired_differences(rows: list[dict[str, str]]) -> dict[str, list[float]]:
    """Average paired per-seed differences; never discard missing pairs."""
    index: dict[tuple[str, str, str], float] = {}
    for row in rows:
        if row['cohort'] not in COHORTS:
            continue
        key = (row['protocol'], row['seed'], row['cohort'])
        if key in index:
            raise ValueError('duplicate protocol/seed/cohort')
        value = float(row['submission_to_finality_mean_s'])
        if not math.isfinite(value):
            raise ValueError('nonfinite cohort mean')
        index[key] = value
    expected = {(p, str(s), c) for p in PROTOCOLS for s in range(3) for c in COHORTS}
    if set(index) != expected:
        raise ValueError('incomplete protocol/seed/cohort pairs')
    return {p: [statistics.mean(index[p, str(s), c] - index['b0', str(s), c]
                               for s in range(3)) for c in COHORTS]
            for p in PROTOCOLS if p != 'b0'}


def overview_tex(source: Path) -> str:
    config = json.loads((source/'metadata.json').read_text())['config']
    expected = {'minlen': 100, 'pacing_ms': [200], 'loss_s': [120],
                'load_pct': [50], 'window_s': 150.0, 'seeds': 3}
    if any(config[k] != value for k, value in expected.items()):
        raise ValueError('overview requires the documented 100-block stall experiment')
    rows = read_rows(source/'series.csv')
    points: dict[tuple[str, int, int], float] = {}
    for row in rows:
        end = float(row['end_s'])
        if not 1 <= end <= 120:
            continue
        key = (row['protocol'], int(row['seed']), int(end))
        if not end.is_integer() or float(row['start_s']) != end-1 or key in points:
            raise ValueError('duplicate or invalid one-second bin')
        value = float(row['certified_cumulative_tx'])
        if not math.isfinite(value) or value < 0:
            raise ValueError('invalid certified count')
        points[key] = value
    expected_points = {(p, s, t) for p in PROTOCOLS for s in range(3) for t in range(1, 121)}
    if set(points) != expected_points:
        raise ValueError('incomplete progress curves')
    tex = OVERVIEW_TEMPLATE
    for protocol, token in zip(PROTOCOLS, ('TORCH', 'GATED', 'STATIC')):
        counts = [(0, 0.0)] + [(t, statistics.median(points[protocol, s, t]
                                                   for s in range(3)))
                               for t in range(1, 121)]
        coordinates = ' '.join(f'({t},{v:.9f})' for t, v in counts)
        tex = tex.replace('@'+token+'_COUNTS@', coordinates)
    differences = paired_differences(read_rows(source/'cohorts.csv'))
    labels = []
    for protocol, token, color, shift in (('torch', 'TORCH', 'TorchBlue', -5),
                                          ('finality-gated', 'GATED', 'GatedGreen', 5)):
        tex = tex.replace('@'+token+'_DELTAS@', ' '.join(
            f'({i},{v:.12f})' for i, v in enumerate(differences[protocol])))
        for i, value in enumerate(differences[protocol]):
            anchor = 'north' if value < 0 else 'south'
            height = value-0.04 if value < 0 else value+0.04
            label = f'{value:.3f}' if protocol == 'torch' else f'{value:.2f}'
            labels.append(f'\\node[font=\\tiny,anchor={anchor},text={color},xshift={shift}pt] '
                          f'at (axis cs:{i},{height:.9f}) {{{label}}};\n')
    return tex.replace('@VALUE_LABELS@', ''.join(labels))


def healthy_epoch_table_tex(sources: dict[int, Path]) -> str:
    # Share the existing cohort/seed validation and percentile aggregation.
    from build_matched_figures import summarize
    lines = []
    if set(sources) != {100, 1000}:
        raise ValueError('expected the two documented healthy epoch lengths')
    for minimum, source in sorted(sources.items()):
        config = json.loads((source/'metadata.json').read_text())['config']
        if config['minlen'] != minimum or config['loss_s'] != [0.0] or config['seeds'] != 3:
            raise ValueError('unexpected healthy-epoch configuration')
        rows = summarize(read_rows(source/'runs.csv'))
        lookup = {(r['pacing_ms'], r['load_pct'], r['protocol']): r for r in rows}
        expected_cells = {(float(p), float(l), proto) for p in (0, 200, 500, 1000)
                          for l in (10, 30, 50, 100) for proto in PROTOCOLS}
        if set(lookup) != expected_cells or any(r['seeds'] != 3 for r in rows):
            raise ValueError('incomplete healthy-epoch table')
        for pace in (0, 200, 500, 1000):
            for load in (10, 30, 50, 100):
                values = [str(minimum), str(pace), str(load)]
                values += [f"{float(lookup[pace, load, proto][q+'_s'])*1000:.0f}"
                           for proto in PROTOCOLS for q in ('p50', 'p95', 'p99')]
                lines.append('&'.join(values)+r'\\\hline'+'\n')
    return TABLE_TEMPLATE.replace('@ROWS@', ''.join(lines))


OVERVIEW_TEMPLATE = r'''
% Source: results/prolonged_epoch_100/{series,cohorts}.csv.
% Counts are per-bin medians across seeds; bars average paired per-seed
% differences in cohort mean finality latency relative to static FHS.
\begin{figure}[!ht]\centering
\evaluationplot{
\definecolor{TorchBlue}{HTML}{0072B2}
\definecolor{GatedGreen}{HTML}{009E73}
\definecolor{StaticGray}{HTML}{555555}
\begin{adjustbox}{max width=\linewidth}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.5cm},
scale only axis,width=0.36\textwidth,height=2.7cm,
tick label style={font=\scriptsize},label style={font=\scriptsize},
title style={font=\scriptsize},grid=major,grid style={gray!20},
scaled y ticks=false,legend columns=3,
legend style={draw=none,font=\scriptsize,column sep=0.12cm}]
\nextgroupplot[title={(a) Progress during the stall},
xlabel={Time since stall onset (s)},ylabel={Certified transactions},
xmin=0,xmax=120,ymin=0,ymax=1100,
x axis line style={draw=none},clip=false,xtick={0,60,120},ytick={0,500,1000}]
\addplot[color=TorchBlue,mark=*,mark=none,line width=0.8pt] coordinates {@TORCH_COUNTS@};
\addplot[color=GatedGreen,mark=triangle*,mark indices={1,61,121},mark size=1.5pt,densely dashed,line width=1.1pt] coordinates {@GATED_COUNTS@};
\addplot[color=StaticGray,mark=square*,dashdotted,mark=none,line width=0.8pt] coordinates {@STATIC_COUNTS@};
\nextgroupplot[title={(b) Finality overhead},
ybar,bar width=9pt,xmin=-0.6,xmax=1.6,ymin=-0.5,ymax=3.3,
xtick={0,1},xticklabels={During stall,After recovery},
ylabel={\shortstack{Additional mean finality\\latency vs static FHS (s)}},
ylabel style={align=center},ytick={0,1,2,3},
legend to name=leg:main-evaluation]
\draw[gray,densely dashed] (axis cs:-0.6,0) -- (axis cs:1.6,0);
\addplot[draw=TorchBlue,fill=TorchBlue!65] coordinates {@TORCH_DELTAS@};
\addlegendentry{Torch}
\addplot[draw=GatedGreen,fill=GatedGreen!65] coordinates {@GATED_DELTAS@};
\addlegendentry{Finality-gated}
\addlegendimage{color=StaticGray,densely dashed,line width=0.8pt}
\addlegendentry{Static FHS}
@VALUE_LABELS@\end{groupplot}
\node[anchor=north] at ($(group c1r1.south)!0.5!(group c2r1.south)+(0,-0.8cm)$)
{\pgfplotslegendfromname{leg:main-evaluation}};
\end{tikzpicture}
\end{adjustbox}
}
\caption{A 120\,s finality stall with minimum epoch length 100,
200\,ms payload pacing and 50\% reference load.
(a) Median certified counts over three seeds; all counted transactions finalise.
(b) Additional mean finality latency relative to static FHS for arrivals during
the stall or the first 30\,s after recovery, averaged across seeds.}
\label{fig:evaluation-overview}
\end{figure}
'''

TABLE_TEMPLATE = r'''
% Each protocol has three percentile columns, in milliseconds.
\begingroup\footnotesize\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{0.85}
\evaluationtablerules\setlength{\arrayrulewidth}{0.25pt}
\begin{longtable}{|r|r|r!{\evaluationrulecolor\vrule width 1.2pt}r|>{\columncolor[gray]{0.94}}r|>{\columncolor[gray]{0.87}}r!{\evaluationrulecolor\vrule width 1.2pt}r|>{\columncolor[gray]{0.94}}r|>{\columncolor[gray]{0.87}}r!{\evaluationrulecolor\vrule width 1.2pt}r|>{\columncolor[gray]{0.94}}r|>{\columncolor[gray]{0.87}}r|}
\caption{Healthy-handoff transaction-finality latency in milliseconds at minimum epoch lengths $M=100$ and $M=1000$. Each percentile is the median across three runs. Light-grey columns give p95; darker-grey columns give p99.}\label{tab:healthy-long-epochs}\\
\hline
\multicolumn{3}{|c!{\evaluationrulecolor\vrule width 1.2pt}}{Parameters}&\multicolumn{3}{c!{\evaluationrulecolor\vrule width 1.2pt}}{Torch}&\multicolumn{3}{c!{\evaluationrulecolor\vrule width 1.2pt}}{Finality-gated}&\multicolumn{3}{c|}{Static FHS}\\\hline
$M$&$I$ (ms)&$\rho$ (\%)&p50&p95&p99&p50&p95&p99&p50&p95&p99\\\hline
\endfirsthead
\hline
\multicolumn{3}{|c!{\evaluationrulecolor\vrule width 1.2pt}}{Parameters}&\multicolumn{3}{c!{\evaluationrulecolor\vrule width 1.2pt}}{Torch}&\multicolumn{3}{c!{\evaluationrulecolor\vrule width 1.2pt}}{Finality-gated}&\multicolumn{3}{c|}{Static FHS}\\\hline
$M$&$I$ (ms)&$\rho$ (\%)&p50&p95&p99&p50&p95&p99&p50&p95&p99\\\hline
\endhead
\multicolumn{12}{r}{Continued on next page}\\\endfoot
\endlastfoot
@ROWS@\end{longtable}\endgroup
'''
