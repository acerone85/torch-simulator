"""Generate arrival-time profiles and additive mean-latency tables."""
from __future__ import annotations
import csv
from pathlib import Path
import statistics


def buildup_section(source: Path,out: Path) -> str:
    cohorts=list(csv.DictReader((source/'cohorts.csv').open()))
    snapshots=list(csv.DictReader((source/'backlog.csv').open()))
    profiles=list(csv.DictReader((source/'submission_bins.csv').open()))
    def selected(row: dict[str,str],proto: str) -> bool:
        return row['protocol']==proto and float(row['pacing_ms'])==200 and float(row['loss_s'])==120 and float(row['load_pct'])==50
    def mean(proto: str,cohort: str,metric: str) -> float:
        return statistics.mean(float(r[metric]) for r in cohorts if selected(r,proto) and r['cohort']==cohort)
    def count(proto: str,metric: str) -> float:
        return statistics.median(float(r[metric]) for r in snapshots if selected(r,proto))
    table=[r'\begin{table}[h]\centering\small',r'\begin{tabular}{llrrr}\toprule',
        r'&Submission cohort&\multicolumn{3}{c}{Mean transaction latency (s)}\\',
        r'Protocol&&To inclusion&Inclusion to finality&Total\\\midrule']
    for cohort,label in [('during_stall','During stall'),('first_recovery','First 30 s after recovery')]:
        for proto,name in [('torch','Torch'),('finality-gated','Finality-gated'),('b0','Static FHS')]:
            table.append(name+'&'+label+'&'+'&'.join(f'{mean(proto,cohort,metric):.2f}' for metric in ['submission_to_inclusion_mean_s','inclusion_to_finality_mean_s','submission_to_finality_mean_s'])+r'\\')
    table += [r'\bottomrule\end{tabular}',r'\caption{Latency decomposition with $I=200$\,ms, $D=120$\,s and 50\% reference load. Each entry averages the three per-run transaction means. Components sum to total latency before rounding; percentile values do not generally add. Submission cohorts are $[0,D)$ and $[D,D+30]$ in the common 150\,s submission window.}',r'\label{tab:buildup-components}\end{table}']
    (out/'table_buildup_components.tex').write_text('\n'.join(table)+'\n')
    tex=[r'\begin{figure}[!ht]\centering',r'\definecolor{TorchBlue}{HTML}{0072B2}\definecolor{GatedOrange}{HTML}{D55E00}\definecolor{StaticGray}{HTML}{555555}',
        r'\begin{tikzpicture}\begin{axis}[width=0.82\textwidth,height=4.0cm,xlabel={Submission time relative to recovery (s)},ylabel={Transaction finality p50 (s)},xmin=-120,xmax=30,ymin=0,ymax=130,xtick={-120,-80,-40,0,30},grid=major,tick label style={font=\small},label style={font=\small},legend columns=3,legend style={draw=none,font=\small,at={(0.5,-0.37)},anchor=north}]',
        r'\path[fill=gray!12] (axis cs:-120,0) rectangle (axis cs:0,130);']
    for proto,name,style in [('torch','Torch','color=TorchBlue,mark=*'),('finality-gated','Finality-gated','color=GatedOrange,mark=triangle*,densely dashed'),('b0','Static FHS','color=StaticGray,mark=square*,dashdotted')]:
        points=[]
        for start in range(0,150,5):
            group=[r for r in profiles if selected(r,proto) and float(r['start_s'])==start]
            assert len(group)==3
            points.append((start+2.5-120,statistics.median(float(r['submission_to_finality_p50_s']) for r in group)))
        tex.append('\\addplot['+style+',line width=0.8pt,mark size=1.3pt] coordinates {'+' '.join(f'({x},{y:.9f})' for x,y in points)+'};')
        tex.append('\\addlegendentry{'+name+'}')
    tex += [r'\end{axis}\end{tikzpicture}',r'\caption{Finality latency by submission time for the same $I=200$\,ms, $D=120$\,s, 50\%-load runs. Each point is the median across three runs of p50 latency for transactions submitted in a common 5\,s interval, plotted at its midpoint. All transactions in each interval are followed until finality. Shading marks submission during the stall; the unshaded portion covers arrivals in the first 30\,s after recovery. Lines join measured cohorts and do not represent individual transaction trajectories.}',r'\label{fig:buildup-profile}\end{figure}']
    (out/'fig_buildup_profile.tex').write_text('\n'.join(tex)+'\n')
    return ""
