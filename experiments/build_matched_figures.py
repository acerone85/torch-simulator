"""Build standalone plots and tables from matched-cohort CSVs.

Python 3.12 standard library only. Optional --compile requires pdflatex and
PGFPlots; no manuscript sources or styles are required. No simulation is rerun.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from collections import defaultdict

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))
PROTOCOLS = ('torch', 'finality-gated', 'b0')
LABELS = {'torch':'Torch', 'finality-gated':'Finality-gated', 'b0':'Static FHS'}
STYLES = {'torch': 'color=TorchBlue,mark=*,solid',
          'finality-gated': 'color=GatedOrange,mark=triangle*,densely dashed',
          'b0': 'color=StaticGray,mark=square*,dashdotted'}
COLORS = r"""\definecolor{TorchBlue}{HTML}{0072B2}
\definecolor{GatedOrange}{HTML}{D55E00}
\definecolor{StaticGray}{HTML}{555555}
"""


def load_results(source: Path) -> tuple[list[dict[str, str]], dict[str, object]]:
    rows = list(csv.DictReader((source/'runs.csv').open()))
    metadata = json.loads((source/'metadata.json').read_text())
    return rows, metadata


def summarize(rows: list[dict[str, str]]) -> list[dict[str, float | str]]:
    groups: dict[tuple[float,float,float,str], list[dict[str,str]]] = defaultdict(list)
    for r in rows:
        if r['protocol'] not in PROTOCOLS:
            raise ValueError('unexpected protocol')
        if not (0 <= float(r['p50_ms']) <= float(r['p95_ms']) <= float(r['p99_ms'])):
            raise ValueError('unordered or negative quantiles')
        groups[(float(r['pacing_ms']),float(r['loss_s']),float(r['load_pct']),r['protocol'])].append(r)
    result: list[dict[str,float | str]] = []
    expected_seeds: set[str] | None = None
    for key, group in sorted(groups.items()):
        seeds = {r['seed'] for r in group}
        if len(seeds) != len(group):
            raise ValueError('duplicate seed within a cell')
        if expected_seeds is None:
            expected_seeds = seeds
        if seeds != expected_seeds:
            raise ValueError('incomplete seed set')
        row: dict[str,float | str] = dict(zip(('pacing_ms','loss_s','load_pct','protocol'),key))
        row['seeds'] = float(len(group))
        for q in ('p50_ms','p95_ms','p99_ms'):
            values = [float(r[q])/1000 for r in group]
            row[q[:-3]+'_s'] = statistics.median(values)
            row[q[:-3]+'_lo_s'] = min(values)
            row[q[:-3]+'_hi_s'] = max(values)
        row['rate'] = float(group[0]['rate'])
        row['transactions'] = float(group[0]['transactions'])
        if any(r['rate'] != group[0]['rate'] or r['transactions'] != group[0]['transactions'] for r in group):
            raise ValueError('unmatched arrival streams within a seed group')
        result.append(row)
    paces = sorted({k[0] for k in groups})
    losses = sorted({k[1] for k in groups})
    loads = sorted({k[2] for k in groups})
    for pace in paces:
        for loss in losses:
            for load in loads:
                cell = [r for r in result if (r['pacing_ms'],r['loss_s'],r['load_pct']) == (pace,loss,load)]
                if {r['protocol'] for r in cell} != set(PROTOCOLS):
                    raise ValueError('missing protocol/cell')
                if len({(r['rate'],r['transactions']) for r in cell}) != 1:
                    raise ValueError('protocols did not receive identical cohorts')
    return result


def series(rows: list[dict[str,float | str]], *, metric: str, x: str, protocol: str,
           fixed: dict[str,float]) -> str:
    subset = sorted((r for r in rows if r['protocol']==protocol and all(r[k]==v for k,v in fixed.items())),
                    key=lambda r: float(r[x]))
    if not subset:
        raise ValueError('empty plot series')
    points = []
    for r in subset:
        y = float(r[metric+'_s'])
        low, high = float(r[metric+'_lo_s']), float(r[metric+'_hi_s'])
        points.append(f"({float(r[x]):g},{y:.9f}) += (0,{high-y:.9f}) -= (0,{y-low:.9f})")
    return ('\\addplot['+STYLES[protocol]+',line width=0.9pt,mark size=1.7pt] coordinates {\n'
            +'\n'.join(points)+'\n};\n')


BASE = r"""tick label style={font=\scriptsize},label style={font=\footnotesize},
title style={font=\footnotesize},grid=major,grid style={gray!20},
scaled y ticks=false,yticklabel style={/pgf/number format/fixed},
error bars/y dir=both,error bars/y explicit,
error bars/error mark options={rotate=90,mark size=1.4pt,line width=0.5pt},
"""


def summary_tex(rows: list[dict[str,float | str]]) -> str:
    tex = [r'% Generated from matched-cohort runs.csv; error bars = observed seed range.',
           r'\begin{figure}[!ht]\centering', COLORS, r'\begin{tikzpicture}',
           r'\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.25cm},',
           r'width=0.43\textwidth,height=4.6cm,', BASE.strip(),
           r'legend style={draw=none,font=\small,column sep=0.2cm},legend columns=3,]']
    tex += [r'\nextgroupplot[legend to name=leg:matched-main,title={(a) Healthy handoff},xlabel={Payload interval (ms)},',
            r'ylabel={Transaction p95 (s)},xmin=-40,xmax=1040,xtick={0,200,500,1000},ymin=0,ymax=3.2]']
    for proto in PROTOCOLS:
        tex += [series(rows,metric='p95',x='pacing_ms',protocol=proto,fixed={'loss_s':0,'load_pct':50}),
                '\\addlegendentry{'+LABELS[proto]+'}']
    tex += [r'\nextgroupplot[title={(b) Finality-loss period},xlabel={Imposed loss (s)},',
            r'ylabel={Transaction p95 (s)},xmin=-0.4,xmax=10.4,xtick={0,2,5,10},ymin=0,ymax=11.5]']
    for proto in PROTOCOLS:
        tex += [series(rows,metric='p95',x='loss_s',protocol=proto,fixed={'pacing_ms':1000,'load_pct':50})]
    tex += [r'\end{groupplot}\end{tikzpicture}',r'\par\pgfplotslegendfromname{leg:matched-main}',
            r'\caption{Transaction-finality latency for Torch, Finality-gated and static FHS '
            r'at 50\% of the static-FHS reference throughput. '
            r'(a) Healthy communication ($D=0$) with varying minimum payload interval $I$. '
            r'(b) Varying finality-loss duration $D$ with $I=1000$\,ms. '
            r'The measurement includes all transactions submitted during the 30\,s window '
            r'beginning at the selected snapshot/boundary QC, or virtual marker for static FHS. '
            r'Points are medians of three per-run p95 values; whiskers span the observed seeds. '
            r'The arrival rate is recalibrated for each $I$ and is shared by the protocols.}',
            r'\label{fig:matched-summary}\end{figure}']
    return '\n'.join(tex)+'\n'


def grid_tex(rows: list[dict[str,float | str]], metric: str) -> str:
    paces = sorted({float(r['pacing_ms']) for r in rows})
    losses = sorted({float(r['loss_s']) for r in rows})
    columns, row_count = len(paces), len(losses)
    width = 0.185 if columns == 4 else 0.28
    height = 2.25 if row_count == 4 else 3.0
    tex = [r'% Generated from matched cohorts; shared vertical scale within each loss row.',
           r'\begin{figure}[!ht]\centering',COLORS,r'\begin{tikzpicture}',
           f'\\begin{{groupplot}}[group style={{group size={columns} by {row_count},horizontal sep=0.8cm,vertical sep=1.0cm}},',
           ('scale only axis,' if columns == 4 else '')+f'width={width}\\textwidth,height={height}cm,',BASE.strip(),
           r'xmin=5,xmax=105,xtick={10,30,50,100},',
           r'legend style={draw=none,font=\small,column sep=0.2cm},legend columns=3,]']
    for loss in losses:
        high = max(float(r[metric+'_hi_s']) for r in rows if r['loss_s']==loss)
        ymax = math.ceil(high*1.08*2)/2
        for i,pace in enumerate(paces):
            legend = ('legend to name=leg:matched-'+metric+',') if loss==losses[0] and i==0 else ''
            label = ',ylabel={'+metric+' (s)}' if i==0 else ''
            xlabel = ''
            tex += [f'\\nextgroupplot[{legend}title={{$I={pace:g}$ ms, $D={loss:g}$ s}},ymin=0,ymax={ymax:g},ytick={{0,{ymax/2:g},{ymax:g}}}{label}{xlabel}]']
            for proto in PROTOCOLS:
                tex += [series(rows,metric=metric,x='load_pct',protocol=proto,
                               fixed={'pacing_ms':pace,'loss_s':loss})]
                if loss==losses[0] and pace==paces[0]:
                    tex += ['\\addlegendentry{'+LABELS[proto]+'}']
    tex += [r'\end{groupplot}',
            f'\\node[font=\\footnotesize,anchor=north] at ($(group c1r{row_count}.south west)!0.5!(group c{columns}r{row_count}.south east)+(0,-0.55cm)$) {{Offered load (\\%)}};',
            r'\end{tikzpicture}',
            '\\par\\pgfplotslegendfromname{leg:matched-'+metric+'}',
            '\\caption{Transaction-finality '+metric+r' for every tested combination of '
            r'payload interval $I$, finality-loss duration $D$ and reference load $\rho$. '
            r'Columns fix $I$; rows fix $D$; each panel varies $\rho$. '
            r'The vertical axis is latency in seconds and has the same scale across each row. '
            r'Points are median per-run percentiles across three seeds; whiskers show their range. '
            r'All transactions submitted in the 30\,s measurement window are followed to finality. '
            r'The 100\% rate can exceed a rotating protocol\textquotesingle s sustainable capacity.}',
            '\\label{fig:matched-'+metric+r'}\end{figure}']
    return '\n'.join(tex)+'\n'


def tables_tex(rows: list[dict[str,float | str]]) -> str:
    separator=r'!{\color{black}\vrule width 1.2pt}'
    group=r'r|>{\columncolor[gray]{0.94}}r|>{\columncolor[gray]{0.87}}r'
    headings=(r'\multicolumn{3}{|c'+separator+r'}{Parameters}&'
              +r'\multicolumn{3}{c'+separator+r'}{Torch}&'
              +r'\multicolumn{3}{c'+separator+r'}{Finality-gated}&'
              +r'\multicolumn{3}{c|}{Static FHS}\\\hline')
    header=[r'\hline',headings,
            r'$I$ (ms)&$D$ (s)&$\rho$ (\%)&p50&p95&p99&p50&p95&p99&p50&p95&p99\\\hline']
    tex=[r'% Each protocol has three percentile columns, in milliseconds.',
         r'\begingroup\footnotesize\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{0.85}',
         r'\arrayrulecolor{gray!65}\setlength{\arrayrulewidth}{0.25pt}',
         r'\begin{longtable}{|r|r|r'+separator+separator.join([group]*3)+'|}',
         r'\caption{Transaction-finality latency in milliseconds for all short-stall settings. Each percentile is the median across three runs. Light-grey columns give p95; darker-grey columns give p99.}\label{tab:matched-complete}\\']
    tex += header+[r'\endfirsthead']+header+[r'\endhead',r'\multicolumn{12}{r}{Continued on next page}\\\endfoot',r'\endlastfoot']
    for pace in sorted({float(r['pacing_ms']) for r in rows}):
        for loss in sorted({float(r['loss_s']) for r in rows}):
            for load in sorted({float(r['load_pct']) for r in rows}):
                cells: list[str]=[]
                for proto in PROTOCOLS:
                    row=next(r for r in rows if (r['pacing_ms'],r['loss_s'],r['load_pct'],r['protocol'])==(pace,loss,load,proto))
                    cells.extend(f"{float(row[q+'_s'])*1000:.0f}" for q in ('p50','p95','p99'))
                tex.append(f'{pace:g}&{loss:g}&{load:g}&'+'&'.join(cells)+r'\\\hline')
    tex += [r'\end{longtable}\endgroup']
    return '\n'.join(tex)+'\n'


def timeline_tex(source: Path) -> str:
    records = list(csv.DictReader((source/'first_transactions_1000ms.csv').open()))
    tex = [r'\begin{figure}[!ht]\centering', COLORS,
           r'\begin{tikzpicture}[x=2.75cm,y=0.75cm,font=\scriptsize]',
           r'\draw[->,gray] (0,-0.65)--(3.45,-0.65) node[right]{s};']
    for tick in (0,1,2,3):
        tex += [f'\\draw[gray] ({tick},-0.6)--({tick},-0.7) node[below]{{{tick}}};']
    for i, proto in enumerate(PROTOCOLS):
        row = next(r for r in records if r['protocol']==proto and r['first_tx']=='1')
        y = 2-i
        col = {'torch':'TorchBlue','finality-gated':'GatedOrange','b0':'StaticGray'}[proto]
        proposed = float(row['proposed_relative_s'])
        qc = float(row['certified_relative_s'])
        final = float(row['final_relative_s'])
        tex += [f'\\node[anchor=east] at (-0.08,{y}){{{LABELS[proto]}}};',
                f'\\draw[{col},line width=0.8pt] (0.1,{y})--({final:.6f},{y});',
                f'\\fill[black] (0.1,{y}) circle (1pt);',
                f'\\draw[{col},fill=white] ({proposed:.6f},{y}) circle (2pt);',
                f'\\node[{col},inner sep=0pt] at ({qc:.6f},{y}) {{$\\triangle$}};',
                f'\\node[{col},inner sep=0pt] at ({final:.6f},{y}) {{$\\blacklozenge$}};',
                f'\\node[anchor=south,{col}] at ({final:.6f},{y+0.10}){{{final:.3f} s}};']
    tex += [r'\end{tikzpicture}',r'\caption{Submission, inclusion, certification and finality of '
            r'transaction 1 in seed 0, with $I=1000$\,ms, $D=0$ and 10\% reference load. '
            r'Times are relative to the selected snapshot/boundary QC or static-FHS marker. '
            r'The filled dot marks submission; the open circle marks the proposal containing '
            r'the transaction; the triangle marks that payload\textquotesingle s QC; '
            r'and the diamond marks the first QC evidence that finalises it. '
            r'Diamond labels are event times, from which the submission time must be '
            r'subtracted to obtain transaction-finality latency.}',
            r'\label{fig:matched-timeline}\end{figure}']
    return '\n'.join(tex)+'\n'


def build(source: Path, out: Path, compile_pdf: bool) -> None:
    raw, metadata = load_results(source)
    rows = summarize(raw)
    if not rows:
        raise ValueError('No evaluation results')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'matched_percentiles.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (out/'fig_matched_summary.tex').write_text(summary_tex(rows))
    for q in ('p50','p95','p99'):
        (out/f'fig_matched_{q}.tex').write_text(grid_tex(rows,q))
    (out/'table_matched_complete.tex').write_text(tables_tex(rows))
    (out/'fig_matched_timeline.tex').write_text(timeline_tex(source))
    # Generate experiment plots and tables, independently of manuscript prose.
    from throughput_figures import throughput_section
    from buildup_figures import buildup_section
    throughput_source = SIM/'results/throughput'
    throughput_section(throughput_source, out)
    buildup_section(SIM/'results/prolonged_throughput', out)
    from recent_evaluation_figures import overview_tex, healthy_epoch_table_tex
    (out/'fig_main_overview.tex').write_text(overview_tex(SIM/'results/prolonged_epoch_100'))
    (out/'table_healthy_long_epochs.tex').write_text(healthy_epoch_table_tex({
        m: SIM/f'results/healthy_finality_{m}' for m in (100, 1000)}))
    panels = ['fig_main_overview', 'table_healthy_long_epochs', 'fig_matched_summary', 'fig_matched_p50', 'fig_matched_p95',
              'fig_matched_p99', 'fig_matched_timeline', 'fig_throughput',
              'fig_buildup_profile', 'table_matched_complete',
              'table_accepted_block_categories', 'table_buildup_components']
    inputs = '\\clearpage\n'.join('\\input{'+name+'}\n' for name in panels)
    doc = (r"\documentclass[10pt,a4paper]{article}\usepackage[margin=24mm]{geometry}" +
           r"\usepackage[T1]{fontenc}\usepackage{microtype,amssymb,textcomp,float,colortbl}" +
           r"\usepackage{pgfplots,booktabs,longtable,adjustbox}\usepgfplotslibrary{groupplots}\usetikzlibrary{calc}" +
           r"\usepackage[colorlinks]{hyperref}\pgfplotsset{compat=1.18}" +
           r"\providecommand{\evaluationplot}[1]{#1}"
           r"\providecommand{\evaluationtablerules}{\arrayrulecolor{gray!65}}"
           r"\providecommand{\evaluationrulecolor}{\color{black}}" +
           r"\begin{document}\section*{Torch simulator: experiment figures}" +
           inputs + r"\end{document}")
    (out/'simulation_figures.tex').write_text(doc+'\n')
    hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest()
            for name in ('runs.csv','table.csv','metadata.json','first_transactions_1000ms.csv')}
    hashes.update({'../throughput/'+name:hashlib.sha256((throughput_source/name).read_bytes()).hexdigest()
        for name in ('runs.csv','series.csv','capacity_runs.csv','metadata.json')})
    hashes.update({'../prolonged_throughput/'+name:hashlib.sha256((SIM/'results/prolonged_throughput'/name).read_bytes()).hexdigest()
        for name in ('runs.csv','series.csv','summary.csv','metadata.json','backlog.csv','cohorts.csv','submission_bins.csv','block_events.csv.gz')})
    hashes.update({'../large_epoch_capacity/'+name:hashlib.sha256((SIM/'results/large_epoch_capacity'/name).read_bytes()).hexdigest()
        for name in ('runs.csv','summary.csv','metadata.json')})
    for folder in ('prolonged_epoch_100', 'healthy_finality_100', 'healthy_finality_1000'):
        hashes.update({'../'+folder+'/'+path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted((SIM/'results'/folder).iterdir()) if path.is_file()})
    for name in ('prolonged_epoch_100.toml', 'healthy_finality_100.toml', 'healthy_finality_1000.toml',
                 'recent_evaluation_figures.py', 'build_matched_figures.py'):
        hashes['../../experiments/'+name] = hashlib.sha256((SIM/'experiments'/name).read_bytes()).hexdigest()
    hashes.update({'../../data/'+name:hashlib.sha256((SIM/'data'/name).read_bytes()).hexdigest()
        for name in ('reviewed_accepted_blocks.csv','reviewed_accepted_blocks.provenance.json')})
    (out/'figure_manifest.json').write_text(json.dumps({'inputs':hashes,'simulator_commit':metadata.get('simulator_commit', metadata.get('source_commit')),
            'simulation_source_sha256':metadata['source_sha256'],'simulations':len(raw),'summary_points':len(rows),
            'additional_simulations': {'prolonged_epoch_100':9, 'healthy_finality_100':144, 'healthy_finality_1000':144},
            'generated_outputs':{name+'.tex':hashlib.sha256((out/(name+'.tex')).read_bytes()).hexdigest() for name in panels},
            'uncertainty':'observed minimum and maximum across three seeds; not confidence intervals',
            'source':'results/matched_handoff','generation':'python experiments/build_matched_figures.py --compile'},indent=2)+'\n')
    if compile_pdf:
        for _ in range(2):
            result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error',
                    '-output-directory',str(out),str(out/'simulation_figures.tex')],cwd=out,
                    capture_output=True,text=True)
            (out/'build.log').write_text(result.stdout)
            if result.returncode:
                raise RuntimeError(result.stdout[-5000:])
        print(out/'simulation_figures.pdf')


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=SIM/'results/matched_handoff')
    parser.add_argument('--out',type=Path,default=SIM/'figures/matched')
    parser.add_argument('--compile',action='store_true')
    args=parser.parse_args()
    build(args.source.resolve(),args.out.resolve(),args.compile)


if __name__=='__main__':main()
