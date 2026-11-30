"""Generate direct-throughput figures and tables from saved event counts."""
from __future__ import annotations
import csv
from pathlib import Path
import statistics


def throughput_section(source: Path,out: Path) -> str:
    runs=list(csv.DictReader((source/'runs.csv').open()))
    capacities=list(csv.DictReader((source/'capacity_runs.csv').open()))
    large=source.parent/'large_epoch_capacity'
    capacities+=list(csv.DictReader((large/'runs.csv').open()))
    epoch_parameters=sorted({int(r['minlen']) for r in capacities})
    assert all(float(r['empty_blocks_per_handoff'])==(1 if r['protocol']=='finality-gated' else 0) for r in capacities)
    prolonged=source.parent/'prolonged_throughput'
    series=list(csv.DictReader((prolonged/'series.csv').open()))
    prolonged_summary=list(csv.DictReader((prolonged/'summary.csv').open()))
    styles={'torch':'color=TorchBlue,mark=*','finality-gated':'color=GatedOrange,mark=triangle*,densely dashed','b0':'color=StaticGray,mark=square*,dashdotted'}
    labels={'torch':'Torch','finality-gated':'Finality-gated','b0':'Static FHS'}
    def capacity(proto: str,m: int,pace: int=0) -> float:
        return statistics.median(float(r['finalised_tx_per_s']) for r in capacities if r['protocol']==proto and int(r['minlen'])==m and float(r['payload_interval_ms'])==pace)
    def count(proto: str,loss: int,key: str) -> float:
        return statistics.median(float(r[key]) for r in runs if r['protocol']==proto and float(r['pacing_ms'])==200 and float(r['loss_s'])==loss and float(r['load_pct'])==50)
    def prolonged_value(proto: str,loss: int,key: str) -> float:
        return float(next(r[key] for r in prolonged_summary if r['protocol']==proto and float(r['pacing_ms'])==200 and float(r['loss_s'])==loss and float(r['load_pct'])==50))
    tex=[r'\begin{figure}[!ht]\centering',r'\definecolor{TorchBlue}{HTML}{0072B2}\definecolor{GatedOrange}{HTML}{D55E00}\definecolor{StaticGray}{HTML}{555555}',r'\begin{tikzpicture}',
        r'\begin{groupplot}[group style={group size=3 by 1,horizontal sep=1.25cm},scale only axis,width=0.245\textwidth,height=3.4cm,tick label style={font=\scriptsize},label style={font=\footnotesize},title style={font=\footnotesize},grid=major,legend columns=3,legend style={draw=none,font=\small},scaled y ticks=false]'
        ,r'\nextgroupplot[title={(a) Saturated healthy throughput},xlabel={Epoch parameter $M$},ylabel={Finalised tx/s},xmode=log,log basis x=10,xtick={10,100,1000,10000},xmin=4,xmax=15000,ymin=400,ymax=620,legend to name=leg:throughput]']
    for proto in styles:
        tex.append('\\addplot['+styles[proto]+',line width=0.8pt] coordinates {'+' '.join(f'({m},{capacity(proto,m):.9f})' for m in epoch_parameters)+'};')
        tex.append('\\addlegendentry{'+labels[proto]+'}')
    for kind,label in [('certified','(b) Certified transactions'),('finalised','(c) Finalised transactions')]:
        xmax,ymax,yticks,xlabel=(120,1100,'0,500,1000','Time since handoff (s)') if kind=='certified' else (30,16500,'0,7500,15000','Time since recovery (s)')
        xticks='0,40,80,120' if kind=='certified' else '0,10,20,30'
        tex.append('\\nextgroupplot[title={'+label+'},xlabel={'+xlabel+'},xmin=0,xmax='+str(xmax)+',ymin=0,ymax='+str(ymax)+',xtick={'+xticks+'},ytick={'+yticks+'}]')
        for proto in styles:
            vals=[]
            for sec in (range(1,121) if kind=='certified' else range(121,151)):
                vs=[float(r[kind+'_cumulative_tx']) for r in series if r['protocol']==proto and float(r['pacing_ms'])==200 and float(r['loss_s'])==120 and float(r['load_pct'])==50 and float(r['end_s'])==sec]
                vals.append((sec if kind=='certified' else sec-120,statistics.median(vs)))
            tex.append('\\addplot['+styles[proto]+',mark=none,line width=0.8pt] coordinates {(0,0) '+' '.join(f'({sec},{v:.9f})' for sec,v in vals)+'};')
    tex += [r'\end{groupplot}',r'\node[anchor=north] at ($(group c2r1.south)+(0,-1.0cm)$) {\pgfplotslegendfromname{leg:throughput}};',r'\end{tikzpicture}',
        r'\caption{Direct transaction throughput for Torch, Finality-gated and static FHS. (a) Saturated healthy runs, no payload pacing, epoch parameter $M\in\{5,10,20,50,100,1000,10000\}$. Each point is median finalised TPS over three seeds, with three warmup and 20 measured epochs for $M\leq1000$, and one warmup and two measured epochs for $M=10000$. (b,c) Prolonged disturbance with $I=200$\,ms, $D=120$\,s and 50\% reference load. Panel (b) covers the entire stall; panel (c) begins when finality is restored and covers the next 30\,s. Curves are medians across three seeds of cumulative counts at one-second endpoints, joined by straight segments. Certification counts include only transactions that eventually finalise; panel (c) counts first production of finality evidence. Both count transactions from the identical 150\,s submission set, not blocks; all protocols finalise zero transactions before recovery.}',r'\label{fig:direct-throughput}\end{figure}']
    (out/'fig_throughput.tex').write_text('\n'.join(tex)+'\n')
    table=[]
    for pace in [0,200,500,1000]:
        for m in epoch_parameters:
            table.append(dict(pacing_ms=pace,minlen=m,**{proto+'_finalised_tps':capacity(proto,m,pace) for proto in styles}))
    with (out/'throughput_capacity_summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    classified=list(csv.DictReader((source.parents[1]/'data/reviewed_accepted_blocks.csv').open()))
    trace=[r for r in classified if float(r['pacing_ms'])==200 and float(r['loss_s'])==120]
    classification_tex=[r'\begin{table}[H]\centering\small',r'\begin{tabular}{lrrr}\toprule',
           r'&\multicolumn{2}{c}{Before recovery}&Eventually\\',
           r'Accepted block category&Included&Certified&finalised\\\midrule']
    totals=[0,0,0]
    for kind,label in [('snapshot','Replacement snapshot'),('stretch','Nonattempt stretch blocks'),('attempt','Transition attempt')]:
        selected=[r for r in trace if r['kind']==kind]
        counts=[sum(int(r['last_tx'])-int(r['first_tx'])+1 for r in selected),
                sum(int(r['last_tx'])-int(r['first_tx'])+1 for r in selected if r['certified_s'] and float(r['certified_s'])<120),
                sum(int(r['last_tx'])-int(r['first_tx'])+1 for r in selected if r['final_s'])]
        totals=[x+y for x,y in zip(totals,counts)]
        classification_tex.append(label+'&'+'&'.join(str(x) for x in counts)+r'\\')
    assert totals==[1100,1000,1100]
    classification_tex += [r'\midrule Total&'+'&'.join(str(x) for x in totals)+r'\\\bottomrule\end{tabular}',
              r'\caption{Transactions on the eventual finalised chain in the seed-0 Torch trace at $I=200$\,ms, $D=120$\,s and 50\% reference load. All 1100 included transactions eventually finalise; the last 100 are certified only after recovery.}',
              r'\label{tab:accepted-block-categories}\end{table}']
    (out/'table_accepted_block_categories.tex').write_text('\n'.join(classification_tex)+'\n')
    return ""
