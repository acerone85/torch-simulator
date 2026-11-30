"""Direct event-count throughput on the eventual final chain, not inferred from latency."""
from __future__ import annotations
from collections.abc import Sequence
import math
from torchsim.sim.traces import BlockTraceRow


def throughput_measurements(blocks: Sequence[BlockTraceRow], origin: float, rate: float,
                            window: float, loss: float) -> dict[str, object]:
    target = math.floor(rate*window)
    events: list[tuple[float, float, int]] = []
    for b in blocks:
        if not b.on_final_chain or b.final_at is None or b.payload == 0:
            continue
        count = max(0, min(target,b.cum)-max(1,b.cum-b.payload+1)+1)
        if count:
            assert b.certified_at is not None
            events.append((b.certified_at-origin,b.final_at-origin,count))
    assert sum(n for _,_,n in events)==target, 'incomplete throughput cohort'
    def count_at(index: int, start: float, end: float) -> int:
        # Half-open windows; every event belongs to exactly one bin.
        return sum(e[2] for e in events if start <= e[index] < end)
    summary: dict[str, float | int | None] = {'transactions':target}
    for name,start,end in [('loss',0.0,loss),('recovery',loss,window),('whole',0.0,window)]:
        for kind,index in [('certified',0),('finalised',1)]:
            n=count_at(index,start,end)
            summary[f'{name}_{kind}_tx']=n
            summary[f'{name}_{kind}_tps']=n/(end-start) if end>start else None
    # Common 1s bins through the submission window, identical across protocols.
    bins=[]
    for k in range(math.ceil(window)):
        end=min(float(k+1),window)
        bins.append(dict(start_s=float(k),end_s=end,
            certified_tx=count_at(0,float(k),end), finalised_tx=count_at(1,float(k),end),
            certified_cumulative_tx=count_at(0,0,end),finalised_cumulative_tx=count_at(1,0,end)))
    return dict(summary=summary,bins=bins)
