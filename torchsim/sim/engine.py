"""The timed driver.

One priority queue of (time, sequence number, node, input). The sequence number breaks ties,
so the order of simultaneous events is fixed. The loop pops an input, has the node handle it,
shows the step to the observers, and schedules what the outputs ask for: a delivery for each
message, after the network's delay, and a timer for each view entered, after the pacemaker's
duration. A message a node sends to itself is delivered at once.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence
from typing import Protocol

from torchsim.fhs import BuildAt, EnteredView
from torchsim.node import Deliver, Input, Output, Start, Timeout
from torchsim.pacemaker import ArmTimer, Pacemaker
from torchsim.sim.network import Network
from torchsim.sim.observer import Observer
from torchsim.sync import Process
from torchsim.types import Broadcast, Message, Send, ValidatorId


class Engine:
    def __init__(
        self,
        nodes: Sequence[Process],
        network: Network,
        pacemaker: Callable[[], Pacemaker] | None,
        observers: Sequence[Observer] = (),
    ) -> None:
        self.nodes = {node.me: node for node in nodes}
        self.network = network
        self.now = 0.0
        self.steps = 0  # inputs handled
        self._order = sorted(self.nodes)
        self._pacemakers = None if pacemaker is None else {me: pacemaker() for me in self._order}
        self._observers = tuple(observers)
        self._queue: list[tuple[float, int, ValidatorId, Input]] = []
        self._seq = 0
        for me in self._order:
            self._push(0.0, me, Start())

    def run(self, until: float) -> None:
        """Handle every input due at or before `until`."""
        queue = self._queue
        while queue and queue[0][0] <= until:
            self.now, _, me, inp = heapq.heappop(queue)
            self._handle(me, inp)

    def run_until(self, stop: Callable[[], bool], *, limit: float) -> None:
        """Handle inputs until `stop()` returns true or the clock passes `limit`."""
        queue = self._queue
        while queue and queue[0][0] <= limit and not stop():
            self.now, _, me, inp = heapq.heappop(queue)
            self._handle(me, inp)

    def _push(self, at: float, me: ValidatorId, inp: Input) -> None:
        self._seq += 1
        heapq.heappush(self._queue, (at, self._seq, me, inp))

    def _handle(self, me: ValidatorId, inp: Input) -> None:
        self.steps += 1
        outputs = self.nodes[me].handle(self.now, inp)
        for observer in self._observers:
            observer.step(self.now, me, inp, outputs)
        for output in outputs:
            match output:
                case BuildAt(at, ready):
                    self._push(at, me, ready)
                case Send(to, msg):
                    self._send(me, to, msg)
                case Broadcast(msg):
                    # To every node of the run, members of the committee or not.
                    self._send(me, me, msg)
                    for to in self._order:
                        if to != me:
                            self._send(me, to, msg)
                case ArmTimer(epoch, view, after):
                    self._push(self.now + after, me, Timeout(epoch, view))
                case EnteredView(epoch, view) if self._pacemakers is not None:
                    after = self._pacemakers[me].duration(output)
                    self._push(self.now + after, me, Timeout(epoch, view))
                case _:
                    pass

    def _send(self, frm: ValidatorId, to: ValidatorId, msg: Message) -> None:
        delay = self.network.send(frm, to, msg)
        if to == frm:
            self._handle(frm, Deliver(msg))
        else:
            self._push(self.now + delay, to, Deliver(msg))
