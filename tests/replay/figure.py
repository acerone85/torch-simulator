"""What the three replays of Figure 1 share."""

from __future__ import annotations

from tests.fig1 import ANCHOR, ANCHOR_NAME, M, Row, leader
from torchsim.chain import Tree
from torchsim.fhs import Instance
from torchsim.gamma import Committee, Gamma
from torchsim.node import torch_node
from torchsim.rules import Rules
from torchsim.sim.script import Script
from torchsim.torch import Overlay
from torchsim.types import AggQC, Block, Intent, Message, NewView, Propose, ValidatorId, Vote


def script(nodes: tuple[ValidatorId, ...], gamma: Gamma) -> Script:
    s = Script([torch_node(v, ANCHOR, Rules(minlen=M), gamma) for v in nodes])
    s.names[ANCHOR.block.digest] = ANCHOR_NAME
    return s


def instance(s: Script, node: ValidatorId, epoch: int) -> Instance | None:
    """The instance of `epoch` at `node` if it is Active."""
    router = s.nodes[node].router
    assert isinstance(router, Overlay)
    return router.instance(epoch)


def committees(s: Script, epoch: int) -> set[Committee]:
    """The committees the instances of `epoch` took at activation, over all nodes."""
    found: set[Committee] = set()
    for node in s.nodes.values():
        assert isinstance(node.router, Overlay)
        committee = node.router.committee(epoch)
        if committee is not None:
            found.add(committee)
    return found


def high_qc(s: Script, node: ValidatorId, epoch: int) -> str:
    """The name of the block that highQC certifies at the Active instance of `epoch`."""
    inst = instance(s, node, epoch)
    assert inst is not None
    return s.label(inst.high_qc.digest)


def votes_for(s: Script, block: Block) -> list[Vote]:
    """Every vote sent for `block`, one per recipient."""
    return [v for v in s.sent(Vote) if v.digest == block.digest]


class Added:
    """The proposals the driver delivers beyond those the script asks for. Each call returns
    the ones since the call before, in order, as (recipient, block, the delivery the script
    asked for that needed the block)."""

    def __init__(self, s: Script) -> None:
        self._s = s
        self._counted = 0

    def __call__(self) -> list[tuple[ValidatorId, str, str]]:
        s = self._s
        new = s.supplied[self._counted :]
        self._counted = len(s.supplied)
        return [(x.to, s.label(x.block), self._asked(x.needed_by)) for x in new]

    def _asked(self, msg: Message) -> str:
        match msg:
            case Propose(block):
                return self._s.label(block.digest)
            case Vote():
                return f"votes for {self._s.label(msg.digest)}"
            case NewView():
                return f"NewViews for {msg.view}"
            case Intent():
                return f"Intents for ({msg.epoch}, {msg.view})"
            case _:
                return "Epoch change"


def steps(s: Script, note: object) -> set[ValidatorId]:
    """The nodes that produced `note`."""
    return {e.node for e in s.log if e.output == note}


def check_blocks(s: Script, rows: tuple[Row, ...]) -> None:
    """The blocks proposed in the run are the rows of the figure, one for one: the same names,
    heights, views, parents, tags and proposers, and for a block on an AggQC the same NewView
    senders and carried QCs. A row is found by its source epoch and view: two epochs may each
    have a block at the same view."""
    tree = Tree(ANCHOR, Rules(minlen=M))
    for block in s.blocks.values():
        tree.add(block)
    found_at = {(tree.src(b.digest), b.view): b for b in s.blocks.values()}
    assert len(found_at) == len(s.blocks) == len(rows)

    for row in rows:
        block = found_at[row.src, row.view]
        d = block.digest
        parent = tree.parent(d)
        assert parent is not None
        found = (s.label(d), tree.height(d), s.label(parent), tree.src(d), block.tgt, block.estart)
        assert found == (row.name, row.height, row.on, row.src, row.tgt, row.estart)
        assert tree.tags_valid(d)
        assert block.proposer == leader(row.src, row.view)
        if isinstance(block.justif, AggQC):
            assert block.justif.view == row.view - 1
            carried = [(nv.sender, s.label(nv.qc.digest)) for nv in block.justif.newviews]
            assert sorted(carried) == sorted(row.newviews)
        else:
            assert row.newviews == ()
