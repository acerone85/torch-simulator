"""The blocks of the paper's Figure 1, runs (a), (b) and (c), as tables.

Epoch 2 starts at height 10 with M = 4, so its snapshot block is at height 12. The committees
and leader schedules are those of Appendix A: C_2 = {V0..V3}, C_3 = {N0..N3}, and the leader
of view v is member (v - 1) mod 4. The runs start from an anchor, the transition attempt of
epoch 1 at height 9 and view 19.

Every tag in these tables is read off the figure and the appendix text, not computed.
"""

from __future__ import annotations

from dataclasses import dataclass

from torchsim.chain import Tree, anchor
from torchsim.gamma import Committee, TableGamma
from torchsim.rules import Rules
from torchsim.types import QC, AggQC, Block, Digest, NewView, ValidatorId

V: tuple[ValidatorId, ...] = (0, 1, 2, 3)
N: tuple[ValidatorId, ...] = (4, 5, 6, 7)
V0, V1, V2, V3 = V
N0, N1, N2, N3 = N
M = 4

# Epoch 1's start height is not in the figure; 6 is the latest that allows an attempt at 9.
ANCHOR = anchor(height=9, view=19, src=1, tgt=2, estart=6)
ANCHOR_NAME = "A9"


@dataclass(frozen=True)
class Row:
    name: str
    height: int
    view: int
    on: str  # the block certified by qc(justif(B)), i.e. the parent
    src: int
    tgt: int
    estart: int
    # For a block justified by an AggQC: the NewViews it aggregates, as (sender, block of the
    # carried QC). Empty for a block justified by its parent's QC.
    newviews: tuple[tuple[ValidatorId, str], ...] = ()


# (a) The good case.
RUN_A = (
    Row("B10", 10, 20, "A9", 2, 2, 10),
    Row("B11", 11, 21, "B10", 2, 2, 10),
    Row("B12", 12, 22, "B11", 2, 2, 10),
    Row("B13", 13, 23, "B12", 2, 3, 10),
    Row("B14", 14, 24, "B13", 3, 3, 14),
    Row("B15", 15, 25, "B14", 3, 3, 14),
    Row("B16", 16, 26, "B15", 3, 3, 14),
)

# (b) The fork of Appendix A.3 and the new-committee recovery of A.1. The D blocks are the
# delayed proposals of the even views; the paper names only D17, the others follow its
# pattern. B17 and B18 extend beyond the figure, as the last two rows of the A.1 table do.
RUN_B = (
    Row("B10", 10, 20, "A9", 2, 2, 10),
    Row("B11", 11, 21, "B10", 2, 2, 10),
    Row("D12", 12, 22, "B11", 2, 2, 10),
    Row("B11'", 11, 23, "B10", 2, 2, 10, ((V2, "B10"), (V3, "B10"), (V0, "B10"))),
    Row("D12'", 12, 24, "B11'", 2, 2, 10),
    Row("B12", 12, 25, "B11", 2, 2, 10, ((V1, "B11"), (V2, "B10"), (V0, "B10"))),
    Row("D13", 13, 26, "B12", 2, 3, 10),
    Row("B12'", 12, 27, "B11'", 2, 2, 10, ((V2, "B11"), (V3, "B11'"), (V0, "B11"))),
    Row("D13'", 13, 28, "B12'", 2, 3, 10),
    Row("B13", 13, 29, "B12", 2, 2, 10, ((V1, "B12"), (V2, "B11'"), (V0, "B11'"))),
    Row("D14", 14, 30, "B13", 2, 3, 10),
    Row("B13'", 13, 31, "B12'", 2, 2, 10, ((V2, "B12"), (V3, "B12'"), (V0, "B12"))),
    Row("D14'", 14, 32, "B13'", 2, 3, 10),
    Row("B14", 14, 33, "B13", 2, 2, 10, ((V1, "B13"), (V2, "B12'"), (V0, "B12'"))),
    Row("B15", 15, 34, "B14", 2, 3, 10),
    Row("B16'", 16, 35, "B15", 3, 3, 16),
    Row("D17", 17, 36, "B16'", 3, 3, 16),
    Row("B16", 16, 37, "B15", 3, 3, 16, ((N0, "B15"), (N1, "B15"), (N2, "B15"))),
    Row("B17", 17, 38, "B16", 3, 3, 16),
    Row("B18", 18, 39, "B17", 3, 3, 16),
)

# (c) The old-committee retry of Appendix A.2. B17 extends beyond the figure.
RUN_C = (
    Row("B10", 10, 20, "A9", 2, 2, 10),
    Row("B11", 11, 21, "B10", 2, 2, 10),
    Row("B12", 12, 22, "B11", 2, 2, 10),
    Row("B13", 13, 23, "B12", 2, 3, 10),
    Row("B14'", 14, 24, "B13", 3, 3, 14),
    Row("B13'", 13, 25, "B12", 2, 2, 10, ((V0, "B12"), (V1, "B12"), (V2, "B12"))),
    Row("B14", 14, 26, "B13'", 2, 3, 10),
    Row("B15", 15, 27, "B14", 3, 3, 15),
    Row("B16", 16, 28, "B15", 3, 3, 15),
    Row("B17", 17, 29, "B16", 3, 3, 15),
)

RUNS = {"a": RUN_A, "b": RUN_B, "c": RUN_C}

C2, C3 = Committee(V), Committee(N)

# Runs (a) and (c): the anchor fixes C_2, and the snapshot block B12 of view 22 names C_3.
GAMMA = TableGamma({2: C2}, {(3, 22): C3})

# Run (b): the two branches have the snapshot candidates B12, of view 25, and B12', of view 27,
# "which may select different incoming committees" (Appendix A.1). The branch through B12 names
# C_3. The appendix does not say what the rival branch names, so the run is replayed under both
# choices: a third committee, and C_3 again.
RIVAL: tuple[ValidatorId, ...] = (8, 9, 10, 11)
GAMMA_B = {
    "another committee": TableGamma({2: C2}, {(3, 25): C3, (3, 27): Committee(RIVAL)}),
    "the same committee": TableGamma({2: C2}, {(3, 25): C3, (3, 27): C3}),
}


def committee(epoch: int) -> tuple[ValidatorId, ...]:
    return {2: V, 3: N}[epoch]


def leader(epoch: int, view: int) -> ValidatorId:
    return committee(epoch)[(view - 1) % 4]


class Built:
    """A tree holding the blocks of some rows, built by hand with the tags the rows claim."""

    def __init__(self, rows: tuple[Row, ...] = ()) -> None:
        self.tree = Tree(ANCHOR, Rules(minlen=M))
        self.digest: dict[str, Digest] = {ANCHOR_NAME: ANCHOR.block.digest}
        for row in rows:
            self.admit(row)

    def qc(self, name: str) -> QC:
        """A QC for a named block, signed by the whole committee of its source epoch."""
        digest = self.digest[name]
        if name == ANCHOR_NAME:
            return QC(digest, ANCHOR.block.view, frozenset())
        return QC(digest, self.tree.view(digest), frozenset(committee(self.tree.src(digest))))

    def block(self, row: Row) -> Block:
        justif: QC | AggQC
        if row.newviews:
            newviews = tuple(NewView(row.view - 1, self.qc(b), sender) for sender, b in row.newviews)
            justif = AggQC(row.view - 1, newviews)
        else:
            justif = self.qc(row.on)
        return Block(
            view=row.view,
            proposer=leader(row.src, row.view),
            justif=justif,
            payload=0,
            tgt=row.tgt,
            estart=row.estart,
        )

    def admit(self, row: Row) -> Digest:
        self.digest[row.name] = self.tree.add(self.block(row))
        return self.digest[row.name]
