"""Message and byte accounting for timed runs (design §§5, 9).

Messages are accounted at send time by `(view, msg_type, attempt)`. A proposal sent to a
validator outside the block's source committee is classified as `Disseminate`; all other
proposals are classified as `Propose`. Byte counts are computed by `SizeModel`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from torchsim.chain import make_tree, Anchor, Tree
from torchsim.gamma import Committees, Gamma
from torchsim.rules import Rules
from torchsim.types import (
    EpochChange,
    QC,
    AggQC,
    Block,
    Intent,
    Message,
    NewView,
    Propose,
    ValidatorId,
    Vote,
    referenced,
)

type _RowKey = tuple[int, str, bool]


@dataclass(frozen=True, slots=True)
class SizeModel:
    """Wire-size parameters (in bytes) for consensus messages and certificates."""

    digest_bytes: int = 32
    sig_bytes: int = 64  # single BLS/Ed25519 signature
    agg_sig_bytes: int = 64  # aggregate BLS signature
    header_bytes: int = 96  # view, proposer, epoch tags, metadata
    tx_bytes: int = 256  # bytes per transaction
    vote_bytes: int = 104  # view + digest + sender + sig
    intent_bytes: int = 80  # epoch + view + sender + sig
    newview_overhead: int = 72  # view + sender + sig

    def bitmap_bytes(self, n: int) -> int:
        """Signer bitmap length in bytes for a committee of size `n`."""
        return (n + 7) // 8

    def qc_bytes(self, n: int) -> int:
        """Size of a quorum certificate for committee size `n`."""
        return self.digest_bytes + 8 + self.agg_sig_bytes + self.bitmap_bytes(n)

    def aggqc_bytes(self, agg: AggQC, n: int) -> int:
        """Size of an aggregate QC carrying `len(agg.newviews)` constituent NewViews."""
        bm = self.bitmap_bytes(n)
        return 8 + self.agg_sig_bytes + bm + len(agg.newviews) * (self.digest_bytes + 8 + bm)

    def block_bytes(self, block: Block, n: int) -> int:
        """Size of a proposed block including header, justification, and payload."""
        justif = block.justif
        if justif is None:
            justif_bytes = 0
        elif isinstance(justif, QC):
            justif_bytes = self.qc_bytes(n)
        else:
            justif_bytes = self.aggqc_bytes(justif, n)
        return self.header_bytes + justif_bytes + block.payload * self.tx_bytes

    def message_bytes(self, msg: Message, n: int) -> int:
        """Wire size in bytes of a consensus message `msg` under committee size `n`."""
        match msg:
            case EpochChange(chain=chain):
                return self.qc_bytes(n) + sum(self.block_bytes(b, n) - b.payload * self.tx_bytes for b in chain)
            case Propose(block):
                return self.block_bytes(block, n)
            case Vote():
                return self.vote_bytes
            case NewView():
                return self.newview_overhead + self.qc_bytes(n)
            case Intent():
                return self.intent_bytes


@dataclass(frozen=True, slots=True)
class MessageRow:
    """Aggregated message and byte statistics for one `(view, msg_type, attempt)` bucket."""

    view: int
    msg_type: str  # "Propose", "Disseminate", "Vote", "NewView", "Intent"
    attempt: bool
    count: int
    bytes: int
    peak_inbound_msgs: int
    peak_inbound_bytes: int


class MessageAccountant:
    """Tracks message counts, byte volumes, and per-recipient inbound peaks across a run."""

    def __init__(
        self,
        root: Anchor,
        rules: Rules,
        gamma: Gamma,
        committee_size: int,
        size_model: SizeModel | None = None,
    ) -> None:
        if committee_size <= 0:
            raise ValueError("committee_size must be positive")
        self.committee_size = committee_size
        self.size_model = SizeModel() if size_model is None else size_model
        self._tree = make_tree(root, rules)
        self._committees = Committees(self._tree, gamma)

        self._counts: Counter[_RowKey] = Counter()
        self._bytes: Counter[_RowKey] = Counter()
        self._inbound_msgs: defaultdict[_RowKey, Counter[ValidatorId]] = defaultdict(Counter)
        self._inbound_bytes: defaultdict[_RowKey, Counter[ValidatorId]] = defaultdict(Counter)
        self._view_inbound_msgs: defaultdict[int, Counter[ValidatorId]] = defaultdict(Counter)
        self._view_inbound_bytes: defaultdict[int, Counter[ValidatorId]] = defaultdict(Counter)

    def record(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> None:
        """Record a message sent from `src` to `dst`."""
        del src  # sender is part of the send-hook interface; classification uses msg and dst
        view: int
        msg_type: str
        attempt: bool

        match msg:
            case Propose(block):
                if block.digest not in self._tree and block.justif is not None:
                    if not self._tree.lacking(referenced(block.justif)):
                        self._tree.add(block)
                view = block.view
                in_tree = block.digest in self._tree
                attempt = in_tree and self._tree.is_attempt(block.digest)
                committee = self._committees.of_source(block.digest) if in_tree else None
                msg_type = "Disseminate" if committee is not None and dst not in committee else "Propose"
            case Vote(vote_view, digest, _):
                view = vote_view
                msg_type = "Vote"
                attempt = digest in self._tree and self._tree.is_attempt(digest)
            case NewView(nv_view, _, _):
                view = nv_view
                msg_type = "NewView"
                attempt = False
            case Intent(_, intent_view, _):
                view = intent_view
                msg_type = "Intent"
                attempt = False

        nbytes = self.size_model.message_bytes(msg, self.committee_size)
        key: _RowKey = (view, msg_type, attempt)
        self._counts[key] += 1
        self._bytes[key] += nbytes
        self._inbound_msgs[key][dst] += 1
        self._inbound_bytes[key][dst] += nbytes
        self._view_inbound_msgs[view][dst] += 1
        self._view_inbound_bytes[view][dst] += nbytes

    def rows(self) -> list[MessageRow]:
        """Return one `MessageRow` per observed `(view, msg_type, attempt)` bucket, sorted."""
        result: list[MessageRow] = []
        for key in sorted(self._counts):
            view, msg_type, attempt = key
            result.append(
                MessageRow(
                    view=view,
                    msg_type=msg_type,
                    attempt=attempt,
                    count=self._counts[key],
                    bytes=self._bytes[key],
                    peak_inbound_msgs=max(self._inbound_msgs[key].values()),
                    peak_inbound_bytes=max(self._inbound_bytes[key].values()),
                )
            )
        return result

    def peak_inbound_per_view(self) -> dict[int, tuple[int, int]]:
        """For each observed view, return `(max_msgs, max_bytes)` received by any single node
        across all message types in that view."""
        return {
            view: (
                max(self._view_inbound_msgs[view].values()),
                max(self._view_inbound_bytes[view].values()),
            )
            for view in sorted(self._view_inbound_msgs)
        }

    def summary(self) -> dict[str, int]:
        """Total message counts by `msg_type`, plus `attempt_votes` and `ordinary_votes`."""
        totals: dict[str, int] = {
            "Propose": 0,
            "Disseminate": 0,
            "Vote": 0,
            "NewView": 0,
            "Intent": 0,
            "attempt_votes": 0,
            "ordinary_votes": 0,
        }
        for (_view, msg_type, attempt), count in self._counts.items():
            totals[msg_type] += count
            if msg_type == "Vote":
                if attempt:
                    totals["attempt_votes"] += count
                else:
                    totals["ordinary_votes"] += count
        return totals
