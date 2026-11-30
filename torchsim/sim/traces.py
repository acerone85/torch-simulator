"""Full trace tables, handoff metrics, post-hoc latency statistics and persistence.

`TraceCollector` implements `Observer` and builds the `blocks` and `handoffs` tables of
design §9 from a timed run. Submit-to-final transaction latency is derived afterwards from the
block table and the FIFO arrival rate without instantiating per-transaction objects (§8).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import subprocess
from bisect import bisect_left
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import IO

from torchsim.chain import make_tree, Anchor, Tree, snapshot_height
from torchsim.fhs import Finalised
from torchsim.gamma import Committees, Gamma
from torchsim.node import Deliver, FormedQC, Input, Output
from torchsim.rules import INFINITY, Rules
from torchsim.torch import Activated, Completed
from torchsim.types import EpochInstalled, Block, Broadcast, Digest, Propose, ValidatorId

# ---------------------------------------------------------------------------- trace rows


@dataclass(frozen=True, slots=True)
class BlockTraceRow:
    """One row of the `blocks` table: one proposed block with timing and classification."""

    digest: Digest
    height: int
    view: int
    proposer: ValidatorId
    src: int
    tgt: int
    estart: int
    payload: int
    cum: int
    kind: str
    is_attempt: bool
    above_snapshot: bool
    proposed_at: float
    certified_at: float | None
    final_at: float | None
    final_view: int | None
    final_all_at: float | None
    on_final_chain: bool


@dataclass(frozen=True, slots=True)
class HandoffRow:
    """One row of the `handoffs` table: one outgoing epoch boundary."""

    epoch: int
    estart: int
    snapshot_height: int
    snapshot_view: int | None
    snapshot_proposed_at: float | None
    snapshot_final_at: float | None
    snapshot_final_view: int | None
    attempts_proposed: int
    certified_attempt_view: int | None
    certified_attempt_height: int | None
    certified_attempt_final_at: float | None
    certified_attempt_final_view: int | None
    surviving_stretch_blocks: int
    orphaned_stretch_blocks: int
    empty_final_blocks: int
    handoff_finalised_payload: int
    first_new_view: int | None
    first_new_proposed_at: float | None
    first_new_final_at: float | None
    first_new_final_view: int | None
    activation_first_at: float | None
    activation_all_at: float | None
    completion_first_at: float | None
    completion_all_at: float | None
    rotation_latency_views: int | None
    rotation_latency_time: float | None


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Exact submit-to-final transaction latency summary."""

    tx_count: int
    mean: float
    p50: float
    p95: float
    p99: float
    min: float
    max: float


# ---------------------------------------------------------------------------- trace collector


@dataclass(slots=True)
class _BlockEntry:
    digest: Digest
    height: int
    view: int
    proposer: ValidatorId
    src: int
    tgt: int
    estart: int
    payload: int
    cum: int
    proposed_at: float
    certified_at: float | None = None
    final_at: float | None = None
    final_view: int | None = None


def _block_kind(height: int, estart: int, src: int, tgt: int, rules: Rules) -> str:
    snap = snapshot_height(estart, rules.minlen)
    if height == estart and height > 0:
        return "first"
    if height == snap:
        return "snapshot"
    if not rules.payload_above_snapshot and height > snap:
        return "drain"
    if src != tgt:
        return "attempt"
    if height > snap and src == tgt:
        return "stretch"
    return "ordinary"


def _first_and_all(
    timestamps: Mapping[ValidatorId, float], members: Collection[ValidatorId]
) -> tuple[float | None, float | None]:
    if not members:
        return None, None
    present = [timestamps[m] for m in members if m in timestamps]
    if not present:
        return None, None
    first_at = min(present)
    all_at = max(present) if len(present) == len(members) else None
    return first_at, all_at


class TraceCollector:
    """Observer that records every block, finality milestone, and epoch lifecycle event.

    When `gamma` is supplied, `final_all_at` is computed over the block's source committee
    `C_src(B)`, `activation_*` over the incoming committee `C_{e+1}`, and `completion_*` over
    the outgoing committee `C_e`. Without `gamma`, all observed nodes are used.
    """

    def __init__(self, root: Anchor, rules: Rules, *, gamma: Gamma | None = None) -> None:
        self.qc_evidence_finality = False
        self._rules = rules
        self._tree = make_tree(root, rules)
        self._gamma = gamma
        self._committees = Committees(self._tree, gamma) if gamma is not None else None
        self._records: dict[Digest, _BlockEntry] = {}
        self._observed_nodes: set[ValidatorId] = set()
        self._highest_final: Digest | None = None
        self._finalised_epochs: set[int] = set()
        # Per-node strictly increasing finalised-height milestones and their timestamps.
        self._node_final_heights: dict[ValidatorId, list[int]] = {}
        self._node_final_times: dict[ValidatorId, list[float]] = {}
        # epoch -> {node -> first timestamp}
        self._activated: dict[int, dict[ValidatorId, float]] = {}
        self._completed: dict[int, dict[ValidatorId, float]] = {}

    def step(self, now: float, node: ValidatorId, inp: Input, outputs: Sequence[Output]) -> None:
        self._observed_nodes.add(node)
        for output in outputs:
            match output:
                case EpochInstalled(root, proof):
                    self._tree.install_root(root, proof.qc)
                case Broadcast(Propose(block)):
                    self._on_proposed(now, block)
                case FormedQC(qc):
                    entry = self._records.get(qc.digest)
                    if entry is not None and entry.certified_at is None:
                        entry.certified_at = now
                    if self.qc_evidence_finality:
                        self._on_finality_evidence(now, node, qc.digest)
                case Finalised(_, digest, by_view):
                    if by_view >= 0:
                        self._on_finalised(now, node, digest, by_view)
                    else:
                        match inp:
                            case Deliver(Propose(completing)):
                                self._on_finalised(now, node, digest, completing.view)
                            case _:
                                raise AssertionError("a block is finalised on a proposal")
                case Activated(epoch):
                    self._activated.setdefault(epoch, {}).setdefault(node, now)
                case Completed(epoch):
                    self._completed.setdefault(epoch, {}).setdefault(node, now)
                case _:
                    pass

    def _on_finality_evidence(self, now: float, node: ValidatorId, child: Digest) -> None:
        """QC(child) plus a consecutive certified parent is locally sufficient evidence.

        Observer-only endpoint: does not change voting, protocol finality, or epoch activation.
        Torch truncation still applies; Finality-gated epoch-start blocks are never payloads.
        """
        tree = self._tree
        parent = tree.parent(child)
        if parent is None or parent == tree.root or not tree.qc_link(parent, child):
            return
        if self._rules.handoff == "finality-gated":
            from torchsim.finality_gated import FinalityGatedTree
            assert isinstance(tree, FinalityGatedTree)
            if parent in tree.virtual:
                return
            while tree.is_drain(parent):
                previous = tree.parent(parent)
                assert previous is not None
                parent = previous
        elif self._rules.truncation:
            parent = tree.ancestor_at(parent, min(tree.height(parent),
                       snapshot_height(tree.estart(parent), self._rules.minlen)))
            if parent is None:
                return
        self._on_finalised(now, node, parent, tree.view(child))

    def _on_proposed(self, now: float, block: Block) -> None:
        if block.digest in self._records:
            return
        tree = self._tree
        d = tree.add(block)
        self._records[d] = _BlockEntry(
            digest=d,
            height=tree.height(d),
            view=block.view,
            proposer=block.proposer,
            src=tree.src(d),
            tgt=block.tgt,
            estart=block.estart,
            payload=block.payload,
            cum=tree.cum(d),
            proposed_at=now,
        )

    def _on_finalised(self, now: float, node: ValidatorId, digest: Digest, view: int) -> None:
        h = self._tree.height(digest)
        heights = self._node_final_heights.setdefault(node, [])
        if not heights or h > heights[-1]:
            heights.append(h)
            self._node_final_times.setdefault(node, []).append(now)

        if self._highest_final is None or h > self._tree.height(self._highest_final):
            self._highest_final = digest

        at: Digest | None = digest
        while at is not None and (entry := self._records.get(at)) is not None and entry.final_at is None:
            entry.final_at = now
            entry.final_view = view
            self._finalised_epochs.add(entry.src)
            at = self._tree.parent(at)

    def completed_handoffs(self) -> int:
        """Count of epochs `e >= 0` whose successor epoch `e + 1` has at least one finalised block."""
        return sum(1 for ep in self._finalised_epochs if ep >= 1)

    def finalised_height(self) -> int:
        """Height of the highest finalised block observed so far (0 if only anchor)."""
        if self._highest_final is None:
            return 0
        return self._tree.height(self._highest_final)

    def _final_chain(self) -> set[Digest]:
        chain: set[Digest] = set()
        at = self._highest_final
        while at is not None and at in self._records:
            chain.add(at)
            at = self._tree.parent(at)
        return chain

    def _final_all_at(self, height: int, members: Collection[ValidatorId]) -> float | None:
        if not members:
            return None
        latest = -math.inf
        for member in members:
            heights = self._node_final_heights.get(member)
            if not heights:
                return None
            idx = bisect_left(heights, height)
            if idx >= len(heights):
                return None
            t = self._node_final_times[member][idx]
            if t > latest:
                latest = t
        return latest

    def block_rows(self) -> list[BlockTraceRow]:
        """All proposed blocks in proposal order, with final-chain membership and finality times."""
        final_chain = self._final_chain()
        rules = self._rules
        rows: list[BlockTraceRow] = []
        for entry in self._records.values():
            on_final = entry.digest in final_chain
            final_all: float | None = None
            if on_final and entry.final_at is not None:
                members: Collection[ValidatorId]
                if self._committees is not None:
                    committee = self._committees.of_source(entry.digest)
                    members = committee.members if committee is not None else self._observed_nodes
                else:
                    members = self._observed_nodes
                final_all = self._final_all_at(entry.height, members)

            snap = snapshot_height(entry.estart, rules.minlen)
            rows.append(
                BlockTraceRow(
                    digest=entry.digest,
                    height=entry.height,
                    view=entry.view,
                    proposer=entry.proposer,
                    src=entry.src,
                    tgt=entry.tgt,
                    estart=entry.estart,
                    payload=entry.payload,
                    cum=entry.cum,
                    kind=_block_kind(entry.height, entry.estart, entry.src, entry.tgt, rules),
                    is_attempt=entry.src != entry.tgt,
                    above_snapshot=entry.height > snap,
                    proposed_at=entry.proposed_at,
                    certified_at=entry.certified_at,
                    final_at=entry.final_at,
                    final_view=entry.final_view,
                    final_all_at=final_all,
                    on_final_chain=on_final,
                )
            )
        return rows

    def handoff_rows(self) -> list[HandoffRow]:
        """One `HandoffRow` per outgoing epoch `e >= 0` with at least one snapshot proposed."""
        if self._rules.minlen == INFINITY:
            return []

        blocks = self.block_rows()
        by_src: dict[int, list[BlockTraceRow]] = {}
        for b in blocks:
            by_src.setdefault(b.src, []).append(b)

        rows: list[HandoffRow] = []
        for epoch in sorted(e for e in by_src if e >= 0):
            epoch_blocks = by_src[epoch]
            snapshots = [b for b in epoch_blocks if b.kind == "snapshot"]
            if not snapshots:
                continue

            next_blocks = by_src.get(epoch + 1, [])
            first_new = _select_first_new(next_blocks)
            attempts = [b for b in epoch_blocks if b.is_attempt]
            certified_attempt = _select_certified_attempt(attempts, first_new, self._tree)
            snapshot = _select_snapshot(snapshots, certified_attempt, self._tree)

            estart = snapshot.estart
            snap_h = int(snapshot_height(estart, self._rules.minlen))

            if certified_attempt is not None:
                surviving_stretch = sum(
                    1
                    for b in epoch_blocks
                    if b.on_final_chain and snap_h < b.height < certified_attempt.height
                )
            else:
                surviving_stretch = 0

            orphaned_stretch = sum(1 for b in epoch_blocks if b.height > snap_h and not b.on_final_chain)
            empty_final = sum(
                1 for b in epoch_blocks if b.on_final_chain and b.height > snap_h and b.payload == 0
            )
            handoff_payload = sum(
                b.payload for b in epoch_blocks if b.on_final_chain and b.height > snap_h
            )

            out_members: Collection[ValidatorId]
            in_members: Collection[ValidatorId]
            if self._gamma is not None and self._committees is not None:
                c_out = self._committees.of_source(snapshot.digest)
                c_in = self._gamma.committee(self._tree, snapshot.digest, epoch + 1)
                out_members = c_out.members if c_out is not None else self._observed_nodes
                in_members = c_in.members if c_in is not None else self._observed_nodes
            else:
                out_members = self._observed_nodes
                in_members = self._observed_nodes

            act_first, act_all = _first_and_all(self._activated.get(epoch + 1, {}), in_members)
            comp_first, comp_all = _first_and_all(self._completed.get(epoch, {}), out_members)

            rot_views = first_new.view - snapshot.view if first_new is not None else None
            rot_time = act_first - snapshot.proposed_at if act_first is not None else None

            rows.append(
                HandoffRow(
                    epoch=epoch,
                    estart=estart,
                    snapshot_height=snap_h,
                    snapshot_view=snapshot.view,
                    snapshot_proposed_at=snapshot.proposed_at,
                    snapshot_final_at=snapshot.final_at,
                    snapshot_final_view=snapshot.final_view,
                    attempts_proposed=len(attempts),
                    certified_attempt_view=certified_attempt.view if certified_attempt is not None else None,
                    certified_attempt_height=(
                        certified_attempt.height if certified_attempt is not None else None
                    ),
                    certified_attempt_final_at=(
                        certified_attempt.final_at if certified_attempt is not None else None
                    ),
                    certified_attempt_final_view=(
                        certified_attempt.final_view if certified_attempt is not None else None
                    ),
                    surviving_stretch_blocks=surviving_stretch,
                    orphaned_stretch_blocks=orphaned_stretch,
                    empty_final_blocks=empty_final,
                    handoff_finalised_payload=handoff_payload,
                    first_new_view=first_new.view if first_new is not None else None,
                    first_new_proposed_at=first_new.proposed_at if first_new is not None else None,
                    first_new_final_at=first_new.final_at if first_new is not None else None,
                    first_new_final_view=first_new.final_view if first_new is not None else None,
                    activation_first_at=act_first,
                    activation_all_at=act_all,
                    completion_first_at=comp_first,
                    completion_all_at=comp_all,
                    rotation_latency_views=rot_views,
                    rotation_latency_time=rot_time,
                )
            )
        return rows


def _select_first_new(next_blocks: Sequence[BlockTraceRow]) -> BlockTraceRow | None:
    firsts = [b for b in next_blocks if b.kind == "first"]
    if not firsts:
        return None
    for b in firsts:
        if b.on_final_chain:
            return b
    certified = [b for b in firsts if b.certified_at is not None]
    if certified:
        return min(certified, key=lambda b: b.view)
    return min(firsts, key=lambda b: b.view)


def _select_certified_attempt(
    attempts: Sequence[BlockTraceRow], first_new: BlockTraceRow | None, tree: Tree
) -> BlockTraceRow | None:
    for b in attempts:
        if b.on_final_chain:
            return b
    if first_new is not None:
        parent = tree.parent(first_new.digest)
        for b in attempts:
            if b.digest == parent and b.certified_at is not None:
                return b
    certified = [b for b in attempts if b.certified_at is not None]
    if certified:
        return min(certified, key=lambda b: b.view)
    return None


def _select_snapshot(
    snapshots: Sequence[BlockTraceRow], certified_attempt: BlockTraceRow | None, tree: Tree
) -> BlockTraceRow:
    for b in snapshots:
        if b.on_final_chain:
            return b
    if certified_attempt is not None:
        snap_h = snapshot_height(certified_attempt.estart, tree.rules.minlen)
        anc = tree.ancestor_at(certified_attempt.digest, snap_h)
        for b in snapshots:
            if b.digest == anc:
                return b
    certified = [b for b in snapshots if b.certified_at is not None]
    if certified:
        return max(certified, key=lambda b: b.view)
    return max(snapshots, key=lambda b: b.view)


# ---------------------------------------------------------------------------- post-hoc latency


def block_tx_latency_range(
    block: BlockTraceRow, rate: float
) -> tuple[int, float, float, float] | None:
    """Return `(payload, mean_lat, min_lat, max_lat)` for a finalised block with `payload > 0`.

    Matches `Workload` FIFO arrivals (`arrived(t) = floor(rate * t)`): transactions
    `k in [prev_cum + 1, block.cum]` are submitted at `k / rate` and finalised at
    `block.final_at`, giving latencies evenly spaced on
    `[final_at - block.cum / rate, final_at - (prev_cum + 1) / rate]`.
    """
    if block.final_at is None or block.payload <= 0 or not math.isfinite(rate) or rate <= 0.0:
        return None
    p = block.payload
    prev_cum = block.cum - p
    min_lat = block.final_at - block.cum / rate
    max_lat = block.final_at - (prev_cum + 1) / rate
    mean_lat = 0.5 * (min_lat + max_lat)
    return (p, mean_lat, min_lat, max_lat)


def compute_latency_stats(blocks: Sequence[BlockTraceRow], rate: float) -> LatencyStats | None:
    """Exact weighted mean and order-statistic quantiles over discrete per-block latencies.

    Does not allocate per-transaction objects: for each block with payload `p > 0` and minimum
    latency `low`, the number of transactions with latency `<= x` is
    `clamp(floor((x - low) * rate) + 1, 0, p)`. Binary search over `[global_min, global_max]`
    recovers exact order-statistic quantiles in O(B * 80).
    """
    if not math.isfinite(rate) or rate <= 0.0:
        return None

    # (payload, low_lat) for each finalised on-chain block with payload > 0
    intervals: list[tuple[int, float]] = []
    tx_count = 0
    weighted_sum = 0.0
    global_min = math.inf
    global_max = -math.inf

    for block in blocks:
        if not block.on_final_chain:
            continue
        rng = block_tx_latency_range(block, rate)
        if rng is None:
            continue
        p, mean_lat, low, high = rng
        intervals.append((p, low))
        tx_count += p
        weighted_sum += p * mean_lat
        if low < global_min:
            global_min = low
        if high > global_max:
            global_max = high

    if tx_count == 0:
        return None

    def count_le(x: float) -> int:
        total = 0
        for p, low in intervals:
            c = math.floor((x - low) * rate) + 1
            if c > 0:
                total += p if c >= p else c
        return total

    def quantile(pct: int) -> float:
        target = (tx_count * pct + 99) // 100
        if target <= 1:
            return global_min
        if target >= tx_count:
            return global_max
        lo, hi = global_min, global_max
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if count_le(mid) >= target:
                hi = mid
            else:
                lo = mid
            if hi - lo <= 1e-15 * max(1.0, abs(hi)):
                break
        return hi

    return LatencyStats(
        tx_count=tx_count,
        mean=weighted_sum / tx_count,
        p50=quantile(50),
        p95=quantile(95),
        p99=quantile(99),
        min=global_min,
        max=global_max,
    )


def boundary_profile_latency(
    blocks: Sequence[BlockTraceRow],
    handoffs: Sequence[HandoffRow],
    rate: float,
    *,
    window: int = 20,
) -> dict[int, LatencyStats]:
    """Group finalised blocks by view offset `block.view - handoff.snapshot_view` in
    `[-window, +window]` across completed handoffs and compute `LatencyStats` per offset."""
    if not math.isfinite(rate) or rate <= 0.0 or window < 0:
        return {}

    by_view: dict[int, list[BlockTraceRow]] = {}
    for b in blocks:
        if b.on_final_chain and b.final_at is not None:
            by_view.setdefault(b.view, []).append(b)

    grouped: dict[int, list[BlockTraceRow]] = {}
    for h in handoffs:
        if h.snapshot_view is None or h.first_new_final_at is None:
            continue
        snap_v = h.snapshot_view
        for offset in range(-window, window + 1):
            matches = by_view.get(snap_v + offset)
            if matches:
                grouped.setdefault(offset, []).extend(matches)

    profile: dict[int, LatencyStats] = {}
    for offset in range(-window, window + 1):
        bucket = grouped.get(offset)
        if not bucket:
            continue
        stats = compute_latency_stats(bucket, rate)
        if stats is not None:
            profile[offset] = stats
    return profile


# ---------------------------------------------------------------------------- persistence


def git_sha() -> str:
    """Short git SHA of the current checkout, or `'unknown'` if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read UTF-8 CSV rows, decompressing .gz files transparently."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@contextmanager
def _csv_output(path: Path) -> Iterator[IO[str]]:
    if path.suffix == ".gz":
        with path.open("wb") as raw:
            # Omit filename and timestamp so compressed artifacts are reproducible.
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, newline="", encoding="utf-8") as stream:
                    yield stream
    else:
        with path.open("w", newline="", encoding="utf-8") as stream:
            yield stream


def write_csv(path: Path, rows: Sequence[object]) -> None:
    """Write dataclasses or mappings as CSV; .gz paths use deterministic gzip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with _csv_output(path):
            pass
        return

    first = rows[0]
    if is_dataclass(first) and not isinstance(first, type):
        cols = [f.name for f in fields(first)]
        with _csv_output(path) as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for row in rows:
                writer.writerow(["" if (v := getattr(row, c)) is None else v for c in cols])
        return

    if isinstance(first, Mapping):
        cols = [str(k) for k in first.keys()]
        with _csv_output(path) as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            for row in rows:
                if not isinstance(row, Mapping):
                    raise TypeError("all rows must be mappings when the first row is a mapping")
                writer.writerow(["" if (v := row.get(c)) is None else v for c in cols])
        return

    raise TypeError(f"unsupported CSV row type: {type(first).__name__}")


def _json_default(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj, key=repr)
    raise TypeError(f"object of type {type(obj).__name__} is not JSON serializable")


def write_metadata(path: Path, metadata: Mapping[str, object]) -> None:
    """Write a metadata mapping to JSON with `indent=2`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(metadata), indent=2, sort_keys=True, default=_json_default) + "\n"
    path.write_text(payload, encoding="utf-8")
