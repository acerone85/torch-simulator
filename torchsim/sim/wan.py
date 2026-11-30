"""Region-matrix WAN delay model with deterministic CRN jitter (design §5).

The historical fixed matrix is retained for older experiments; its original
measurement snapshot is not recorded. The archive-backed factory reads a matrix
derived reproducibly from Zenodo record 11457020, including explicit aggregation
and conversion assumptions in data/cloudping_v1_matrix.json.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final
from pathlib import Path

from torchsim.sim.crn import u01
from torchsim.types import Message, ValidatorId

AWS_8_REGIONS: Final[tuple[str, ...]] = (
    "us-east-1",
    "us-west-2",
    "eu-west-1",
    "eu-central-1",
    "ap-northeast-1",
    "ap-southeast-1",
    "ap-south-1",
    "sa-east-1",
)


def _symmetric_rtt_table(
    regions: tuple[str, ...],
    upper: Mapping[tuple[str, str], float],
    *,
    intra_ms: float = 1.0,
) -> dict[tuple[str, str], float]:
    """Expand an upper-triangular RTT table into a full symmetric pair table."""
    table: dict[tuple[str, str], float] = {}
    for r in regions:
        table[r, r] = intra_ms
    for (a, b), rtt in upper.items():
        table[a, b] = rtt
        table[b, a] = rtt
    return table


# Historical fixed RTT model (milliseconds, symmetric); not the archive-derived matrix.
AWS_8_RTT_MS: Final[dict[tuple[str, str], float]] = _symmetric_rtt_table(
    AWS_8_REGIONS,
    {
        ("us-east-1", "us-west-2"): 62.0,
        ("us-east-1", "eu-west-1"): 70.0,
        ("us-east-1", "eu-central-1"): 88.0,
        ("us-east-1", "ap-northeast-1"): 152.0,
        ("us-east-1", "ap-southeast-1"): 224.0,
        ("us-east-1", "ap-south-1"): 184.0,
        ("us-east-1", "sa-east-1"): 114.0,
        ("us-west-2", "eu-west-1"): 130.0,
        ("us-west-2", "eu-central-1"): 144.0,
        ("us-west-2", "ap-northeast-1"): 98.0,
        ("us-west-2", "ap-southeast-1"): 166.0,
        ("us-west-2", "ap-south-1"): 216.0,
        ("us-west-2", "sa-east-1"): 176.0,
        ("eu-west-1", "eu-central-1"): 22.0,
        ("eu-west-1", "ap-northeast-1"): 208.0,
        ("eu-west-1", "ap-southeast-1"): 166.0,
        ("eu-west-1", "ap-south-1"): 122.0,
        ("eu-west-1", "sa-east-1"): 184.0,
        ("eu-central-1", "ap-northeast-1"): 218.0,
        ("eu-central-1", "ap-southeast-1"): 160.0,
        ("eu-central-1", "ap-south-1"): 114.0,
        ("eu-central-1", "sa-east-1"): 202.0,
        ("ap-northeast-1", "ap-southeast-1"): 72.0,
        ("ap-northeast-1", "ap-south-1"): 128.0,
        ("ap-northeast-1", "sa-east-1"): 266.0,
        ("ap-southeast-1", "ap-south-1"): 60.0,
        ("ap-southeast-1", "sa-east-1"): 340.0,
        ("ap-south-1", "sa-east-1"): 294.0,
    },
    intra_ms=1.0,
)


class RegionDelay:
    """One-way WAN delay from a symmetric region RTT matrix with per-link CRN jitter.

    Validator `vid` is mapped to `regions[vid % len(regions)]` so that two alternating pools
    of size n (with n a multiple of `len(regions)`) have identical geographic distributions.
    Conforms to `DelayModel`.
    """

    def __init__(
        self,
        regions: tuple[str, ...],
        rtt_ms: Mapping[tuple[str, str], float],
        seed: int = 0,
        jitter_frac: float = 0.1,
        unit_ms: float = 1000.0,
        pool_size: int | None = None,
    ) -> None:
        if not regions:
            raise ValueError("regions must be non-empty")
        if len(set(regions)) != len(regions):
            raise ValueError("regions must be distinct")
        if not (0.0 <= jitter_frac < 1.0):
            raise ValueError("jitter_frac must satisfy 0.0 <= jitter_frac < 1.0")
        if not (math.isfinite(unit_ms) and unit_ms > 0.0):
            raise ValueError("unit_ms must be finite and positive")

        checked: dict[tuple[str, str], float] = {}
        for a in regions:
            for b in regions:
                if (a, b) not in rtt_ms:
                    raise ValueError(f"missing RTT for pair ({a!r}, {b!r})")
                val = float(rtt_ms[a, b])
                if not (math.isfinite(val) and val > 0.0):
                    raise ValueError(f"RTT for ({a!r}, {b!r}) must be finite and positive, got {val}")
                checked[a, b] = val
        for a in regions:
            for b in regions:
                if checked[a, b] != checked[b, a]:
                    raise ValueError(
                        f"RTT table must be symmetric: ({a!r}, {b!r})={checked[a, b]} != "
                        f"({b!r}, {a!r})={checked[b, a]}"
                    )

        self.regions = regions
        self._rtt_ms = checked
        self.rtt_ms: Mapping[tuple[str, str], float] = MappingProxyType(checked)
        if pool_size is not None and pool_size <= 0:
            raise ValueError("pool_size must be positive")
        self.seed = seed
        self.jitter_frac = jitter_frac
        self.unit_ms = unit_ms
        self.pool_size = pool_size
        self._count: Counter[tuple[ValidatorId, ValidatorId]] = Counter()
        self._max_delay = max(0.5 * rtt / unit_ms for rtt in checked.values()) * (1.0 + jitter_frac)
        cross = [0.5 * checked[a, b] / unit_ms for a in regions for b in regions if a != b]
        self._median_delay = (
            statistics.median(cross) if cross else 0.5 * checked[regions[0], regions[0]] / unit_ms
        )

    def region_of(self, vid: ValidatorId) -> str:
        """The region assigned to validator `vid`. When `pool_size` is set, each pool maps
        its k-th validator to the same region so alternating pools share the same geography."""
        idx = vid % self.pool_size if self.pool_size is not None else vid
        return self.regions[idx % len(self.regions)]

    def base_delay(self, src: ValidatorId, dst: ValidatorId) -> float:
        """The jitter-free one-way delay from `src` to `dst` in simulation time units."""
        return 0.5 * self._rtt_ms[self.region_of(src), self.region_of(dst)] / self.unit_ms

    @property
    def max_delay(self) -> float:
        """Exact theoretical upper bound on any sampled one-way delay."""
        return self._max_delay

    @property
    def median_delay(self) -> float:
        """Median cross-region base one-way delay."""
        return self._median_delay

    def sample(self, src: ValidatorId, dst: ValidatorId, msg: Message) -> float:
        """Sample a deterministic jittered one-way delay from `src` to `dst`."""
        self._count[src, dst] += 1
        base = 0.5 * self._rtt_ms[self.region_of(src), self.region_of(dst)] / self.unit_ms
        u = u01(self.seed, "wan", src, dst, self._count[src, dst])
        return base * (1.0 - self.jitter_frac + 2.0 * self.jitter_frac * u)


def aws_8region_delay(
    seed: int = 0,
    *,
    jitter_frac: float = 0.1,
    unit_ms: float = 1000.0,
    pool_size: int | None = None,
) -> RegionDelay:
    """Build a `RegionDelay` calibrated to the 8-region AWS CloudPing RTT matrix."""
    return RegionDelay(
        AWS_8_REGIONS,
        AWS_8_RTT_MS,
        seed=seed,
        jitter_frac=jitter_frac,
        unit_ms=unit_ms,
        pool_size=pool_size,
    )


CLOUDPING_MATRIX_PATH: Final = Path(__file__).resolve().parents[2] / "data/cloudping_v1_matrix.json"

def archived_cloudping_delay(seed: int = 0, *, jitter_frac: float = 0.1,
                             unit_ms: float = 1000.0, pool_size: int | None = None) -> RegionDelay:
    """Eight-region delay derived from the pinned Zenodo archive; see JSON provenance."""
    import json
    data = json.loads(CLOUDPING_MATRIX_PATH.read_text())
    regions = tuple(data['regions'])
    matrix = {(a,b): float(data['rtt_model_ms'][a][b]) for a in regions for b in regions}
    return RegionDelay(regions, matrix, seed=seed, jitter_frac=jitter_frac,
                       unit_ms=unit_ms, pool_size=pool_size)
