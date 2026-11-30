"""Statistical aggregation and analytic reference formulas for timed experiments.

Provides deterministic bootstrap confidence intervals for medians (using only the Python
standard library) together with the closed-form happy-path handoff and committee-overhead
reference formulas used to cross-check simulator measurements.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Summary:
    """Distribution summary with a deterministic bootstrap confidence interval for the median."""

    n: int
    median: float
    ci_low: float
    ci_high: float
    mean: float
    p5: float
    p95: float


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linearly interpolated percentile for `q` in [0, 1] over an already-sorted sequence."""
    if not sorted_vals:
        raise ValueError("cannot compute percentile of an empty sequence")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"quantile q must be in [0, 1], got {q}")
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def _median_sorted(sorted_vals: Sequence[float]) -> float:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def median_ci(
    values: Sequence[float],
    *,
    seed: int = 0,
    resamples: int = 2000,
    alpha: float = 0.05,
) -> Summary:
    """Compute summary statistics and a deterministic percentile-bootstrap CI for the median.

    Uses `random.Random(seed)` so repeated calls produce identical bounds. When `values` has
    length 1 or all entries are identical, `ci_low == ci_high == median`.
    """
    if not values:
        raise ValueError("cannot summarise an empty sequence")
    if resamples < 1:
        raise ValueError(f"resamples must be >= 1, got {resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    med = _median_sorted(sorted_vals)

    if n == 1 or sorted_vals[0] == sorted_vals[-1]:
        return Summary(
            n=n,
            median=med,
            ci_low=med,
            ci_high=med,
            mean=med,
            p5=med,
            p95=med,
        )

    mean_val = math.fsum(sorted_vals) / n
    p5 = percentile(sorted_vals, 0.05)
    p95 = percentile(sorted_vals, 0.95)

    rng = random.Random(seed)
    boot_medians = [_median_sorted(sorted(rng.choices(sorted_vals, k=n))) for _ in range(resamples)]
    boot_medians.sort()
    ci_low = percentile(boot_medians, alpha / 2.0)
    ci_high = percentile(boot_medians, 1.0 - alpha / 2.0)

    return Summary(
        n=n,
        median=med,
        ci_low=ci_low,
        ci_high=ci_high,
        mean=mean_val,
        p5=p5,
        p95=p95,
    )


@dataclass(frozen=True, slots=True)
class AnalyticHandoff:
    """Closed-form happy-path handoff metrics under pipelined Fast-HotStuff commit rules."""

    protocol: str
    empty_blocks_per_handoff: float
    payload_blocks_above_snapshot: float
    attempt_finality_delay_views: int
    stretch_finality_delay_views: int
    extra_rounds: int


def analytic_happy_path() -> dict[str, AnalyticHandoff]:
    """Analytic happy-path expectations for static FHS (b0), B1 payload-suppression ablation (b1), and Torch."""
    return {
        "b0": AnalyticHandoff(
            protocol="b0",
            empty_blocks_per_handoff=0.0,
            payload_blocks_above_snapshot=1.0,
            attempt_finality_delay_views=2,
            stretch_finality_delay_views=2,
            extra_rounds=0,
        ),
        "b1": AnalyticHandoff(
            protocol="b1",
            empty_blocks_per_handoff=1.0,
            payload_blocks_above_snapshot=0.0,
            attempt_finality_delay_views=3,
            stretch_finality_delay_views=4,
            extra_rounds=0,
        ),
        "torch": AnalyticHandoff(
            protocol="torch",
            empty_blocks_per_handoff=0.0,
            payload_blocks_above_snapshot=1.0,
            attempt_finality_delay_views=3,
            stretch_finality_delay_views=4,
            extra_rounds=0,
        ),
    }


@dataclass(frozen=True, slots=True)
class AnalyticOverhead:
    """Closed-form happy-path committee message counts for committee size `n` and epoch length `minlen`."""

    n: int
    minlen: int
    ordinary_committee_msgs: int
    attempt_extra_votes: int
    attempt_total_votes: int
    peak_inbound_ordinary: int
    peak_inbound_attempt: int
    amortised_extra_votes_per_view: float


def analytic_overhead(n: int, minlen: int) -> AnalyticOverhead:
    """Closed-form committee communication overhead on the happy path.

    In an ordinary view, the leader sends `Propose` to all `n` committee members and each of
    the `n` members sends a `Vote` to the next leader (`2 * n` committee messages; peak inbound
    at the next leader is `n` votes plus `1` proposal = `n + 1`).

    In a transition-attempt view, boundary fanout sends each of the `n` votes to all `n`
    members of the incoming committee (`n * n` vote transmissions, `n * (n - 1)` extra over an
    ordinary view; peak inbound votes per incoming member is `n`). Amortised across an epoch of
    `minlen` views, the extra fanout is `n * (n - 1) / minlen` votes per view.
    """
    if n < 1:
        raise ValueError(f"committee size n must be >= 1, got {n}")
    if minlen < 1:
        raise ValueError(f"epoch length minlen must be >= 1, got {minlen}")

    ordinary_committee_msgs = 2 * n
    attempt_total_votes = n * n
    attempt_extra_votes = n * (n - 1)
    peak_inbound_ordinary = n + 1
    peak_inbound_attempt = n
    amortised_extra_votes_per_view = attempt_extra_votes / minlen

    return AnalyticOverhead(
        n=n,
        minlen=minlen,
        ordinary_committee_msgs=ordinary_committee_msgs,
        attempt_extra_votes=attempt_extra_votes,
        attempt_total_votes=attempt_total_votes,
        peak_inbound_ordinary=peak_inbound_ordinary,
        peak_inbound_attempt=peak_inbound_attempt,
        amortised_extra_votes_per_view=amortised_extra_votes_per_view,
    )
