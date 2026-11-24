"""Tests for the region-matrix WAN delay model (`torchsim.sim.wan`)."""

from __future__ import annotations

import math
import statistics
from collections import Counter

import pytest

from torchsim.sim.network import DelayModel, Network
from torchsim.sim.wan import AWS_8_REGIONS, AWS_8_RTT_MS, RegionDelay, aws_8region_delay
from torchsim.types import Intent, Vote

DUMMY_MSG = Vote(view=1, digest=42, sender=0)


def test_aws_8region_table_is_complete_positive_and_symmetric() -> None:
    assert len(AWS_8_REGIONS) == 8
    assert len(set(AWS_8_REGIONS)) == 8
    assert len(AWS_8_RTT_MS) == 64

    for a in AWS_8_REGIONS:
        assert AWS_8_RTT_MS[a, a] == 1.0
        for b in AWS_8_REGIONS:
            rtt = AWS_8_RTT_MS[a, b]
            assert math.isfinite(rtt) and rtt > 0.0
            assert rtt == AWS_8_RTT_MS[b, a]
            if a != b:
                assert rtt > AWS_8_RTT_MS[a, a]

    # Sanity-check relative geography (EU-EU < US-EU < SA-AP-SE).
    assert AWS_8_RTT_MS["eu-west-1", "eu-central-1"] < AWS_8_RTT_MS["us-east-1", "eu-west-1"]
    assert AWS_8_RTT_MS["us-east-1", "eu-west-1"] < AWS_8_RTT_MS["sa-east-1", "ap-southeast-1"]


def test_region_delay_conforms_to_delay_model_and_network() -> None:
    delay: DelayModel = aws_8region_delay(seed=7)
    net = Network(delay)
    d = net.send(0, 1, DUMMY_MSG)
    assert d > 0.0
    assert net.sent["Vote"] == 1


def test_determinism_under_same_seed_and_distinct_seeds_differ() -> None:
    a = aws_8region_delay(seed=123, jitter_frac=0.1)
    b = aws_8region_delay(seed=123, jitter_frac=0.1)
    c = aws_8region_delay(seed=456, jitter_frac=0.1)

    seq_a = [a.sample(src, dst, DUMMY_MSG) for src in range(8) for dst in range(8)]
    seq_b = [b.sample(src, dst, DUMMY_MSG) for src in range(8) for dst in range(8)]
    seq_c = [c.sample(src, dst, DUMMY_MSG) for src in range(8) for dst in range(8)]

    assert seq_a == seq_b
    assert seq_a != seq_c


def test_crn_link_independence() -> None:
    # Sampling arbitrary extra traffic on other links must not change draws on link (2, 5).
    clean = aws_8region_delay(seed=99, jitter_frac=0.15)
    busy = aws_8region_delay(seed=99, jitter_frac=0.15)

    for _ in range(25):
        busy.sample(0, 1, DUMMY_MSG)
        busy.sample(5, 2, Intent(epoch=0, view=3, sender=5))  # reverse direction is independent too

    clean_draws = [clean.sample(2, 5, DUMMY_MSG) for _ in range(10)]
    busy_draws = [busy.sample(2, 5, DUMMY_MSG) for _ in range(10)]
    assert clean_draws == busy_draws


def test_bounds_and_zero_jitter_and_units() -> None:
    delay_s = aws_8region_delay(seed=5, jitter_frac=0.1, unit_ms=1000.0)
    delay_ms = aws_8region_delay(seed=5, jitter_frac=0.1, unit_ms=1.0)

    expected_max_s = max(0.5 * rtt / 1000.0 for rtt in AWS_8_RTT_MS.values()) * 1.1
    assert delay_s.max_delay == pytest.approx(expected_max_s)
    assert delay_ms.max_delay == pytest.approx(expected_max_s * 1000.0)

    cross_one_way_s = [
        0.5 * AWS_8_RTT_MS[a, b] / 1000.0
        for a in AWS_8_REGIONS
        for b in AWS_8_REGIONS
        if a != b
    ]
    assert delay_s.median_delay == pytest.approx(statistics.median(cross_one_way_s))
    assert delay_ms.median_delay == pytest.approx(statistics.median(cross_one_way_s) * 1000.0)

    for src in range(16):
        for dst in range(16):
            base = delay_s.base_delay(src, dst)
            for _ in range(5):
                s = delay_s.sample(src, dst, DUMMY_MSG)
                assert 0.0 < s <= delay_s.max_delay
                assert base * 0.9 <= s <= base * 1.1

    no_jitter = aws_8region_delay(seed=5, jitter_frac=0.0, unit_ms=1000.0)
    for src in range(8):
        for dst in range(8):
            assert no_jitter.sample(src, dst, DUMMY_MSG) == pytest.approx(
                0.5 * AWS_8_RTT_MS[AWS_8_REGIONS[src], AWS_8_REGIONS[dst]] / 1000.0
            )


@pytest.mark.parametrize("n", [8, 16, 64, 256])
def test_equal_regional_distribution_across_two_alternating_pools(n: int) -> None:
    delay = aws_8region_delay(seed=0)
    pool_a = range(0, n)
    pool_b = range(n, 2 * n)

    hist_a = Counter(delay.region_of(vid) for vid in pool_a)
    hist_b = Counter(delay.region_of(vid) for vid in pool_b)

    assert hist_a == hist_b
    assert set(hist_a) == set(AWS_8_REGIONS)
    assert all(count == n // len(AWS_8_REGIONS) for count in hist_a.values())


def test_validation_rejects_bad_inputs() -> None:
    two = ("a", "b")
    good: dict[tuple[str, str], float] = {
        ("a", "a"): 1.0,
        ("b", "b"): 1.0,
        ("a", "b"): 40.0,
        ("b", "a"): 40.0,
    }

    with pytest.raises(ValueError, match="non-empty"):
        RegionDelay((), {})

    with pytest.raises(ValueError, match="distinct"):
        RegionDelay(("a", "a"), {("a", "a"): 1.0})

    with pytest.raises(ValueError, match="jitter_frac"):
        RegionDelay(two, good, jitter_frac=-0.01)

    with pytest.raises(ValueError, match="jitter_frac"):
        RegionDelay(two, good, jitter_frac=1.0)

    with pytest.raises(ValueError, match="unit_ms"):
        RegionDelay(two, good, unit_ms=0.0)

    missing = {k: v for k, v in good.items() if k != ("b", "a")}
    with pytest.raises(ValueError, match="missing RTT"):
        RegionDelay(two, missing)

    asymmetric = dict(good)
    asymmetric["a", "b"] = 50.0
    with pytest.raises(ValueError, match="symmetric"):
        RegionDelay(two, asymmetric)

    non_pos = dict(good)
    non_pos["a", "a"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        RegionDelay(two, non_pos)

    # Single-region edge case works cleanly for max_delay and median_delay.
    single = RegionDelay(("solo",), {("solo", "solo"): 2.0}, jitter_frac=0.0, unit_ms=1.0)
    assert single.max_delay == pytest.approx(1.0)
    assert single.median_delay == pytest.approx(1.0)
    assert single.sample(0, 1, DUMMY_MSG) == pytest.approx(1.0)
