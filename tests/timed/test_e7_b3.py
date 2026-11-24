"""Timed and unit tests for Experiment E7: lookahead-gated fixed-boundary baseline B3(W)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest

from torchsim.chain import GENESIS
from torchsim.gamma import Committee, TableGamma
from torchsim.rules import Rules
from torchsim.sim.b3 import (
    B3Tree,
    b3_node,
    b3_rules,
    b3_snapshot_height,
    run_b3_burst,
)
from torchsim.sim.engine import Engine
from torchsim.sim.network import ConstantDelay, Network
from torchsim.sim.observer import Invariants, Watchdog
from torchsim.sim.traces import TraceCollector
from torchsim.sim.workload import Workload
from torchsim.sync import IntentSynchroniser


def test_b3_parameter_validation() -> None:
    """B3(W) enforces W >= 0, minlen >= W + 3, and snapshot_offset == -W."""
    with pytest.raises(ValueError):
        b3_rules(minlen=10, lookahead=-1)
    with pytest.raises(ValueError):
        b3_rules(minlen=10, lookahead=8)  # requires minlen >= 11
    with pytest.raises(ValueError):
        B3Tree(GENESIS, Rules(minlen=20, snapshot_offset=0), lookahead=2)


@pytest.mark.parametrize("lookahead", [1, 2, 5, 10])
def test_b3_happy_path_zero_empty_and_exact_exposure(lookahead: int) -> None:
    """On the happy path (D=0), B3(W) produces 0 empty blocks and has exposure = W + 2 views."""
    res = run_b3_burst(
        protocol="b3",
        lookahead=lookahead,
        n=4,
        minlen=20,
        seed=0,
        duration_s=0.0,
        burst_offset=None,
        delay_mode="aws8",
    )
    assert res.empty_stall_blocks == 0
    assert res.handoff_payload_blocks == 1
    assert res.handoff_payload_tx == 100
    assert res.exposure_window_views == lookahead + 2
    assert res.derivation_snapshot_height == int(b3_snapshot_height(20, 20, lookahead))


def test_torch_and_b1_happy_path_exposure() -> None:
    """Torch and B1 both have 2-view exposure; Torch has 0 empty blocks while B1 has 1."""
    r_torch = run_b3_burst(
        protocol="torch", lookahead=0, n=4, minlen=20, seed=0, duration_s=0.0, delay_mode="aws8"
    )
    r_b1 = run_b3_burst(
        protocol="b1", lookahead=0, n=4, minlen=20, seed=0, duration_s=0.0, delay_mode="aws8"
    )
    assert r_torch.exposure_window_views == 2
    assert r_b1.exposure_window_views == 2
    assert r_torch.empty_stall_blocks == 0
    assert r_torch.handoff_payload_blocks == 1
    assert r_b1.empty_stall_blocks == 1
    assert r_b1.handoff_payload_blocks == 0


def test_b3_derives_committee_from_lookahead_snapshot() -> None:
    """TableGamma verifies that B3(W) reads C_1 strictly from height estart + L - 2 - W."""
    c0 = Committee((0, 1, 2, 3))
    c1_expected = Committee((4, 5, 6, 7))
    # Epoch 0: estart=0, L=10, W=3 -> snap_3 = 0 + 10 - 2 - 3 = 5 (view 5 on happy path).
    # Only view 5 is mapped in TableGamma; any attempt to read height 8 (view 8) would KeyError.
    gamma = TableGamma(fixed={0: c0}, table={(1, 5): c1_expected})
    rules = b3_rules(minlen=10, lookahead=3)
    workload = Workload(rate=float("inf"), capacity=100)
    nodes = [
        b3_node(me, GENESIS, rules, gamma, lookahead=3, payload=workload.payload)
        for me in (*c0.members, *c1_expected.members)
    ]
    invariants = Invariants(GENESIS, rules)
    invariants.attach(nodes)
    watchdog = Watchdog(GENESIS, rules, max_views=60, gst=0.0, max_silence=20.0)
    collector = TraceCollector(GENESIS, rules, gamma=gamma)
    network = Network(ConstantDelay(0.1))
    processes = [
        IntentSynchroniser(node, node, tau=0.6, slow=1.8, beta=2.0, cap=20.0) for node in nodes
    ]
    engine = Engine(processes, network, None, (collector, invariants, watchdog))
    engine.run_until(
        lambda: any(h.epoch == 0 and h.first_new_final_at is not None for h in collector.handoff_rows()),
        limit=20.0,
    )
    watchdog.check_end(engine.now)

    handoff = next(h for h in collector.handoff_rows() if h.epoch == 0)
    assert handoff.first_new_final_at is not None
    assert handoff.empty_final_blocks == 0
    for node in nodes:
        assert node.router.committee(1) == c1_expected


def test_b3_stalls_when_burst_blocks_snapshot_finality_while_torch_never_stalls() -> None:
    """Under a finality-lag burst blocking snap_W finality, B3(W) stalls on empty blocks while Torch stays at 0."""
    # Burst at snap_2 (offset=16) for D=15s: B3(2) stalls, Torch carries full payload, B3(5) already finalised snap_5.
    r_torch_16 = run_b3_burst(
        protocol="torch", lookahead=0, n=4, minlen=20, seed=0, duration_s=15.0, burst_offset=16
    )
    r_b3_2_16 = run_b3_burst(
        protocol="b3", lookahead=2, n=4, minlen=20, seed=0, duration_s=15.0, burst_offset=16
    )
    r_b3_5_16 = run_b3_burst(
        protocol="b3", lookahead=5, n=4, minlen=20, seed=0, duration_s=15.0, burst_offset=16
    )
    assert r_torch_16.empty_stall_blocks == 0
    assert r_torch_16.handoff_payload_blocks >= 3
    assert r_b3_2_16.empty_stall_blocks >= 3
    assert r_b3_5_16.empty_stall_blocks == 0

    # Deeper burst at snap_10 (offset=8) for D=30s: even B3(10) stalls, while Torch still has 0 empty blocks.
    r_torch_8 = run_b3_burst(
        protocol="torch", lookahead=0, n=4, minlen=20, seed=0, duration_s=30.0, burst_offset=8
    )
    r_b3_10_8 = run_b3_burst(
        protocol="b3", lookahead=10, n=4, minlen=20, seed=0, duration_s=30.0, burst_offset=8
    )
    assert r_torch_8.empty_stall_blocks == 0
    assert r_torch_8.handoff_payload_blocks >= 2
    assert r_b3_10_8.empty_stall_blocks >= 2


def test_e7_pipeline_and_figure_generation(tmp_path: Path) -> None:
    """End-to-end E7 CLI run produces valid CSVs, metadata, and LNCS-clean pgfplots figure."""
    sim_root = Path(__file__).resolve().parents[2]
    script = sim_root / "experiments" / "run_e7_b3.py"
    out_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--out",
            str(out_dir),
            "--fig-out",
            str(fig_dir),
            "--seeds",
            "1",
            "--durations",
            "0,5,30",
            "--offsets",
            "8,12,16,18",
        ],
        cwd=str(sim_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Pareto Summary" in proc.stdout

    for fname in ("runs.csv", "summary.csv", "pareto.csv", "metadata.json"):
        assert (out_dir / fname).is_file()
    fig_csv = fig_dir / "fig_e7_lookahead.csv"
    fig_tex = fig_dir / "fig_e7_lookahead.tex"
    assert fig_csv.is_file()
    assert fig_tex.is_file()

    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["experiment"] == "e7_lookahead"
    assert meta["total_runs"] == (3 + 4 + 4) * 5

    with (out_dir / "pareto.csv").open("r", encoding="utf-8", newline="") as fh:
        pareto_rows = {r["protocol"]: r for r in csv.DictReader(fh)}
    assert len(pareto_rows) == 5
    assert float(pareto_rows["torch"]["exposure_views_happy"]) == 2.0
    assert float(pareto_rows["torch"]["d15_worst_empty_blocks"]) == 0.0
    assert float(pareto_rows["torch"]["d30_worst_empty_blocks"]) == 0.0
    assert float(pareto_rows["b1"]["exposure_views_happy"]) == 2.0
    assert float(pareto_rows["b1"]["d15_worst_empty_blocks"]) > 0.0
    assert float(pareto_rows["b3(2)"]["exposure_views_happy"]) == 4.0
    assert float(pareto_rows["b3(5)"]["exposure_views_happy"]) == 7.0
    assert float(pareto_rows["b3(10)"]["exposure_views_happy"]) == 12.0
    assert float(pareto_rows["b3(10)"]["d30_worst_empty_blocks"]) > 0.0

    # Verify figure CSV parses cleanly, has expected columns, and contains no literal NaN.
    assert "nan" not in fig_csv.read_text(encoding="utf-8").lower()
    with fig_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 4
    assert "duration_s" in rows[0]
    assert "fb_exposure_views" in rows[0]
    assert "torch_empty_med" in rows[0]

    # Verify LNCS pgfplots hygiene in generated .tex.
    tex = fig_tex.read_text(encoding="utf-8")
    assert "\\usepackage{pgfplots}" in tex
    assert "\\usepgfplotslibrary{groupplots}" in tex
    assert "/pgf/number format/fixed" in tex
    assert "horizontal sep=1.45cm" in tex
    assert "figures/fig_e7_lookahead.csv" in tex
    assert "\\label{fig:e7-lookahead}" in tex
