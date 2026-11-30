# Healthy finality at longer epoch lengths

Run from the repository root:

```sh
uv run --frozen python experiments/run_matched_handoff.py --config experiments/healthy_finality_100.toml --out results/healthy_finality_100
uv run --frozen python experiments/run_matched_handoff.py --config experiments/healthy_finality_1000.toml --out results/healthy_finality_1000
```

Each epoch length uses 144 runs: three protocols, four payload intervals, four reference loads and three seeds. Communication is healthy (zero imposed loss). The original matched-handoff static-FHS calibration is reused, so rates are identical to the epoch-20 comparison. Each cell reports the median across seeds of the per-run percentile, in milliseconds. Static FHS is called `b0` internally.

Transactions start immediately after the first collected epoch-1 boundary/snapshot QC (or the corresponding virtual height in static FHS). The initial queue is empty. The same 30-second transaction-submission window is used in every run, with background traffic continuing until the cohort finalises. Every selected transaction must be accounted for.

This measures boundary-anchored cohorts, not latency averaged over entire epochs. At epoch length 1000 the submission window covers one anchored handoff and no subsequent handoffs; smaller epochs can include additional rotations. Epoch length also changes the fixed leader phase at the anchor. These runs do not isolate a single cause for small differences.

At epoch length 100, 200 ms pacing and 100% reference load, Torch has lower p95 and p99 latency than Finality-gated. At epoch length 1000 that advantage is absent. At 500 and 1000 ms pacing, Finality-gated has lower p95 and p99 in the 50% and 100% load cells.

## Minimum epoch length 100

| Pacing (ms) | Load (%) | Torch p50/p95/p99 (ms) | Finality-gated p50/p95/p99 (ms) | Static FHS p50/p95/p99 (ms) |
|---:|---:|---:|---:|---:|
| 0 | 10 | 428 / 540 / 572 | 427 / 542 / 582 | 428 / 538 / 569 |
| 0 | 30 | 428 / 540 / 571 | 427 / 543 / 579 | 428 / 538 / 568 |
| 0 | 50 | 428 / 540 / 571 | 428 / 543 / 580 | 428 / 538 / 568 |
| 0 | 100 | 485 / 580 / 612 | 583 / 796 / 833 | 498 / 589 / 617 |
| 200 | 10 | 474 / 576 / 604 | 473 / 577 / 608 | 473 / 573 / 595 |
| 200 | 30 | 473 / 576 / 603 | 473 / 577 / 607 | 473 / 573 / 593 |
| 200 | 50 | 473 / 576 / 602 | 473 / 577 / 608 | 473 / 574 / 593 |
| 200 | 100 | 482 / 586 / 616 | 623 / 861 / 897 | 487 / 588 / 609 |
| 500 | 10 | 911 / 1148 / 1186 | 918 / 1151 / 1183 | 908 / 1138 / 1172 |
| 500 | 30 | 930 / 1163 / 1207 | 921 / 1151 / 1184 | 926 / 1154 / 1189 |
| 500 | 50 | 924 / 1155 / 1204 | 921 / 1151 / 1185 | 920 / 1149 / 1183 |
| 500 | 100 | 925 / 1155 / 1204 | 920 / 1150 / 1183 | 923 / 1151 / 1185 |
| 1000 | 10 | 1654 / 2106 / 2554 | 1678 / 2152 / 2174 | 1626 / 2085 / 2110 |
| 1000 | 30 | 1684 / 2148 / 2621 | 1660 / 2110 / 2160 | 1672 / 2116 / 2169 |
| 1000 | 50 | 1687 / 2152 / 2634 | 1672 / 2124 / 2175 | 1676 / 2123 / 2175 |
| 1000 | 100 | 1684 / 2149 / 2644 | 1674 / 2125 / 2178 | 1671 / 2120 / 2169 |

## Minimum epoch length 1000

| Pacing (ms) | Load (%) | Torch p50/p95/p99 (ms) | Finality-gated p50/p95/p99 (ms) | Static FHS p50/p95/p99 (ms) |
|---:|---:|---:|---:|---:|
| 0 | 10 | 427 / 538 / 566 | 428 / 539 / 567 | 428 / 537 / 566 |
| 0 | 30 | 427 / 539 / 567 | 428 / 539 / 567 | 428 / 537 / 565 |
| 0 | 50 | 428 / 538 / 567 | 428 / 538 / 568 | 428 / 537 / 566 |
| 0 | 100 | 500 / 596 / 625 | 495 / 588 / 615 | 482 / 574 / 602 |
| 200 | 10 | 473 / 573 / 593 | 473 / 574 / 593 | 472 / 573 / 593 |
| 200 | 30 | 472 / 573 / 592 | 473 / 574 / 593 | 472 / 573 / 593 |
| 200 | 50 | 473 / 573 / 592 | 473 / 573 / 593 | 472 / 573 / 593 |
| 200 | 100 | 488 / 589 / 611 | 485 / 585 / 606 | 484 / 586 / 609 |
| 500 | 10 | 909 / 1144 / 1182 | 934 / 1168 / 1191 | 904 / 1131 / 1161 |
| 500 | 30 | 927 / 1160 / 1208 | 919 / 1151 / 1184 | 922 / 1150 / 1183 |
| 500 | 50 | 925 / 1156 / 1204 | 918 / 1147 / 1181 | 921 / 1148 / 1183 |
| 500 | 100 | 924 / 1155 / 1202 | 921 / 1151 / 1183 | 921 / 1149 / 1181 |
| 1000 | 10 | 1642 / 2099 / 2549 | 1625 / 2083 / 2105 | 1623 / 2076 / 2105 |
| 1000 | 30 | 1673 / 2138 / 2615 | 1657 / 2109 / 2156 | 1664 / 2109 / 2162 |
| 1000 | 50 | 1684 / 2148 / 2629 | 1668 / 2115 / 2168 | 1672 / 2116 / 2170 |
| 1000 | 100 | 1688 / 2152 / 2639 | 1670 / 2122 / 2173 | 1672 / 2121 / 2172 |
