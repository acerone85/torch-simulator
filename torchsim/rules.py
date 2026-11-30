"""The protocol parameters. Every rule function reads them from one `Rules` value."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

# A minimum epoch length no chain reaches: no block is ever a transition attempt.
INFINITY: Final = math.inf


@dataclass(frozen=True, slots=True)
class Rules:
    """Protocol parameters and ablation switches. Defaults match Torch as specified.

    - `minlen`: minimum epoch length M (>= 3, or INFINITY for static FHS).
    - `payload_above_snapshot`: false in the B1 payload-suppression ablation.
    - `boundary_fanout`: false in single-collector variant T-1c (ablation (g)).
    - `snapshot_offset`: shifts committee-derivation snapshot height (ablation (a): +1).
    - `epoch_locking`: false lifts epoch locking from SafeProposal (ablation (b)).
    - `truncation`: false lifts finality truncation from TryFinalise (ablation (d)).
    - `stop_offset`: relative height in epoch e + 1 that triggers completion (default 1;
      ablation (e): 0 stops on the first block).
    - `view_only_qc_order`: true replaces (src, view) QC ordering with view-only (ablation (f)).
    """

    minlen: float
    payload_above_snapshot: bool = True
    boundary_fanout: bool = True
    snapshot_offset: int = 0
    epoch_locking: bool = True
    truncation: bool = True
    stop_offset: int = 1
    view_only_qc_order: bool = False
    handoff: Literal["torch", "finality-gated"] = "torch"
    payload_interval: float = 0.0  # Minimum parent-payload spacing, in simulated seconds.

    def __post_init__(self) -> None:
        if not math.isfinite(self.payload_interval) or self.payload_interval < 0:
            raise ValueError("payload interval must be finite and nonnegative")
        if self.minlen < 3:
            raise ValueError("the paper requires M >= 3")
        if self.minlen != INFINITY and self.minlen != int(self.minlen):
            raise ValueError("M is an integer, or INFINITY")
