"""TOML sweep configuration loader and validator for M4 experiments."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from torchsim.sim.faults import Form

type LoadMode = Literal["light", "saturated"]
type DelayMode = Literal["constant", "jitter", "aws8"]

VALID_PROTOCOLS: Final[frozenset[str]] = frozenset({"b0", "b1", "torch"})
VALID_FAILURES: Final[frozenset[Form]] = frozenset({"withhold", "mute"})
VALID_LOADS: Final[frozenset[LoadMode]] = frozenset({"light", "saturated"})
VALID_DELAY_MODES: Final[frozenset[DelayMode]] = frozenset({"constant", "jitter", "aws8"})

_KNOWN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "name",
        "description",
        "protocols",
        "n_values",
        "minlen_values",
        "p_values",
        "failures",
        "loads",
        "delay_mode",
        "jitter_frac",
        "tau_factor",
        "capacity",
        "light_fraction",
        "seeds",
        "warmup_handoffs",
        "measured_handoffs",
        "max_views_per_handoff",
        "window",
        "handoff_budget_views",
    }
)


@dataclass(frozen=True, slots=True)
class SweepSpec:
    """Typed specification of an experiment parameter sweep."""

    name: str
    description: str
    protocols: tuple[str, ...]
    n_values: tuple[int, ...]
    minlen_values: tuple[int, ...]
    p_values: tuple[float, ...]
    failures: tuple[Form, ...]
    loads: tuple[LoadMode, ...]
    delay_mode: DelayMode
    seeds: int
    warmup_handoffs: int
    measured_handoffs: int
    jitter_frac: float = 0.1
    tau_factor: float = 8.0
    capacity: int = 100
    light_fraction: float = 0.3
    max_views_per_handoff: int = 200
    window: int = 20
    handoff_budget_views: int | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("sweep name must be non-empty")
        if not self.protocols:
            raise ValueError("protocols must be non-empty")
        for proto in self.protocols:
            if proto not in VALID_PROTOCOLS:
                raise ValueError(f"invalid protocol {proto!r}; expected one of {sorted(VALID_PROTOCOLS)}")

        if not self.n_values:
            raise ValueError("n_values must be non-empty")
        for n in self.n_values:
            if n < 4 or n % 3 != 1:
                raise ValueError(f"committee size n must satisfy n = 3f + 1 >= 4, got {n}")

        if not self.minlen_values:
            raise ValueError("minlen_values must be non-empty")
        for minlen in self.minlen_values:
            if minlen < 3:
                raise ValueError(f"minlen must be >= 3, got {minlen}")

        if not self.p_values:
            raise ValueError("p_values must be non-empty")
        for p in self.p_values:
            if not (0.0 <= p < 1.0):
                raise ValueError(f"failure probability p must be in [0, 1), got {p}")

        if not self.failures:
            raise ValueError("failures must be non-empty")
        for failure in self.failures:
            if failure not in VALID_FAILURES:
                raise ValueError(f"invalid failure form {failure!r}; expected one of {sorted(VALID_FAILURES)}")

        if not self.loads:
            raise ValueError("loads must be non-empty")
        for load in self.loads:
            if load not in VALID_LOADS:
                raise ValueError(f"invalid load mode {load!r}; expected one of {sorted(VALID_LOADS)}")

        if self.delay_mode not in VALID_DELAY_MODES:
            raise ValueError(f"invalid delay_mode {self.delay_mode!r}; expected one of {sorted(VALID_DELAY_MODES)}")

        if not (0.0 <= self.jitter_frac < 1.0):
            raise ValueError(f"jitter_frac must be in [0, 1), got {self.jitter_frac}")
        if not (math.isfinite(self.tau_factor) and self.tau_factor > 0.0):
            raise ValueError(f"tau_factor must be finite and > 0, got {self.tau_factor}")
        if self.capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {self.capacity}")
        if not (0.0 < self.light_fraction < 1.0):
            raise ValueError(f"light_fraction must be in (0, 1), got {self.light_fraction}")
        if self.seeds < 1:
            raise ValueError(f"seeds must be >= 1, got {self.seeds}")
        if self.warmup_handoffs < 0:
            raise ValueError(f"warmup_handoffs must be >= 0, got {self.warmup_handoffs}")
        if self.measured_handoffs < 1:
            raise ValueError(f"measured_handoffs must be >= 1, got {self.measured_handoffs}")
        if self.max_views_per_handoff < 1:
            raise ValueError(f"max_views_per_handoff must be >= 1, got {self.max_views_per_handoff}")
        if self.window < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")
        if self.handoff_budget_views is not None and self.handoff_budget_views < 1:
            raise ValueError(f"handoff_budget_views must be >= 1, got {self.handoff_budget_views}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_str(raw: dict[str, object], key: str) -> str:
    if key not in raw:
        raise ValueError(f"missing required key {key!r}")
    value = raw[key]
    if not isinstance(value, str):
        raise ValueError(f"key {key!r} must be a string, got {type(value).__name__}")
    return value


def _require_int(raw: dict[str, object], key: str) -> int:
    if key not in raw:
        raise ValueError(f"missing required key {key!r}")
    value = raw[key]
    if not _is_int(value):
        raise ValueError(f"key {key!r} must be an integer, got {type(value).__name__}")
    assert isinstance(value, int)
    return value


def _optional_int(raw: dict[str, object], key: str, default: int) -> int:
    if key not in raw:
        return default
    return _require_int(raw, key)


def _optional_nullable_int(raw: dict[str, object], key: str) -> int | None:
    if key not in raw:
        return None
    return _require_int(raw, key)


def _optional_float(raw: dict[str, object], key: str, default: float) -> float:
    if key not in raw:
        return default
    value = raw[key]
    if not _is_number(value):
        raise ValueError(f"key {key!r} must be a number, got {type(value).__name__}")
    assert isinstance(value, (int, float))
    return float(value)


def _require_str_tuple(raw: dict[str, object], key: str) -> tuple[str, ...]:
    if key not in raw:
        raise ValueError(f"missing required key {key!r}")
    value = raw[key]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"key {key!r} must be a list of strings")
    return tuple(value)


def _require_int_tuple(raw: dict[str, object], key: str) -> tuple[int, ...]:
    if key not in raw:
        raise ValueError(f"missing required key {key!r}")
    value = raw[key]
    if not isinstance(value, list) or not all(_is_int(item) for item in value):
        raise ValueError(f"key {key!r} must be a list of integers")
    return tuple(int(item) for item in value)


def _require_float_tuple(raw: dict[str, object], key: str) -> tuple[float, ...]:
    if key not in raw:
        raise ValueError(f"missing required key {key!r}")
    value = raw[key]
    if not isinstance(value, list) or not all(_is_number(item) for item in value):
        raise ValueError(f"key {key!r} must be a list of numbers")
    return tuple(float(item) for item in value)


def _parse_form(value: str) -> Form:
    if value == "withhold":
        return "withhold"
    if value == "mute":
        return "mute"
    raise ValueError(f"invalid failure form {value!r}; expected one of {sorted(VALID_FAILURES)}")


def _parse_load(value: str) -> LoadMode:
    if value == "light":
        return "light"
    if value == "saturated":
        return "saturated"
    raise ValueError(f"invalid load mode {value!r}; expected one of {sorted(VALID_LOADS)}")


def _parse_delay_mode(value: str) -> DelayMode:
    if value == "constant":
        return "constant"
    if value == "jitter":
        return "jitter"
    if value == "aws8":
        return "aws8"
    raise ValueError(f"invalid delay_mode {value!r}; expected one of {sorted(VALID_DELAY_MODES)}")


def load_sweep(path: Path) -> SweepSpec:
    """Parse and validate a sweep configuration TOML file."""
    with path.open("rb") as fh:
        raw: dict[str, object] = tomllib.load(fh)

    unknown = sorted(set(raw) - _KNOWN_KEYS)
    if unknown:
        raise ValueError(f"unknown sweep config keys: {', '.join(unknown)}")

    failures = tuple(_parse_form(item) for item in _require_str_tuple(raw, "failures"))
    loads = tuple(_parse_load(item) for item in _require_str_tuple(raw, "loads"))
    delay_mode = _parse_delay_mode(_require_str(raw, "delay_mode"))

    return SweepSpec(
        name=_require_str(raw, "name"),
        description=_require_str(raw, "description"),
        protocols=_require_str_tuple(raw, "protocols"),
        n_values=_require_int_tuple(raw, "n_values"),
        minlen_values=_require_int_tuple(raw, "minlen_values"),
        p_values=_require_float_tuple(raw, "p_values"),
        failures=failures,
        loads=loads,
        delay_mode=delay_mode,
        seeds=_require_int(raw, "seeds"),
        warmup_handoffs=_require_int(raw, "warmup_handoffs"),
        measured_handoffs=_require_int(raw, "measured_handoffs"),
        jitter_frac=_optional_float(raw, "jitter_frac", 0.1),
        tau_factor=_optional_float(raw, "tau_factor", 8.0),
        capacity=_optional_int(raw, "capacity", 100),
        light_fraction=_optional_float(raw, "light_fraction", 0.3),
        max_views_per_handoff=_optional_int(raw, "max_views_per_handoff", 200),
        window=_optional_int(raw, "window", 20),
        handoff_budget_views=_optional_nullable_int(raw, "handoff_budget_views"),
    )


def effective_handoffs(spec: SweepSpec, minlen: int) -> int:
    """Number of measured handoffs for epoch length `minlen`, applying `handoff_budget_views` if set."""
    if minlen < 3:
        raise ValueError(f"minlen must be >= 3, got {minlen}")
    if spec.handoff_budget_views is None:
        return spec.measured_handoffs
    return max(5, min(spec.measured_handoffs, spec.handoff_budget_views // minlen))
