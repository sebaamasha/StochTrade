"""Experiment configuration, validation, and feasibility preview (FR-02, NFR-08, NFR-04-C)."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Catalogue of US-listed ETFs trading continuously since 31 Dec 2004 (SRS Table 9).
CATALOGUE: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "TLT", "IEF", "GLD", "VNQ",
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
)

MAX_HISTORY_YEARS = 30  # NFR-08
FIRST_SESSION = date(2005, 1, 3)  # SRS Table 19: history within 2005-01-03 to the latest snapshot


class ExperimentConfig(BaseModel):
    """All parameters of one experiment with the limits of SRS Table 19. Immutable once created.

    Table 19 gives no maximum for the budget, the resamples and the support thresholds; the maxima below
    only protect the exact-cent arithmetic and the memory of the server (NFR-04-E).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    name: str = Field("Experiment", min_length=1, max_length=120)
    symbols: tuple[str, ...] = ("SPY", "TLT")
    start: date = Field(FIRST_SESSION, ge=FIRST_SESSION)
    end: date = date(2019, 12, 31)
    period: int = Field(1, ge=1, le=63, description="P: sessions per period")
    categories: int = Field(3, ge=2, le=5, description="s: categories per asset")
    order: int = Field(1, ge=1, description="k: Markov order (no fixed maximum, NFR-08)")
    boundary_method: Literal["quantile", "fixed"] = "quantile"
    thresholds: tuple[float, ...] | None = Field(
        None, description="Fixed category thresholds as decimal returns, e.g. (-0.005, 0.005)"
    )
    n_min: int = Field(100, ge=1, le=100_000)
    n_floor: int = Field(30, ge=1, le=100_000)
    estimator: Literal["mean", "median", "pseudo_mode"] = "mean"
    shrinkage_tau: float | None = Field(None, gt=0, description="None or 0 = shrinkage off (default)")
    gross: float = Field(1.0, gt=0, le=1.0, description="G: maximum gross exposure")
    cap: float | None = Field(None, ge=0.01, le=1.0, description="Optional per-asset cap")
    risk_free: float = Field(0.0, ge=0, description="r_f per period")
    fee_bps: float = Field(5.0, ge=0, le=100)
    slippage_bps: float = Field(5.0, ge=0, le=100)
    band_points: float = Field(2.0, ge=0, le=10, description="No-trade band b in percentage points")
    budget: float = Field(100_000.0, gt=0, le=1e9)
    first_test_year: int = Field(2013, ge=1990, le=2100)
    holdout_start_year: int = Field(2020, ge=1990, le=2100)
    holdout_end_year: int = Field(2025, ge=1990, le=2100)
    bootstrap_block: int = Field(21, ge=1)
    bootstrap_resamples: int = Field(2000, ge=500, le=20_000)
    seed: int = Field(20261224, ge=0, le=2**32 - 1)
    snapshot_id: str | None = Field(None, max_length=80, pattern=r"^[A-Za-z0-9._-]+$")

    @field_validator("shrinkage_tau", mode="before")
    @classmethod
    def _zero_is_off(cls, v):
        return None if isinstance(v, (int, float)) and v == 0 else v

    @field_validator("symbols", mode="before")
    @classmethod
    def _normalise_symbols(cls, v):
        if isinstance(v, str):
            v = [v]
        return tuple(str(s).strip().upper() for s in v)

    @field_validator("symbols")
    @classmethod
    def _check_symbols(cls, v: tuple[str, ...]):
        if not 2 <= len(v) <= 4:
            raise ValueError("the joint state needs 2 to 4 assets (m between 2 and 4)")
        if len(set(v)) != len(v):
            raise ValueError("each asset may appear only once")
        unknown = [str(i) for i, s in enumerate(v, 1) if s not in CATALOGUE]
        if unknown:                                # the position, not the text: messages never repeat the input
            raise ValueError(f"not in the catalogue: asset number {', '.join(unknown)}")
        return v

    @model_validator(mode="after")
    def _cross_field(self):
        if self.start >= self.end:
            raise ValueError("start date must be before end date")
        if (self.end - self.start).days > MAX_HISTORY_YEARS * 366:
            raise ValueError(f"history longer than {MAX_HISTORY_YEARS} years")
        if self.n_floor >= self.n_min:
            raise ValueError("n_floor must be smaller than n_min")
        if self.holdout_start_year > self.holdout_end_year:
            raise ValueError("holdout start year must not be after its end year")
        if self.boundary_method == "fixed":
            t = self.thresholds
            if t is None or len(t) != self.categories - 1:
                raise ValueError("fixed boundaries need exactly s - 1 thresholds")
            if any(b <= a for a, b in zip(t, t[1:])):
                raise ValueError("thresholds must be strictly increasing")
            if any(abs(x) >= 1 for x in t):
                raise ValueError("thresholds are decimal returns and must lie between -1 and 1")
        elif self.thresholds is not None:
            raise ValueError("thresholds are only allowed with boundary_method='fixed'")
        return self

    # ------------------------------------------------------------------ helpers
    @property
    def m(self) -> int:
        return len(self.symbols)

    @property
    def n_states(self) -> int:
        """J = s^m joint states."""
        return self.categories ** self.m

    @property
    def cost_rate(self) -> float:
        return (self.fee_bps + self.slippage_bps) / 10_000

    def config_hash(self) -> str:
        """Stable SHA-256 of the parameters (FR-11, FR-16). The name is a label, not a parameter: renaming
        an experiment does not make it a new configuration."""
        payload = json.dumps(self.model_dump(mode="json", exclude={"name"}), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def count_or_none(base: int, exponent: int) -> int | None:
    """base ** exponent, or None above 2^53 (exact in JSON and JavaScript); a huge power is never computed."""
    if base > 1 and exponent > 53:
        return None
    value = base ** exponent
    return value if value <= 2 ** 53 else None


def feasibility(config: ExperimentConfig, n_sessions: int) -> dict:
    """Feasibility preview of FR-02: contexts, next states and expected observations per context."""
    contexts = count_or_none(config.categories, config.m * config.order)
    next_states = config.n_states
    periods = n_sessions // config.period
    per_context = periods / contexts if contexts else 0.0      # more than 2^53 contexts: practically zero
    return {
        "contexts": contexts,                                  # None when too large to be a useful number
        "contexts_formula": f"{config.categories}^({config.m} x {config.order})",
        "next_states": next_states,
        "periods": periods,
        "expected_per_context": per_context,
        "warning": per_context < config.n_min,
    }


def category_labels(s: int) -> list[str]:
    return {2: ["L", "H"], 3: ["L", "M", "H"]}.get(s, [str(i + 1) for i in range(s)])


def state_label(code: int, m: int, s: int) -> str:
    """Name of a joint-state code, assets in the group's fixed order (e.g. 'LH')."""
    labels = category_labels(s)
    digits = []
    for _ in range(m):
        digits.append(code % s)
        code //= s
    return "".join(labels[d] for d in reversed(digits))


def state_digits(code: int, m: int, s: int) -> list[int]:
    digits = []
    for _ in range(m):
        digits.append(code % s)
        code //= s
    return list(reversed(digits))
