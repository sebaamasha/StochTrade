"""Data retrieval, immutable snapshots, quality validation and the balanced panel (FR-03, FR-04).

Prices are stored exactly as the provider returned them. Adjusted opens are derived as
Õ = O × adjusted close / close (FR-03); adjusted prices are used for returns and
unadjusted prices for execution (FR-10). Missing values are never filled (FR-04).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import stat
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]
ADJUSTMENT_POLICY = "adjusted open = open x adj_close / close; returns from adjusted prices, execution at unadjusted prices"


class ProviderError(RuntimeError):
    """The data provider could not deliver the requested prices."""


class PriceProvider(Protocol):
    name: str
    version: str
    terms_url: str

    def fetch(self, symbols: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
        """Return daily prices in long format with PRICE_COLUMNS."""


# --------------------------------------------------------------------------- calendar
@lru_cache(maxsize=8)
def _xnys():
    import exchange_calendars as xcals

    return xcals.get_calendar("XNYS", start="1995-01-01")


def xnys_sessions(start: dt.date, end: dt.date) -> pd.DatetimeIndex:
    """Expected NYSE trading sessions between two dates (inclusive)."""
    cal = _xnys()
    sessions = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    return pd.DatetimeIndex(sessions).tz_localize(None).normalize()


# --------------------------------------------------------------------------- synthetic provider
class SyntheticProvider:
    """Deterministic synthetic prices on real NYSE sessions. For tests and demos only: NOT market data."""

    name = "synthetic"
    version = "1"
    terms_url = "n/a: synthetic data generated for testing, not market data"

    def __init__(self, seed: int = 7, start_offsets: dict[str, int] | None = None,
                 drop: dict[str, list[str]] | None = None):
        self.seed = seed
        self.start_offsets = start_offsets or {}
        self.drop = drop or {}
        self.calls = 0

    def fetch(self, symbols: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
        self.calls += 1
        sessions = xnys_sessions(start, end)
        n, m = len(sessions), len(symbols)
        rng = np.random.default_rng(self.seed)
        vols = np.array([0.009 if s in ("TLT", "IEF") else 0.012 for s in symbols])
        corr = np.full((m, m), -0.25)
        np.fill_diagonal(corr, 1.0)
        z = rng.standard_normal((n, m)) @ np.linalg.cholesky(corr).T
        r = 0.0003 + z * vols
        close = 100.0 * np.exp(np.cumsum(r, axis=0))
        gap = rng.standard_normal((n, m)) * vols * 0.3
        prev_close = np.vstack([np.full((1, m), 100.0), close[:-1]])
        open_ = prev_close * np.exp(gap)
        spread = np.abs(rng.standard_normal((n, m))) * vols * 0.5
        high = np.maximum(open_, close) * (1 + spread)
        low = np.minimum(open_, close) * (1 - spread)
        div_idx = np.arange(40, n, 63)
        later_divs = (div_idx[None, :] > np.arange(n)[:, None]).sum(axis=1)
        factor = (1 - 0.004) ** later_divs
        frames = []
        for a, sym in enumerate(symbols):
            df = pd.DataFrame({
                "date": sessions, "symbol": sym, "open": open_[:, a], "high": high[:, a],
                "low": low[:, a], "close": close[:, a], "adj_close": close[:, a] * factor,
                "volume": rng.integers(1_000_000, 5_000_000, n),
            })
            off = self.start_offsets.get(sym, 0)
            df = df.iloc[off:]
            if sym in self.drop:
                df = df[~df["date"].isin(pd.to_datetime(self.drop[sym]))]
            frames.append(df)
        return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- snapshots
@dataclass
class Snapshot:
    id: str
    path: Path
    manifest: dict

    @property
    def prices(self) -> pd.DataFrame:
        df = pd.read_csv(self.path / "prices.csv", parse_dates=["date"])
        return df[PRICE_COLUMNS]


class SnapshotStore:
    """Immutable snapshots on disk (FR-03). A run that names a snapshot never contacts the provider."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, provider: PriceProvider, symbols: list[str], start: dt.date, end: dt.date) -> Snapshot:
        raw = provider.fetch(list(symbols), start, end)
        df = normalise_prices(raw)
        buf = io.StringIO()
        df.to_csv(buf, index=False, date_format="%Y-%m-%d")
        data = buf.getvalue().encode()
        digest = hashlib.sha256(data).hexdigest()
        retrieved = dt.datetime.now(dt.timezone.utc)
        sid = f"snap-{retrieved:%Y%m%dT%H%M%S%fZ}-{digest[:10]}"
        path = self.root / sid
        path.mkdir(parents=False, exist_ok=False)
        (path / "prices.csv").write_bytes(data)
        expected_first = xnys_sessions(start, start + dt.timedelta(days=10))
        expected_first = expected_first[0].date() if len(expected_first) else start
        coverage, late = {}, []
        for sym in symbols:
            s = df[df["symbol"] == sym]
            if s.empty:
                coverage[sym] = {"rows": 0, "first": None, "last": None}
                late.append({"symbol": sym, "first_available": None})
                continue
            first, last = s["date"].min().date(), s["date"].max().date()
            coverage[sym] = {"rows": int(len(s)), "first": first.isoformat(), "last": last.isoformat()}
            if first > expected_first:
                late.append({"symbol": sym, "first_available": first.isoformat()})  # FR-03-C
        manifest = {
            "id": sid,
            "provider": provider.name,
            "provider_version": getattr(provider, "version", "unknown"),
            "terms_url": provider.terms_url,
            "retrieved_at": retrieved.isoformat(),
            "symbols": list(symbols),
            "requested_start": start.isoformat(),
            "requested_end": end.isoformat(),
            "coverage": coverage,
            "late_starts": late,
            "adjustment_policy": ADJUSTMENT_POLICY,
            "rows": int(len(df)),
            "sha256": digest,
        }
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
        for f in ("prices.csv", "manifest.json"):
            os.chmod(path / f, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only: immutable
        return Snapshot(sid, path, manifest)

    def get(self, sid: str) -> Snapshot:
        path = self.root / sid
        if not (path / "manifest.json").exists():
            raise KeyError(f"snapshot {sid} not found")
        manifest = json.loads((path / "manifest.json").read_text())
        data = (path / "prices.csv").read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
            raise ValueError(f"snapshot {sid} failed its integrity check")
        return Snapshot(sid, path, manifest)

    def exists(self, sid: str) -> bool:
        return sid in self.list()

    def list(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / "manifest.json").exists())

    def latest(self) -> str | None:
        ids = self.list()
        return ids[-1] if ids else None


def normalise_prices(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in PRICE_COLUMNS if c not in raw.columns]
    if missing:
        raise ProviderError(f"provider data lacks columns: {missing}")
    df = raw[PRICE_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["symbol"] = df["symbol"].astype(str).str.upper()
    for c in ["open", "high", "low", "close", "adj_close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values(["symbol", "date"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- quality validation
@dataclass
class QualityReport:
    duplicates: list[dict] = field(default_factory=list)
    non_positive: list[dict] = field(default_factory=list)
    missing: list[dict] = field(default_factory=list)
    inconsistent_adjustment: list[dict] = field(default_factory=list)
    excluded_sessions: list[str] = field(default_factory=list)
    effective_start: str | None = None
    effective_end: str | None = None

    @property
    def issue_count(self) -> int:
        return len(self.duplicates) + len(self.non_positive) + len(self.missing) + len(self.inconsistent_adjustment)

    def adjustment_summary(self) -> list[dict]:
        """Number and size of the inconsistent adjustment factors of each symbol."""
        by_symbol: dict[str, list[dict]] = {}
        for issue in self.inconsistent_adjustment:
            by_symbol.setdefault(issue["symbol"], []).append(issue)
        out = []
        for sym, issues in sorted(by_symbol.items()):
            sizes = [i["size_bps"] for i in issues]
            worst = max(issues, key=lambda i: i["size_bps"])
            out.append({"symbol": sym, "issues": len(issues), "median_bps": float(np.median(sizes)),
                        "max_bps": worst["size_bps"], "max_date": worst["date"]})
        return out

    def to_dict(self) -> dict:
        return {
            "adjustment_summary": self.adjustment_summary(),
            "duplicates": self.duplicates, "non_positive": self.non_positive, "missing": self.missing,
            "inconsistent_adjustment": self.inconsistent_adjustment,
            "excluded_sessions": self.excluded_sessions, "effective_start": self.effective_start,
            "effective_end": self.effective_end, "issue_count": self.issue_count,
        }


def validate(prices: pd.DataFrame, sessions: pd.DatetimeIndex | None = None) -> QualityReport:
    """Detect duplicates, non-positive prices, missing sessions and inconsistent adjustment factors (FR-04)."""
    df = normalise_prices(prices)
    rep = QualityReport()
    dup = df[df.duplicated(["symbol", "date"], keep="first")]
    rep.duplicates = [{"symbol": r.symbol, "date": r.date.date().isoformat()} for r in dup.itertuples()]
    price_cols = ["open", "high", "low", "close", "adj_close"]
    bad = df[(df[price_cols] <= 0).any(axis=1) | df[price_cols].isna().any(axis=1)]
    rep.non_positive = [{"symbol": r.symbol, "date": r.date.date().isoformat()} for r in bad.itertuples()]
    for sym, s in df.drop_duplicates(["symbol", "date"]).groupby("symbol"):
        first, last = s["date"].min(), s["date"].max()
        expected = sessions[(sessions >= first) & (sessions <= last)] if sessions is not None else \
            xnys_sessions(first.date(), last.date())
        have = pd.DatetimeIndex(s["date"])
        for d in expected.difference(have):
            rep.missing.append({"symbol": sym, "date": d.date().isoformat()})
        ok = s[(s["close"] > 0) & (s["adj_close"] > 0)]
        factor = (ok["adj_close"] / ok["close"]).to_numpy()
        dates = ok["date"].to_numpy()
        # Back-adjusted factors never decrease over time and never exceed 1. The size of a violation is the
        # error it can put into one adjusted return, in basis points (1 bp = 0.01%).
        for i in np.where((factor[1:] < factor[:-1] * (1 - 1e-6)))[0]:
            rep.inconsistent_adjustment.append({
                "symbol": sym, "date": pd.Timestamp(dates[i + 1]).date().isoformat(),
                "kind": "decrease", "size_bps": float((1 - factor[i + 1] / factor[i]) * 10_000)})
        for i in np.where(factor > 1 + 1e-6)[0]:
            rep.inconsistent_adjustment.append({
                "symbol": sym, "date": pd.Timestamp(dates[i]).date().isoformat(),
                "kind": "above one", "size_bps": float((factor[i] - 1) * 10_000)})
    return rep


# --------------------------------------------------------------------------- balanced panel
@dataclass
class Panel:
    """Balanced panel on expected sessions; rows with any invalid asset are excluded, never filled."""

    dates: np.ndarray          # datetime64[D], expected sessions from the effective start
    symbols: tuple[str, ...]
    open: np.ndarray           # T x m unadjusted open (execution)
    close: np.ndarray          # T x m unadjusted close
    adj_close: np.ndarray      # T x m
    adj_open: np.ndarray       # T x m, O x adj_close / close (returns)
    valid: np.ndarray          # T bool
    report: QualityReport

    @property
    def T(self) -> int:
        return len(self.dates)

    def year(self, i: int) -> int:
        return int(str(self.dates[i])[:4])

    def truncated(self, last_index: int) -> "Panel":
        """Panel with sessions up to last_index only (used by leakage tests)."""
        sl = slice(0, last_index + 1)
        return Panel(self.dates[sl], self.symbols, self.open[sl], self.close[sl], self.adj_close[sl],
                     self.adj_open[sl], self.valid[sl], self.report)


def build_panel(prices: pd.DataFrame, symbols: tuple[str, ...] | list[str], end: dt.date | None = None,
                start: dt.date | None = None) -> Panel:
    """Validate prices and build the balanced panel used by the analysis (FR-04).

    Prices outside the experiment's history (before start, after end) are not used at all.
    """
    df = normalise_prices(prices)
    df = df[df["symbol"].isin(symbols)]
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    if df.empty:
        raise ValueError("no prices for the requested symbols")
    firsts = df.groupby("symbol")["date"].min()
    lasts = df.groupby("symbol")["date"].max()
    if set(firsts.index) != set(symbols):
        raise ValueError(f"no prices for: {sorted(set(symbols) - set(firsts.index))}")
    eff_start, eff_end = firsts.max(), lasts.min()   # FR-04-C: latest first date
    sessions = xnys_sessions(eff_start.date(), eff_end.date())
    report = validate(df, sessions)
    report.effective_start, report.effective_end = eff_start.date().isoformat(), eff_end.date().isoformat()
    bad_dates = {(d["symbol"], d["date"]) for d in report.duplicates + report.non_positive}
    dup_dates = {d["date"] for d in report.duplicates}
    clean = df.drop_duplicates(["symbol", "date"], keep=False)
    fields = {}
    for col in ["open", "close", "adj_close"]:
        wide = clean.pivot(index="date", columns="symbol", values=col).reindex(index=sessions, columns=list(symbols))
        fields[col] = wide.to_numpy(dtype=float, copy=True)  # missing sessions stay NaN (never filled, FR-04-B)
    valid = np.isfinite(fields["open"]).all(axis=1) & np.isfinite(fields["close"]).all(axis=1) & \
        np.isfinite(fields["adj_close"]).all(axis=1)
    valid &= (fields["open"] > 0).all(axis=1) & (fields["close"] > 0).all(axis=1) & (fields["adj_close"] > 0).all(axis=1)
    iso = [d.date().isoformat() for d in sessions]
    for i, d in enumerate(iso):
        if d in dup_dates or any((s, d) in bad_dates for s in symbols):
            valid[i] = False
    for col in fields:
        fields[col][~valid] = np.nan
    adj_open = fields["open"] * fields["adj_close"] / fields["close"]
    report.excluded_sessions = [iso[i] for i in np.where(~valid)[0]]
    return Panel(np.array(sessions.values, dtype="datetime64[D]"), tuple(symbols), fields["open"],
                 fields["close"], fields["adj_close"], adj_open, valid, report)
