"""yfinance provider (FR-03). Network code: exercised by the POC workflow, not by unit tests.

yfinance is an unofficial interface to Yahoo Finance. It is used for development; a source whose
terms allow academic publication must be confirmed before results are published (SRS OI-13).
"""

from __future__ import annotations

import datetime as dt
import time

import pandas as pd

from .data import ProviderError

YAHOO_TERMS_URL = "https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html"


class YFinanceProvider:
    name = "yfinance"
    terms_url = YAHOO_TERMS_URL

    def __init__(self, retries: int = 5, pause_seconds: float = 8.0):
        import yfinance as yf

        self._yf = yf
        self.version = getattr(yf, "__version__", "unknown")
        self.retries = retries
        self.pause = pause_seconds

    def _one(self, symbol: str, start: dt.date, end: dt.date) -> pd.DataFrame:
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                df = self._yf.Ticker(symbol).history(
                    start=start.isoformat(), end=(end + dt.timedelta(days=1)).isoformat(),
                    interval="1d", auto_adjust=False, actions=False, raise_errors=True,
                )
                if df is None or df.empty:
                    raise ProviderError(f"empty response for {symbol}")
                if "Adj Close" not in df.columns:
                    raise ProviderError(f"no adjusted close for {symbol}")
                df = df.reset_index()
                dates = pd.to_datetime(df["Date"])
                if getattr(dates.dt, "tz", None) is not None:
                    dates = dates.dt.tz_localize(None)
                return pd.DataFrame({
                    "date": dates.dt.normalize(), "symbol": symbol, "open": df["Open"], "high": df["High"],
                    "low": df["Low"], "close": df["Close"], "adj_close": df["Adj Close"], "volume": df["Volume"],
                })
            except Exception as exc:  # network errors, rate limits, malformed responses
                last_error = exc
                time.sleep(self.pause * attempt)
        raise ProviderError(f"could not download {symbol} after {self.retries} attempts: {last_error}")

    def fetch(self, symbols: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
        return pd.concat([self._one(s, start, end) for s in symbols], ignore_index=True)
