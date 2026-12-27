"""Holdout lock (FR-11): the holdout is evaluated only through an explicit, recorded finalize action."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable
from pathlib import Path

#: Calendar years reserved for the final evaluation (SRS Tables 7 and 25). Moving the holdout in a
#: configuration does not release them: evaluating any of these years needs a finalize record.
RESERVED_YEARS = range(2020, 2026)


class HoldoutLockedError(PermissionError):
    """Raised when a run tries to evaluate the holdout without a recorded finalize action."""


def reserved_years_in(years: Iterable[int]) -> list[int]:
    """The reserved years among the test years of a run, in order."""
    return sorted(set(years) & set(RESERVED_YEARS))


class HoldoutLedger:
    """Append-only record of holdout finalizations: configuration hash, configuration count, time."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("[]")

    def records(self) -> list[dict]:
        return json.loads(self.path.read_text())

    def exposures(self, config_hash: str) -> list[dict]:
        return [r for r in self.records() if r["config_hash"] == config_hash]

    def finalize(self, config_hash: str, configurations_evaluated: int) -> dict:
        records = self.records()
        n = sum(r["config_hash"] == config_hash for r in records) + 1
        record = {
            "config_hash": config_hash,
            "configurations_evaluated": int(configurations_evaluated),
            "finalized_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "exposure_number": n,
            "repeated_exposure": n > 1,
        }
        records.append(record)
        self.path.write_text(json.dumps(records, indent=2))
        return record

    def require(self, config_hash: str) -> dict:
        ex = self.exposures(config_hash)
        if not ex:
            raise HoldoutLockedError("the holdout is locked: finalize this configuration before evaluating it")
        return ex[-1]
