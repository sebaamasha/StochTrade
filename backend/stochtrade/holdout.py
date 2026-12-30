"""Holdout lock (FR-11): the holdout is evaluated only through an explicit, recorded finalize action.

The ledger is an append-only list of three kinds of records:
- "training": a distinct configuration evaluated on the training folds (this is the configuration count);
- "finalize": the explicit unlock of one configuration, with the configuration count at that moment;
- "evaluation": one evaluation of the holdout, first or repeated.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

from .config import ExperimentConfig

LOCK_TIMEOUT_SECONDS = 30

#: Calendar years reserved for the final evaluation (SRS Tables 7 and 25). Moving the holdout in a
#: configuration does not release them: evaluating any of these years needs a finalize record.
RESERVED_YEARS = range(2020, 2026)


class HoldoutLockedError(PermissionError):
    """Raised when a run tries to evaluate the holdout without a recorded finalize action."""


@contextmanager
def _file_lock(path: Path):
    """Exclusive lock between threads and processes; the operating system frees it if the holder dies."""
    with open(path, "a+b") as fh:
        if os.name == "nt":
            import msvcrt

            def try_lock():
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def try_lock():
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(fh, fcntl.LOCK_UN)
        deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
        while True:
            try:
                try_lock()
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError("the holdout ledger is locked by another process") from None
                time.sleep(0.01)
        try:
            yield
        finally:
            unlock()


def reserved_years_in(years: Iterable[int]) -> list[int]:
    """The reserved years among the test years of a run, in order."""
    return sorted(set(years) & set(RESERVED_YEARS))


def _overlaps(record: dict, first: int, last: int) -> bool:
    """True when the record saw at least one of the years first..last."""
    r_first, r_last = record.get("evaluated_years") or record["holdout_years"]
    return r_first <= last and first <= r_last


class HoldoutLedger:
    """Append-only record of evaluated configurations, finalize actions and holdout evaluations."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _lock(self):
        return _file_lock(self.path.with_name(self.path.name + ".lock"))

    def _read(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def _append(self, records: list[dict], record: dict) -> dict:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(records + [record], indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        return record

    @staticmethod
    def _record(kind: str, cfg: ExperimentConfig, **extra) -> dict:
        return {"kind": kind, "config_hash": cfg.config_hash(),
                "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "holdout_years": [cfg.holdout_start_year, cfg.holdout_end_year], **extra}

    def records(self, kind: str | None = None) -> list[dict]:
        with self._lock():
            return [r for r in self._read() if kind is None or r["kind"] == kind]

    def evaluations(self) -> list[dict]:
        return self.records("evaluation")

    def configurations_evaluated(self) -> int:
        """Number of distinct configurations evaluated on the training folds so far."""
        return len({r["config_hash"] for r in self.records("training")})

    def record_training(self, cfg: ExperimentConfig) -> None:
        """Count a configuration evaluated on the training folds (once, whatever its name)."""
        with self._lock():
            records = self._read()
            record = self._record("training", cfg)
            if not any(r["kind"] == "training" and r["config_hash"] == record["config_hash"] for r in records):
                self._append(records, record)

    def finalize(self, cfg: ExperimentConfig) -> dict:
        """Unlock the holdout for one configuration; the configuration count comes from the ledger itself."""
        with self._lock():
            records = self._read()
            h = (cfg.holdout_start_year, cfg.holdout_end_year)
            n = 1 + sum(r["kind"] == "finalize" and _overlaps(r, *h) for r in records)
            count = len({r["config_hash"] for r in records if r["kind"] == "training"})
            return self._append(records, self._record("finalize", cfg, configurations_evaluated=count,
                                                      exposure_number=n, repeated_exposure=n > 1))

    @staticmethod
    def _finalized(records: list[dict], cfg: ExperimentConfig) -> dict:
        found = [r for r in records if r["kind"] == "finalize" and r["config_hash"] == cfg.config_hash()]
        if not found:
            raise HoldoutLockedError("the holdout is locked: finalize this configuration before evaluating it")
        return found[-1]

    def require(self, cfg: ExperimentConfig) -> dict:
        with self._lock():
            return self._finalized(self._read(), cfg)

    def record_evaluation(self, cfg: ExperimentConfig, years: Iterable[int] | None = None) -> dict:
        """Record one evaluation of held-out years (by default the configuration's holdout).

        It is repeated if any configuration saw one of these years before.
        """
        years = sorted(set(years)) if years is not None else [cfg.holdout_start_year, cfg.holdout_end_year]
        first, last = years[0], years[-1]
        with self._lock():
            records = self._read()
            final = self._finalized(records, cfg)
            n = 1 + sum(r["kind"] == "evaluation" and _overlaps(r, first, last) for r in records)
            return self._append(records, self._record(
                "evaluation", cfg, evaluated_years=[first, last],
                configurations_evaluated=final["configurations_evaluated"],
                finalized_at=final["recorded_at"], exposure_number=n,
                repeated_exposure=n > 1 or final["repeated_exposure"]))
