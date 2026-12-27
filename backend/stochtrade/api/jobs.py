"""Background job execution and queues (FR-15).

A run is executed by `execute_run`, which reports its stage after each step of the pipeline and
checks between stages whether its owner cancelled it. Production uses RQ with Redis; tests use an
inline or deferred queue that calls the same function.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import ExperimentConfig
from ..data import SnapshotStore, build_panel
from ..pipeline import Cancelled, run_experiment
from .db import CANCELLED, COMPLETED, FAILED, QUEUED, RUNNING, Run, sync_engine

_ENGINES: dict[str, object] = {}


def _engine(url: str):
    if url not in _ENGINES:
        _ENGINES[url] = sync_engine(url)
    return _ENGINES[url]


def execute_run(run_id: str, database_url: str, snapshot_dir: str) -> str:
    """Run one experiment and store its result; returns the final status."""
    engine = _engine(database_url)
    rid = uuid.UUID(str(run_id))
    with Session(engine) as session:
        run = session.get(Run, rid)
        if run is None:
            return "missing"
        if run.status == CANCELLED or run.cancel_requested:
            if run.status != CANCELLED:
                run.mark(CANCELLED, "cancelled", "cancelled by owner")
                session.commit()
            return CANCELLED
        run.mark(RUNNING, "loading data")
        session.commit()

        def on_stage(stage: str) -> None:
            session.refresh(run)
            if run.cancel_requested:
                raise Cancelled()
            if run.status != RUNNING:
                raise Superseded()
            run.mark(RUNNING, stage)
            session.commit()

        try:
            cfg = ExperimentConfig(**run.config)
            store = SnapshotStore(snapshot_dir)
            sid = cfg.snapshot_id or store.latest()
            if sid is None:
                raise RuntimeError("no data snapshot is available")
            snap = store.get(sid)
            on_stage("validating data")
            panel = build_panel(snap.prices, cfg.symbols, end=cfg.end)
            result = run_experiment(panel, cfg, on_stage=on_stage)
            result["snapshot"] = snap.manifest
            session.refresh(run)
            if run.status != RUNNING:
                raise Superseded()
            run.result = result
            run.mark(COMPLETED, "done")
        except Cancelled:
            run.mark(CANCELLED, "cancelled", "cancelled by owner between stages; partial output discarded")
        except Superseded:                # a closed run keeps its final status and gets no result
            return run.status
        except Exception as exc:  # the run fails with a readable reason; the worker keeps running
            run.mark(FAILED, "failed", f"{type(exc).__name__}: {exc}"[:500])
        session.commit()
        return run.status


def recover_interrupted(database_url: str, is_live: Callable[[str], bool] = lambda run_id: False) -> int:
    """Mark runs left Running by a stopped process Failed with reason 'interrupted' (FR-15-C).

    `is_live` tells whether a job is still being executed. RQ workers are separate processes that
    survive a restart of the API, so their runs must be left alone.
    """
    engine = _engine(database_url)
    interrupted = 0
    with Session(engine) as session:
        for run in session.scalars(select(Run).where(Run.status == RUNNING)).all():
            if is_live(str(run.id)):
                continue
            session.refresh(run)          # the job may have finished between the query and the check
            if run.status == RUNNING:
                run.mark(FAILED, "failed", "interrupted")
                interrupted += 1
            session.commit()
    return interrupted


class Superseded(Exception):
    """The run was closed by someone else while its job was still working."""


class InlineQueue:
    """Executes immediately in the calling process (development and tests)."""

    recheck_seconds: float | None = None   # jobs live in the API process: checking at startup is enough

    def __init__(self, database_url: str, snapshot_dir: str):
        self.database_url, self.snapshot_dir = database_url, snapshot_dir

    def enqueue(self, run_id: str) -> None:
        execute_run(run_id, self.database_url, self.snapshot_dir)

    def is_live(self, run_id: str) -> bool:
        return False                       # a restart of the API ends its own jobs


class DeferredQueue(InlineQueue):
    """Keeps jobs Queued until `drain` is called (tests of limits and cancellation)."""

    def __init__(self, database_url: str, snapshot_dir: str):
        super().__init__(database_url, snapshot_dir)
        self.pending: list[str] = []

    def enqueue(self, run_id: str) -> None:
        self.pending.append(run_id)

    def drain(self) -> list[str]:
        done = [execute_run(r, self.database_url, self.snapshot_dir) for r in self.pending]
        self.pending.clear()
        return done


class RQQueue:
    """Redis Queue (RQ) as specified in SRS Section 2.7; a separate worker process executes jobs."""

    recheck_seconds: float | None = 60.0   # a worker can die while the API keeps running

    def __init__(self, database_url: str, snapshot_dir: str, redis_url: str | None = None,
                 connection=None, timeout_seconds: int = 1200):
        from redis import Redis
        from rq import Queue

        self.database_url, self.snapshot_dir = database_url, snapshot_dir
        self.connection = connection or Redis.from_url(redis_url)
        self.queue = Queue("stochtrade", connection=self.connection)
        self.timeout = timeout_seconds

    def enqueue(self, run_id: str) -> None:
        self.queue.enqueue(execute_run, str(run_id), self.database_url, self.snapshot_dir,
                           job_id=str(run_id), job_timeout=self.timeout, result_ttl=3600)

    def is_live(self, run_id: str) -> bool:
        """True while a worker executes the run. A dead worker stops its heartbeat and its entry expires."""
        from rq.registry import StartedJobRegistry

        return str(run_id) in StartedJobRegistry(queue=self.queue).get_job_ids()


__all__ = ["execute_run", "recover_interrupted", "InlineQueue", "DeferredQueue", "RQQueue", "QUEUED"]
