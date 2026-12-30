"""Background job execution and queues (FR-15).

A run is executed by `execute_run`, which reports its stage after each step of the pipeline and
checks between stages whether its owner cancelled it. Production uses RQ with Redis; tests use an
inline or deferred queue that calls the same function.
"""

from __future__ import annotations

import datetime as dt
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import ExperimentConfig
from ..data import SnapshotStore, build_panel
from ..holdout import HoldoutLedger
from ..pipeline import Cancelled, run_experiment
from .db import ACTIVE, CANCELLED, COMPLETED, FAILED, QUEUED, RUNNING, Run, sync_engine, utcnow

log = logging.getLogger("stochtrade")

#: A run is saved just before its job is sent to Redis; a younger Queued run without a job is not lost yet.
ENQUEUE_GRACE = dt.timedelta(seconds=60)


class Superseded(Exception):
    """The run was closed by someone else while this job was working on it."""


_ENGINES: dict[str, object] = {}


def _engine(url: str):
    if url not in _ENGINES:
        _ENGINES[url] = sync_engine(url)
    return _ENGINES[url]


def execute_run(run_id: str, database_url: str, snapshot_dir: str, ledger_path: str | None = None) -> str:
    """Run one experiment and store its result; returns the final status.

    With a ledger path, the configuration is added to the configuration count of FR-11.
    """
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
        if run.status != QUEUED:                 # delivered twice, or closed before the worker reached it
            return run.status
        run.mark(RUNNING, "loading data")
        session.commit()

        def check() -> None:
            session.refresh(run)
            if run.status != RUNNING:
                raise Superseded()
            if run.cancel_requested:
                raise Cancelled()

        def on_stage(stage: str) -> None:
            check()
            run.mark(RUNNING, stage)
            session.commit()

        try:
            cfg = ExperimentConfig(**run.config)
            store = SnapshotStore(snapshot_dir)
            if cfg.snapshot_id is None:          # fixed at submission; None means there was no snapshot then
                raise RuntimeError("no data snapshot is available")
            snap = store.get(cfg.snapshot_id)
            on_stage("validating data")
            panel = build_panel(snap.prices, cfg.symbols, end=cfg.end, start=cfg.start)
            ledger = HoldoutLedger(ledger_path) if ledger_path else None
            result = run_experiment(panel, cfg, on_stage=on_stage, ledger=ledger)
            result["snapshot"] = snap.manifest
            check()
            run.result = result
            run.mark(COMPLETED, "done")
        except Superseded:
            return run.status
        except Cancelled:
            run.mark(CANCELLED, "cancelled", "cancelled by owner between stages; partial output discarded")
        except Exception as exc:  # the run fails with a readable reason; the worker keeps running
            run.mark(FAILED, "failed", f"{type(exc).__name__}: {exc}"[:500])
        session.commit()
        return run.status


def recover_interrupted(database_url: str, queue: "InlineQueue | RQQueue") -> int:
    """Runs that nobody will finish are marked Failed with reason 'interrupted' (FR-15-C).

    The queue knows which jobs are alive: a restart of the API does not touch a run that a separate worker
    is still executing. When the queue cannot be asked (Redis is down), nothing is changed.
    """
    engine = _engine(database_url)
    failed = 0
    with Session(engine) as session:
        for run in session.scalars(select(Run).where(Run.status.in_(ACTIVE))).all():
            status = run.status
            updated = run.updated_at if run.updated_at.tzinfo else run.updated_at.replace(tzinfo=dt.timezone.utc)
            if queue.external and status == QUEUED and utcnow() - updated < ENQUEUE_GRACE:
                continue
            try:
                if queue.has_job(str(run.id)):
                    continue
            except Exception as exc:
                log.warning("cannot check unfinished runs, the queue is unavailable: %s", type(exc).__name__)
                break
            session.refresh(run)                 # it may have ended normally in the meantime
            if run.status == status:
                run.mark(FAILED, "failed", "interrupted")
                session.commit()
                failed += 1
    return failed


class InlineQueue:
    """Executes immediately in the calling process (development and tests)."""

    external = False        # jobs live in this process and end with it

    def __init__(self, database_url: str, snapshot_dir: str, ledger_path: str | None = None):
        self.database_url, self.snapshot_dir, self.ledger_path = database_url, snapshot_dir, ledger_path

    def enqueue(self, run_id: str) -> None:
        execute_run(run_id, self.database_url, self.snapshot_dir, self.ledger_path)

    def has_job(self, run_id: str) -> bool:
        return False


class DeferredQueue(InlineQueue):
    """Keeps jobs Queued until `drain` is called (tests of limits and cancellation)."""

    def __init__(self, database_url: str, snapshot_dir: str, ledger_path: str | None = None):
        super().__init__(database_url, snapshot_dir, ledger_path)
        self.pending: list[str] = []

    def enqueue(self, run_id: str) -> None:
        self.pending.append(run_id)

    def has_job(self, run_id: str) -> bool:
        return run_id in self.pending

    def drain(self) -> list[str]:
        done = [execute_run(r, self.database_url, self.snapshot_dir, self.ledger_path) for r in self.pending]
        self.pending.clear()
        return done


class RQQueue:
    """Redis Queue (RQ) as specified in SRS Section 2.7; a separate worker process executes jobs."""

    external = True

    def __init__(self, database_url: str, snapshot_dir: str, redis_url: str | None = None,
                 connection=None, timeout_seconds: int = 1200, ledger_path: str | None = None):
        from redis import Redis
        from rq import Queue

        self.database_url, self.snapshot_dir, self.ledger_path = database_url, snapshot_dir, ledger_path
        self.connection = connection or Redis.from_url(redis_url, socket_connect_timeout=5)
        self.queue = Queue("stochtrade", connection=self.connection)
        self.timeout = timeout_seconds

    def enqueue(self, run_id: str) -> None:
        self.queue.enqueue(execute_run, str(run_id), self.database_url, self.snapshot_dir, self.ledger_path,
                           job_id=str(run_id), job_timeout=self.timeout, result_ttl=3600)

    def has_job(self, run_id: str) -> bool:
        """True while the job waits or a worker keeps it alive (RQ workers send heartbeats)."""
        from rq.exceptions import NoSuchJobError
        from rq.job import Job, JobStatus
        from rq.registry import StartedJobRegistry

        StartedJobRegistry(queue=self.queue).cleanup()      # jobs without a heartbeat become failed
        try:
            status = Job.fetch(run_id, connection=self.connection).get_status()
        except NoSuchJobError:
            return False
        return status not in (JobStatus.FINISHED, JobStatus.FAILED, JobStatus.STOPPED, JobStatus.CANCELED)


__all__ = ["execute_run", "recover_interrupted", "InlineQueue", "DeferredQueue", "RQQueue", "QUEUED"]
