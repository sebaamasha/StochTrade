"""The production queue (RQ + Redis, SRS Section 2.7) runs the same job function.

Locally Redis is replaced by fakeredis; in CI a real Redis service is used when REDIS_URL is set.
"""

import datetime as dt
import os
import uuid

from sqlalchemy.orm import Session

from stochtrade.api.db import Base, Experiment, Run, User, sync_engine
from stochtrade.api import jobs
from stochtrade.api.jobs import RQQueue
from stochtrade.config import ExperimentConfig
from stochtrade.data import SnapshotStore, SyntheticProvider
from stochtrade.pipeline import run_experiment


def _connection():
    url = os.environ.get("REDIS_URL")
    if url:
        from redis import Redis
        return Redis.from_url(url)
    import fakeredis
    return fakeredis.FakeStrictRedis()


def test_rq_worker_executes_a_queued_run(tmp_path, monkeypatch):
    from rq import SimpleWorker

    snaps = tmp_path / "snaps"
    SnapshotStore(snaps).create(SyntheticProvider(seed=9), ["SPY", "TLT"], dt.date(2005, 1, 3), dt.date(2014, 12, 31))
    url = f"sqlite:///{tmp_path}/q.db"
    engine = sync_engine(url)
    Base.metadata.create_all(engine)
    cfg = ExperimentConfig(end=dt.date(2014, 12, 31), bootstrap_resamples=100)
    with Session(engine) as s:
        user = User(id=uuid.uuid4(), email="w@example.com", hashed_password="x", is_active=True,
                    is_superuser=False, is_verified=True)
        exp = Experiment(id=uuid.uuid4(), owner_id=user.id, name="rq", config=cfg.model_dump(mode="json"))
        run = Run(owner_id=user.id, experiment_id=exp.id, config=cfg.model_dump(mode="json"),
                  config_hash=cfg.config_hash())
        run.mark("Queued", "queued")
        s.add_all([user, exp, run])
        s.commit()
        rid = str(run.id)
    conn = _connection()
    q = RQQueue(url, str(snaps), connection=conn)
    q.queue.empty()
    q.enqueue(rid)
    assert not q.is_live(rid)                                # queued, not started
    seen = {}

    def restart_api_meanwhile(*args, **kwargs):              # the API restarts while the worker computes
        seen["live"], seen["failed"] = q.is_live(rid), jobs.recover_interrupted(url, q.is_live)
        return run_experiment(*args, **kwargs)

    monkeypatch.setattr(jobs, "run_experiment", restart_api_meanwhile)
    SimpleWorker([q.queue], connection=conn).work(burst=True)
    assert seen == {"live": True, "failed": 0} and not q.is_live(rid)
    with Session(engine) as s:
        done = s.get(Run, uuid.UUID(rid))
        assert done.status == "Completed", done.reason
        assert done.result["folds"][0]["year"] == 2013
