"""Regression tests of the independent review, API and jobs. Each failed before its fix (synthetic prices only)."""

import asyncio
import datetime as dt
import time
import uuid

import fakeredis
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from stochtrade.api import jobs
from stochtrade.api.db import QUEUED, RUNNING, Run, sync_engine
from stochtrade.api.jobs import RQQueue
from stochtrade.api.main import CSRF_COOKIE, create_app
from stochtrade.api.settings import Settings
from stochtrade.data import SnapshotStore, SyntheticProvider
from stochtrade.pipeline import run_experiment

PASSWORD = "correct horse battery"
CONFIG = {"symbols": ["SPY", "TLT"], "start": "2005-01-03", "end": "2009-12-31", "first_test_year": 2009,
          "bootstrap_resamples": 500}


@pytest.fixture(scope="module")
def snapshot_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("snapshots")
    SnapshotStore(d).create(SyntheticProvider(seed=5), ["SPY", "TLT"], dt.date(2005, 1, 3), dt.date(2009, 12, 31))
    return str(d)


@pytest.fixture()
def settings(tmp_path, snapshot_dir):
    return Settings(database_url=f"sqlite+aiosqlite:///{tmp_path}/app.db", secret="test-secret-not-for-production",
                    snapshot_dir=snapshot_dir, ledger_path=str(tmp_path / "ledger.json"), queue_backend="deferred",
                    cookie_secure=False)


def signup(client, email="a@example.com") -> dict:
    assert client.post("/auth/register", json={"email": email, "password": PASSWORD}).status_code == 201
    return login(client, email)


def login(client, email="a@example.com") -> dict:
    assert client.post("/auth/login", data={"username": email, "password": PASSWORD}).status_code == 204
    return {"X-CSRF-Token": client.cookies.get(CSRF_COOKIE)}


def make_experiment(client, h, **changes) -> str:
    r = client.post("/api/experiments", json={"config": {**CONFIG, **changes}}, headers=h)
    assert r.status_code == 201, r.text
    return r.json()["id"]


# ------------------------------------------------------------------ M2: the start date limits the data
def test_m2_start_date_limits_the_run(settings):
    app = create_app(settings)
    with TestClient(app) as c:
        h = signup(c)
        run = c.post(f"/api/experiments/{make_experiment(c, h, start='2007-01-03')}/runs", headers=h).json()
        assert app.state.queue.drain() == ["Completed"]
        res = c.get(f"/api/runs/{run['id']}/result").json()
        assert res["data"]["first_session"] == "2007-01-03"
        assert res["folds"][0]["train_first"] >= "2007-01-03"


def test_m2_dates_limit_the_preview(settings, tmp_path):
    with TestClient(create_app(settings)) as c:
        h = signup(c)
        def periods(**changes):
            return c.post("/api/preview", json={"config": {**CONFIG, **changes}}, headers=h).json()["periods"]
        assert periods() == 1259                                  # NYSE sessions 2005-2009
        assert periods(start="2009-01-02") == 252
        assert periods(end="2005-12-30") == 252
    empty = Settings(**{**settings.__dict__, "snapshot_dir": str(tmp_path / "none")})
    with TestClient(create_app(empty)) as c:                      # no snapshot yet: the exchange calendar is used
        h = login(c)
        r = c.post("/api/preview", json={"config": {**CONFIG, "start": "2009-01-02"}}, headers=h).json()
        assert r["snapshot_id"] is None and r["periods"] == 252


# ------------------------------------------------------------------ M6: Redis fails
def runs_in_db(settings) -> list[Run]:
    with Session(sync_engine(settings.sync_database_url)) as s:
        return list(s.query(Run).order_by(Run.created_at))


def set_run(settings, rid, **values):
    with Session(sync_engine(settings.sync_database_url)) as s:
        s.query(Run).filter(Run.id == uuid.UUID(rid)).update(values)
        s.commit()


def rq_queue(settings, connection=None):
    return RQQueue(settings.sync_database_url, settings.snapshot_dir, connection=connection or fakeredis.FakeStrictRedis())


def test_m6_redis_down_leaves_no_queued_run(settings):
    down = RQQueue(settings.sync_database_url, settings.snapshot_dir, "redis://127.0.0.1:1/0")   # nothing listens there
    with TestClient(create_app(settings, queue=down), raise_server_exceptions=False) as c:        # and the API starts
        h = signup(c)
        eid = make_experiment(c, h)
        for _ in range(3):                                        # failed submissions do not use up the limit of 2
            r = c.post(f"/api/experiments/{eid}/runs", headers=h)
            assert r.status_code == 503 and "queue" in r.json()["detail"]
        assert {x["status"] for x in c.get("/api/runs").json()} == {"Failed"}
        assert "queue" in c.get("/api/runs").json()[0]["reason"]


def test_m6_job_lost_by_redis_does_not_stay_queued(settings):
    queue = rq_queue(settings)
    with TestClient(create_app(settings, queue=queue)) as c:
        h = signup(c)
        eid = make_experiment(c, h)
        lost, kept = (c.post(f"/api/experiments/{eid}/runs", headers=h).json()["id"] for _ in range(2))
    old = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=10)
    for rid in (lost, kept):
        set_run(settings, rid, updated_at=old)
    queue.queue.remove(lost)
    for key in queue.connection.keys(f"rq:job:{lost}*"):
        queue.connection.delete(key)
    with TestClient(create_app(settings, queue=queue)):
        assert {str(r.id): r.status for r in runs_in_db(settings)} == {lost: "Failed", kept: "Queued"}


# ------------------------------------------------------------------ M7: restart while a worker is running
def test_m7_api_restart_does_not_fail_a_run_of_a_live_worker(settings, monkeypatch):
    from rq import SimpleWorker
    queue, seen = rq_queue(settings), []
    with TestClient(create_app(settings, queue=queue)) as c:
        h = signup(c)
        rid = c.post(f"/api/experiments/{make_experiment(c, h)}/runs", headers=h).json()["id"]

    def restart_api_meanwhile(*args, **kw):
        with TestClient(create_app(settings, queue=queue)):       # the API restarts, the worker does not
            seen.append(runs_in_db(settings)[0].status)
        return run_experiment(*args, **kw)

    monkeypatch.setattr(jobs, "run_experiment", restart_api_meanwhile)
    SimpleWorker([queue.queue], connection=queue.connection).work(burst=True)
    assert seen == ["Running"]
    run = runs_in_db(settings)[0]
    assert run.status == "Completed" and all(x["status"] != "Failed" for x in run.history), run.reason
    assert str(run.id) == rid


def test_m7_run_of_a_dead_worker_is_marked_interrupted_without_a_restart(settings):
    quick = Settings(**{**settings.__dict__, "recovery_seconds": 0.1})
    queue = rq_queue(quick)
    with TestClient(create_app(quick, queue=queue)) as c:
        h = signup(c)
        rid = c.post(f"/api/experiments/{make_experiment(c, h)}/runs", headers=h).json()["id"]
        set_run(quick, rid, status=RUNNING)
        queue.queue.fetch_job(rid).set_status("failed")           # what RQ records when the worker process dies
        for _ in range(100):
            info = c.get(f"/api/runs/{rid}").json()
            if info["status"] == "Failed":
                break
            time.sleep(0.1)
        assert info["status"] == "Failed" and info["reason"] == "interrupted"


def test_m7_a_run_already_marked_failed_is_not_revived(settings, monkeypatch):
    app = create_app(settings)
    with TestClient(app) as c:
        h = signup(c)
        rid = c.post(f"/api/experiments/{make_experiment(c, h)}/runs", headers=h).json()["id"]
        def failed_meanwhile(*args, **kw):
            set_run(settings, rid, status="Failed", reason="interrupted")
            return run_experiment(*args, **kw)
        monkeypatch.setattr(jobs, "run_experiment", failed_meanwhile)
        app.state.queue.drain()
        info = c.get(f"/api/runs/{rid}").json()
        assert info["status"] == "Failed" and not info["has_result"]
        assert jobs.execute_run(rid, settings.sync_database_url, settings.snapshot_dir) == "Failed"   # delivered twice


# ------------------------------------------------------------------ M8: the limit under concurrent requests
def test_m8_per_user_limit_holds_under_concurrent_requests(settings):
    app = create_app(settings)
    with TestClient(app) as c:
        h = signup(c)
        eid = make_experiment(c, h)
        cookies = dict(c.cookies)

    async def submit_together(n):
        import httpx
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver",
                                         cookies=cookies, headers=h, timeout=60) as client:
                return await asyncio.gather(*(client.post(f"/api/experiments/{eid}/runs") for _ in range(n)))

    codes = sorted(r.status_code for r in asyncio.run(submit_together(8)))
    assert codes == [202, 202] + [429] * 6
    assert sum(r.status == QUEUED for r in runs_in_db(settings)) == 2


# ------------------------------------------------------------------ minor findings
def test_snapshot_is_fixed_when_the_run_is_submitted(settings, tmp_path):
    own = Settings(**{**settings.__dict__, "snapshot_dir": str(tmp_path / "snaps")})
    store, dates = SnapshotStore(own.snapshot_dir), (dt.date(2005, 1, 3), dt.date(2009, 12, 31))
    first = store.create(SyntheticProvider(seed=1), ["SPY", "TLT"], *dates)
    app = create_app(own)
    with TestClient(app) as c:
        h = signup(c)
        eid = make_experiment(c, h)
        rid = c.post(f"/api/experiments/{eid}/runs", headers=h).json()["id"]
        store.create(SyntheticProvider(seed=2), ["SPY", "TLT"], *dates)          # refreshed while the run waits
        assert app.state.queue.drain() == ["Completed"]
        res = c.get(f"/api/runs/{rid}/result").json()
        assert res["snapshot"]["id"] == res["config"]["snapshot_id"] == first.id
        assert c.get(f"/api/experiments/{eid}").json()["config"]["snapshot_id"] is None   # the draft still follows the latest


def test_unknown_snapshot_is_a_client_error(settings):
    with TestClient(create_app(settings), raise_server_exceptions=False) as c:
        h = signup(c)
        bad = {**CONFIG, "snapshot_id": "snap-does-not-exist"}
        eid = make_experiment(c, h, snapshot_id=bad["snapshot_id"])
        for r in (c.post("/api/preview", json={"config": bad}, headers=h), c.post(f"/api/experiments/{eid}/runs", headers=h)):
            assert r.status_code == 422 and r.json()["detail"][0]["field"] == "config.snapshot_id"
            assert "does-not-exist" not in r.text
        assert c.get("/api/runs").json() == []                    # no run is created
        r = c.post("/api/preview", json={"config": {**CONFIG, "symbols": ["SPY", "GLD"]}}, headers=h)   # GLD not in it
        assert r.status_code == 422 and r.json()["detail"][0]["field"] == "config"


def test_validation_messages_do_not_repeat_the_input(settings):
    evil = "<img src=x>"
    with TestClient(create_app(settings)) as c:
        r = c.post("/auth/register", json={"email": f"a{evil}@b.com", "password": PASSWORD})
        assert r.status_code == 422 and r.json()["detail"][0]["field"] == "email"
        assert "<" not in r.text
        h = signup(c)
        for change in ({"symbols": ["SPY", evil]}, {evil: 1}, {"period": evil}, {"start": evil}, {"estimator": evil},
                       {"snapshot_id": evil}):
            r = c.post("/api/experiments", json={"config": {**CONFIG, **change}}, headers=h)
            assert r.status_code == 422, change
            assert "img" not in r.text.lower(), r.text
        assert "z" not in c.get("/api/runs/zzz").json()["detail"][0]["msg"].replace("zero", "")
