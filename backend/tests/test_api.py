"""Platform slice: FR-01 (accounts), FR-02-C, FR-15 (jobs), NFR-04-A/B/C/E (security controls)."""

import datetime as dt
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from stochtrade.api.db import RUNNING, Run, sync_engine
from stochtrade.api.jobs import execute_run
from stochtrade.api.main import CSRF_COOKIE, SESSION_COOKIE, create_app
from stochtrade.api.settings import Settings
from stochtrade.data import SnapshotStore, SyntheticProvider

PASSWORD = "correct horse battery"
CONFIG = {"name": "SPY TLT GLD", "symbols": ["SPY", "TLT", "GLD"], "end": "2015-12-31",
          "first_test_year": 2013, "bootstrap_resamples": 100}


@pytest.fixture(scope="module")
def snapshot_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("snapshots")
    SnapshotStore(d).create(SyntheticProvider(seed=5), ["SPY", "TLT", "GLD"], dt.date(2005, 1, 3), dt.date(2015, 12, 31))
    return str(d)


@pytest.fixture()
def settings(tmp_path, snapshot_dir):
    return Settings(database_url=f"sqlite+aiosqlite:///{tmp_path}/app.db", secret="test-secret-not-for-production",
                    snapshot_dir=snapshot_dir, ledger_path=str(tmp_path / "ledger.json"), queue_backend="inline",
                    cookie_secure=False)


def signup(client: TestClient, email: str) -> dict:
    r = client.post("/auth/register", json={"email": email, "password": PASSWORD})
    assert r.status_code == 201, r.text
    r = client.post("/auth/login", data={"username": email, "password": PASSWORD})
    assert r.status_code == 204, r.text
    return {"X-CSRF-Token": client.cookies.get(CSRF_COOKIE)}


def make_experiment(client, h, config=CONFIG) -> str:
    r = client.post("/api/experiments", json={"config": config}, headers=h)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_fr01a_register_sign_in_empty_workspace_and_duplicate_refused(settings):
    with TestClient(create_app(settings)) as c:
        signup(c, "a@example.com")
        assert c.get("/api/workspace").json() == {"email": "a@example.com", "experiments": 0, "runs": 0}
        assert c.post("/auth/register", json={"email": "a@example.com", "password": PASSWORD}).status_code == 400
        assert c.post("/auth/register", json={"email": "b@example.com", "password": "short"}).status_code == 400


def test_fr01b_session_reused_after_sign_out_is_rejected(settings):
    with TestClient(create_app(settings)) as c:
        h = signup(c, "a@example.com")
        old = c.cookies.get(SESSION_COOKIE)
        assert c.post("/auth/logout", headers=h).status_code == 204
        c.cookies.clear()
        c.cookies.set(SESSION_COOKIE, old)
        assert c.get("/api/workspace").status_code == 401


def test_nfr04a_cookie_flags_and_csrf_required(settings):
    with TestClient(create_app(settings)) as c:
        c.post("/auth/register", json={"email": "a@example.com", "password": PASSWORD})
        r = c.post("/auth/login", data={"username": "a@example.com", "password": PASSWORD})
        set_cookie = r.headers.get_list("set-cookie") if hasattr(r.headers, "get_list") else r.headers["set-cookie"]
        session_cookie = next(x for x in set_cookie if x.startswith(SESSION_COOKIE))
        assert "HttpOnly" in session_cookie and "SameSite=lax" in session_cookie.replace("Lax", "lax")
        assert c.post("/api/experiments", json={"config": CONFIG}).status_code == 403          # no CSRF header
        assert c.post("/api/experiments", json={"config": CONFIG},
                      headers={"X-CSRF-Token": "forged"}).status_code == 403
    secure = Settings(**{**settings.__dict__, "cookie_secure": True})
    with TestClient(create_app(secure)) as c:
        c.post("/auth/register", json={"email": "s@example.com", "password": PASSWORD})
        r = c.post("/auth/login", data={"username": "s@example.com", "password": PASSWORD})
        assert any("Secure" in x for x in r.headers.get_list("set-cookie") if x.startswith(SESSION_COOKIE))


def test_fr01c_nfr04b_other_users_resources_return_404(settings):
    app = create_app(settings)
    with TestClient(app) as alice, TestClient(app) as bob:
        ha, hb = signup(alice, "alice@example.com"), signup(bob, "bob@example.com")
        eid = make_experiment(alice, ha)
        run = alice.post(f"/api/experiments/{eid}/runs", headers=ha).json()
        for path in (f"/api/experiments/{eid}", f"/api/runs/{run['id']}", f"/api/runs/{run['id']}/result"):
            r = bob.get(path)
            assert r.status_code == 404 and run["id"] not in r.text and "SPY" not in r.text
        assert bob.post(f"/api/runs/{run['id']}/cancel", headers=hb).status_code == 404
        assert bob.post(f"/api/experiments/{eid}/runs", headers=hb).status_code == 404
        assert bob.put(f"/api/experiments/{eid}", json={"config": CONFIG}, headers=hb).status_code == 404
        assert bob.get("/api/runs").json() == [] and bob.get("/api/experiments").json() == []
        assert alice.get("/api/runs/00000000-0000-0000-0000-000000000000").status_code == 404


def test_fr15a_run_moves_queued_running_completed_with_result(settings):
    with TestClient(create_app(settings)) as c:
        h = signup(c, "a@example.com")
        eid = make_experiment(c, h)
        run = c.post(f"/api/experiments/{eid}/runs", headers=h).json()
        info = c.get(f"/api/runs/{run['id']}").json()
        statuses = [x["status"] for x in info["history"]]
        assert statuses[0] == "Queued" and "Running" in statuses and statuses[-1] == "Completed"
        assert [x["stage"] for x in info["history"] if x["status"] == "Running"][-1] == "bootstrap"
        res = c.get(f"/api/runs/{run['id']}/result").json()
        assert res["config"]["symbols"] == ["SPY", "TLT", "GLD"] and res["snapshot"]["provider"] == "synthetic"
        assert [f["year"] for f in res["folds"]] == [2013, 2014, 2015]
        assert set(res["strategies"]) == {"markov", "B1", "B2", "B3", "B4", "B5"}
        assert res["holdout"]["evaluated"] is False


def test_fr02c_editing_experiment_does_not_change_existing_run(settings):
    with TestClient(create_app(settings)) as c:
        h = signup(c, "a@example.com")
        eid = make_experiment(c, h)
        run = c.post(f"/api/experiments/{eid}/runs", headers=h).json()
        c.put(f"/api/experiments/{eid}", json={"config": {**CONFIG, "categories": 2}}, headers=h)
        assert c.get(f"/api/runs/{run['id']}/result").json()["config"]["categories"] == 3
        assert c.get(f"/api/experiments/{eid}").json()["config"]["categories"] == 2


def test_fr15b_nfr04e_limits_and_cancellation(settings):
    deferred = Settings(**{**settings.__dict__, "queue_backend": "deferred"})
    app = create_app(deferred)
    with TestClient(app) as c:
        h = signup(c, "a@example.com")
        eid = make_experiment(c, h)
        r1 = c.post(f"/api/experiments/{eid}/runs", headers=h).json()
        r2 = c.post(f"/api/experiments/{eid}/runs", headers=h).json()
        assert c.post(f"/api/experiments/{eid}/runs", headers=h).status_code == 429     # two active runs per user
        cancelled = c.post(f"/api/runs/{r1['id']}/cancel", headers=h).json()
        assert cancelled["status"] == "Cancelled"
        assert app.state.queue.drain() == ["Cancelled", "Completed"]                     # the cancelled job never runs
        assert c.get(f"/api/runs/{r2['id']}").json()["status"] == "Completed"
        assert c.post(f"/api/runs/{r2['id']}/cancel", headers=h).status_code == 409


def test_cancellation_takes_effect_between_stages(settings):
    deferred = Settings(**{**settings.__dict__, "queue_backend": "deferred"})
    app = create_app(deferred)
    with TestClient(app) as c:
        h = signup(c, "a@example.com")
        run = c.post(f"/api/experiments/{make_experiment(c, h)}/runs", headers=h).json()
        with Session(sync_engine(deferred.sync_database_url)) as s:   # simulate: job already running
            s.execute(update(Run).values(status=RUNNING))
            s.commit()
        assert c.post(f"/api/runs/{run['id']}/cancel", headers=h).status_code == 200   # request accepted while running
        with Session(sync_engine(deferred.sync_database_url)) as s:
            s.execute(update(Run).values(status="Queued"))           # let the worker pick it up
            s.commit()
        assert execute_run(run["id"], deferred.sync_database_url, deferred.snapshot_dir) == "Cancelled"


def test_fr15c_interrupted_run_marked_failed_and_rerun_is_linked(settings):
    deferred = Settings(**{**settings.__dict__, "queue_backend": "deferred"})
    with TestClient(create_app(deferred)) as c:
        h = signup(c, "a@example.com")
        run = c.post(f"/api/experiments/{make_experiment(c, h)}/runs", headers=h).json()
    with Session(sync_engine(deferred.sync_database_url)) as s:     # the server stops while the job runs
        s.execute(update(Run).values(status=RUNNING, stage="fitting"))
        s.commit()
    app = create_app(deferred)                                        # restart
    with TestClient(app) as c:
        c.post("/auth/login", data={"username": "a@example.com", "password": PASSWORD})
        h = {"X-CSRF-Token": c.cookies.get(CSRF_COOKIE)}
        info = c.get(f"/api/runs/{run['id']}").json()
        assert info["status"] == "Failed" and info["reason"] == "interrupted"
        new = c.post(f"/api/runs/{run['id']}/rerun", headers=h).json()
        assert new["parent_run_id"] == run["id"] and new["status"] == "Queued"
        app.state.queue.drain()
        assert c.get(f"/api/runs/{new['id']}").json()["status"] == "Completed"


def test_nfr04c_validation_and_stored_as_text(settings):
    with TestClient(create_app(settings)) as c:
        h = signup(c, "a@example.com")
        evil = "x'); DROP TABLE run; --"
        eid = make_experiment(c, h, {**CONFIG, "name": evil})
        assert c.get(f"/api/experiments/{eid}").json()["name"] == evil
        for bad in ({**CONFIG, "symbols": ["SPY", "NOPE"]}, {**CONFIG, "period": 64}, {**CONFIG, "name": "x" * 500},
                    {**CONFIG, "unknown_field": 1}):
            r = c.post("/api/experiments", json={"config": bad}, headers=h)
            assert r.status_code == 422, bad
        raw = json.dumps({"config": {**CONFIG, "risk_free": float("nan")}})
        r = c.post("/api/experiments", content=raw, headers={**h, "content-type": "application/json"})
        assert r.status_code == 422 and r.json()["detail"][0]["field"] == "config.risk_free"
        r = c.post("/api/experiments", json={"config": {**CONFIG, "period": 64, "order": 0}}, headers=h)
        assert {d["field"] for d in r.json()["detail"]} == {"config.period", "config.order"}   # one message per field
        assert c.post("/api/experiments", content="x" * 10, headers={**h, "content-type": "application/json"}).status_code == 422


def test_failed_run_has_readable_reason(settings, tmp_path):
    empty = Settings(**{**settings.__dict__, "snapshot_dir": str(tmp_path / "none")})
    with TestClient(create_app(empty)) as c:
        h = signup(c, "a@example.com")
        run = c.post(f"/api/experiments/{make_experiment(c, h)}/runs", headers=h).json()
        info = c.get(f"/api/runs/{run['id']}").json()
        assert info["status"] == "Failed" and "no data snapshot" in info["reason"]
        assert c.get(f"/api/runs/{run['id']}/result").status_code == 409


def test_preview_endpoint(settings):
    with TestClient(create_app(settings)) as c:
        h = signup(c, "a@example.com")
        r = c.post("/api/preview", json={"config": CONFIG}, headers=h).json()
        assert r["contexts"] == 27 and r["next_states"] == 27 and r["warning"] is False
        assert c.get("/api/health").json()["status"] == "ok"


def test_fr15c_restart_leaves_a_live_job_alone_and_a_closed_run_stays_closed(settings, monkeypatch):
    from stochtrade.api import jobs

    deferred = Settings(**{**settings.__dict__, "queue_backend": "deferred"})
    with TestClient(create_app(deferred)) as c:
        h = signup(c, "a@example.com")
        run = c.post(f"/api/experiments/{make_experiment(c, h)}/runs", headers=h).json()
    url = deferred.sync_database_url
    with Session(sync_engine(url)) as s:
        s.execute(update(Run).values(status=RUNNING, stage="fitting"))
        s.commit()
    assert jobs.recover_interrupted(url, is_live=lambda rid: rid == run["id"]) == 0     # a worker still has it
    real = jobs.run_experiment

    def closed_meanwhile(*args, **kwargs):
        assert jobs.recover_interrupted(url) == 1                                       # nobody has it: Failed
        return real(*args, **kwargs)

    monkeypatch.setattr(jobs, "run_experiment", closed_meanwhile)
    assert jobs.execute_run(run["id"], url, deferred.snapshot_dir) == "Failed"          # not back to Completed
    with TestClient(create_app(deferred)) as c:
        c.post("/auth/login", data={"username": "a@example.com", "password": PASSWORD})
        info = c.get(f"/api/runs/{run['id']}").json()
        assert info["reason"] == "interrupted" and not info["has_result"]
