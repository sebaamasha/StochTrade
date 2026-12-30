"""FastAPI application: accounts (FastAPI Users), private workspaces, experiments, runs (FR-01, FR-02, FR-15).

Security controls of the MVP (SRS Section 4.1): HttpOnly, Secure, SameSite=Lax session cookies with
server-side sessions (NFR-04-A), a double-submit CSRF token on every state-changing request
(NFR-04-A), ownership checked on the server with 404 for other users' resources (NFR-04-B), validated
inputs and ORM queries (NFR-04-C), secrets from the environment (NFR-04-D), and job limits (NFR-04-E).
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import uuid
from contextlib import asynccontextmanager, suppress
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi_users import BaseUserManager, FastAPIUsers, InvalidPasswordException, UUIDIDMixin, schemas
from fastapi_users.authentication import AuthenticationBackend, CookieTransport
from fastapi_users.authentication.strategy.db import DatabaseStrategy
from fastapi_users_db_sqlalchemy import SQLAlchemyUserDatabase
from fastapi_users_db_sqlalchemy.access_token import SQLAlchemyAccessTokenDatabase
from pydantic import BaseModel, ValidationError
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.middleware.base import BaseHTTPMiddleware

from .. import __version__
from ..config import ExperimentConfig, feasibility
from ..data import SnapshotStore, build_panel, xnys_sessions
from .db import (ACTIVE, CANCELLED, FAILED, QUEUED, AccessToken, Base, Experiment, Run,
                 SubmissionLock, User, async_engine, async_sessions)
from .jobs import DeferredQueue, InlineQueue, RQQueue, recover_interrupted
from .settings import Settings

log = logging.getLogger("stochtrade")

SESSION_COOKIE = "stochtrade_session"
CSRF_COOKIE = "stochtrade_csrf"
CSRF_HEADER = "x-csrf-token"
CSRF_EXEMPT = {"/auth/login", "/auth/register"}


class UserRead(schemas.BaseUser[uuid.UUID]):
    pass


class UserCreate(schemas.BaseUserCreate):
    pass


class ExperimentIn(BaseModel):
    config: ExperimentConfig


class RunOut(BaseModel):
    id: uuid.UUID
    experiment_id: uuid.UUID
    status: str
    stage: str
    reason: str | None
    config_hash: str
    parent_run_id: uuid.UUID | None
    history: list[dict]
    has_result: bool
    updated_at: str


def run_out(r: Run) -> RunOut:
    return RunOut(id=r.id, experiment_id=r.experiment_id, status=r.status, stage=r.stage, reason=r.reason,
                  config_hash=r.config_hash, parent_run_id=r.parent_run_id, history=r.history or [],
                  has_result=r.result is not None, updated_at=r.updated_at.isoformat())


class CSRFMiddleware(BaseHTTPMiddleware):
    """Double-submit token: state-changing requests must echo the CSRF cookie in the X-CSRF-Token header."""

    def __init__(self, app, secure: bool, max_age: int):
        super().__init__(app)
        self.secure, self.max_age = secure, max_age

    async def dispatch(self, request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.url.path not in CSRF_EXEMPT:
            cookie = request.cookies.get(CSRF_COOKIE, "")
            header = request.headers.get(CSRF_HEADER, "")
            if not cookie or not header or not secrets.compare_digest(cookie, header):
                return JSONResponse({"detail": "CSRF token missing or invalid"}, status_code=403)
        response = await call_next(request)
        if request.url.path == "/auth/login" and response.status_code in (200, 204):
            response.set_cookie(CSRF_COOKIE, secrets.token_urlsafe(32), max_age=self.max_age,
                                secure=self.secure, httponly=False, samesite="lax")
        if request.url.path == "/auth/logout":
            response.delete_cookie(CSRF_COOKIE)
        return response


def create_app(settings: Settings | None = None, queue=None) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = async_engine(settings.database_url)
    sessions = async_sessions(engine)
    if queue is None:
        queue = {
            "inline": lambda: InlineQueue(settings.sync_database_url, settings.snapshot_dir, settings.ledger_path),
            "deferred": lambda: DeferredQueue(settings.sync_database_url, settings.snapshot_dir, settings.ledger_path),
            "rq": lambda: RQQueue(settings.sync_database_url, settings.snapshot_dir, settings.redis_url,
                                  timeout_seconds=settings.job_timeout_seconds, ledger_path=settings.ledger_path),
        }[settings.queue_backend]()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with sessions() as s:
            if await s.get(SubmissionLock, 1) is None:
                s.add(SubmissionLock(id=1, submissions=0))
                with suppress(IntegrityError):              # another server process created it first
                    await s.commit()
        await recover()
        # A separate worker can die while the API stays up, so its runs are also checked regularly.
        watcher = asyncio.create_task(watch_runs()) if queue.external else None
        yield
        if watcher:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher
        await engine.dispose()

    async def recover():
        await run_in_threadpool(recover_interrupted, settings.sync_database_url, queue)

    async def watch_runs():
        while True:
            await asyncio.sleep(settings.recovery_seconds)
            try:
                await recover()
            except Exception:                               # e.g. the database is busy: try again next time
                log.exception("the check of unfinished runs failed")

    app = FastAPI(title="StochTrade POC API", version=__version__, lifespan=lifespan)
    app.state.settings, app.state.queue = settings, queue

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # One message per invalid field (FR-02). The rejected input is not echoed back: it may be
        # non-finite (NaN cannot be encoded as JSON) and repeating user input is unnecessary.
        # The same holds for names of unknown fields and for library messages that quote the input.
        detail = []
        for e in exc.errors():
            loc, msg = list(e.get("loc", ()))[1:], e.get("msg")
            if e.get("type") == "extra_forbidden":
                loc, msg = loc[:-1], "Unknown fields are not permitted"
            elif loc[-1:] == ["email"] and e.get("type") == "value_error":
                msg = "Not a valid email address"
            elif e.get("type") == "uuid_parsing":
                msg = "Not a valid identifier"
            detail.append({"field": ".".join(str(x) for x in loc) or "body", "msg": msg, "type": e.get("type")})
        return JSONResponse({"detail": detail}, status_code=422)
    app.add_middleware(CSRFMiddleware, secure=settings.cookie_secure, max_age=settings.session_seconds)

    async def get_session():
        async with sessions() as s:
            yield s

    async def get_user_db(session: AsyncSession = Depends(get_session)):
        yield SQLAlchemyUserDatabase(session, User)

    async def get_token_db(session: AsyncSession = Depends(get_session)):
        yield SQLAlchemyAccessTokenDatabase(session, AccessToken)

    class UserManager(UUIDIDMixin, BaseUserManager[User, uuid.UUID]):
        reset_password_token_secret = settings.secret
        verification_token_secret = settings.secret

        async def validate_password(self, password: str, user: Any) -> None:
            if len(password) < 8:
                raise InvalidPasswordException(reason="Password must have at least 8 characters")

    async def get_user_manager(user_db=Depends(get_user_db)):
        yield UserManager(user_db)

    def get_strategy(token_db=Depends(get_token_db)) -> DatabaseStrategy:
        return DatabaseStrategy(token_db, lifetime_seconds=settings.session_seconds)

    transport = CookieTransport(cookie_name=SESSION_COOKIE, cookie_max_age=settings.session_seconds,
                                cookie_secure=settings.cookie_secure, cookie_httponly=True,
                                cookie_samesite="lax")
    backend = AuthenticationBackend(name="cookie", transport=transport, get_strategy=get_strategy)
    users = FastAPIUsers[User, uuid.UUID](get_user_manager, [backend])
    current_user = users.current_user(active=True)
    app.include_router(users.get_auth_router(backend), prefix="/auth", tags=["auth"])
    app.include_router(users.get_register_router(UserRead, UserCreate), prefix="/auth", tags=["auth"])

    # ------------------------------------------------------------------ helpers
    def field_error(field: str, msg: str) -> HTTPException:
        """422 in the same form as the validation errors of FR-02."""
        return HTTPException(422, [{"field": field, "msg": msg, "type": "value_error"}])

    def resolve_snapshot(cfg: ExperimentConfig) -> str | None:
        """The snapshot the configuration names, or the latest one (None when there is no snapshot yet)."""
        store = SnapshotStore(settings.snapshot_dir)
        if cfg.snapshot_id is None:
            return store.latest()
        if not store.exists(cfg.snapshot_id):
            raise field_error("config.snapshot_id", "This data snapshot does not exist")
        return cfg.snapshot_id

    async def own_experiment(session: AsyncSession, eid: uuid.UUID, user: User) -> Experiment:
        exp = await session.get(Experiment, eid)
        if exp is None or exp.owner_id != user.id:      # same answer for missing and foreign (NFR-04-B)
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
        return exp

    async def own_run(session: AsyncSession, rid: uuid.UUID, user: User) -> Run:
        run = await session.get(Run, rid)
        if run is None or run.owner_id != user.id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
        return run

    async def submit(session: AsyncSession, user: User, exp: Experiment, parent: uuid.UUID | None = None,
                     config: dict | None = None) -> Run:
        try:
            cfg = ExperimentConfig(**(config if config is not None else exp.config))
        except ValidationError:                             # saved under earlier limits
            raise field_error("config", "The saved configuration is outside the allowed limits; edit the "
                                        "experiment and save it again") from None
        # The run names its snapshot from now on: a refresh while it waits must not change its data (FR-03-B).
        sid = await run_in_threadpool(resolve_snapshot, cfg)
        cfg = cfg.model_copy(update={"snapshot_id": sid})
        # Concurrent submissions wait here until the previous one is committed, so each count is up to date.
        await session.execute(update(SubmissionLock).where(SubmissionLock.id == 1)
                              .values(submissions=SubmissionLock.submissions + 1))
        mine = await session.scalar(select(func.count()).select_from(Run).where(
            Run.owner_id == user.id, Run.status.in_(ACTIVE)))
        total = await session.scalar(select(func.count()).select_from(Run).where(Run.status.in_(ACTIVE)))
        if mine >= settings.max_active_runs_per_user or total >= settings.max_active_runs_total:
            await session.rollback()
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many active runs; wait for one to finish")
        run = Run(owner_id=user.id, experiment_id=exp.id, config=cfg.model_dump(mode="json"),
                  config_hash=cfg.config_hash(), parent_run_id=parent)
        run.mark(QUEUED, "queued")
        session.add(run)
        await session.commit()
        try:
            await run_in_threadpool(app.state.queue.enqueue, str(run.id))
        except Exception as exc:                            # e.g. Redis is down: do not leave the run Queued
            log.error("run %s could not be queued: %s", run.id, type(exc).__name__)
            await session.refresh(run)
            if run.status == QUEUED:
                run.mark(FAILED, "failed", "the job queue is unavailable; start the run again later")
                await session.commit()
                raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                                    "The job queue is unavailable; the run was not started") from None
        await session.refresh(run)
        return run

    # ------------------------------------------------------------------ routes
    @app.get("/api/health", tags=["system"])
    async def health():
        return {"status": "ok", "version": __version__}

    @app.get("/api/workspace", tags=["workspace"])
    async def workspace(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
        n_exp = await session.scalar(select(func.count()).select_from(Experiment).where(Experiment.owner_id == user.id))
        n_run = await session.scalar(select(func.count()).select_from(Run).where(Run.owner_id == user.id))
        return {"email": user.email, "experiments": n_exp, "runs": n_run}

    @app.post("/api/preview", tags=["experiments"])
    async def preview(body: ExperimentIn, user: User = Depends(current_user)):
        cfg = body.config
        sid = await run_in_threadpool(resolve_snapshot, cfg)

        def count_sessions() -> int:
            """Valid sessions of the experiment's own history; without a snapshot, the exchange calendar."""
            if sid is None:
                return len(xnys_sessions(cfg.start, cfg.end))
            prices = SnapshotStore(settings.snapshot_dir).get(sid).prices
            try:
                return int(build_panel(prices, cfg.symbols, end=cfg.end, start=cfg.start).valid.sum())
            except ValueError:
                raise field_error("config", "The snapshot has no common prices for these assets and dates") from None

        return {"snapshot_id": sid, **feasibility(cfg, await run_in_threadpool(count_sessions))}

    @app.post("/api/experiments", status_code=201, tags=["experiments"])
    async def create_experiment(body: ExperimentIn, user: User = Depends(current_user),
                                session: AsyncSession = Depends(get_session)):
        exp = Experiment(owner_id=user.id, name=body.config.name, config=body.config.model_dump(mode="json"))
        session.add(exp)
        await session.commit()
        return {"id": str(exp.id), "name": exp.name, "config": exp.config}

    @app.get("/api/experiments", tags=["experiments"])
    async def list_experiments(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
        rows = (await session.scalars(select(Experiment).where(Experiment.owner_id == user.id)
                                      .order_by(Experiment.created_at))).all()
        return [{"id": str(e.id), "name": e.name} for e in rows]

    @app.get("/api/experiments/{eid}", tags=["experiments"])
    async def get_experiment(eid: uuid.UUID, user: User = Depends(current_user),
                             session: AsyncSession = Depends(get_session)):
        exp = await own_experiment(session, eid, user)
        return {"id": str(exp.id), "name": exp.name, "config": exp.config}

    @app.put("/api/experiments/{eid}", tags=["experiments"])
    async def update_experiment(eid: uuid.UUID, body: ExperimentIn, user: User = Depends(current_user),
                                session: AsyncSession = Depends(get_session)):
        exp = await own_experiment(session, eid, user)
        exp.config, exp.name = body.config.model_dump(mode="json"), body.config.name
        await session.commit()
        return {"id": str(exp.id), "name": exp.name, "config": exp.config}

    @app.post("/api/experiments/{eid}/runs", status_code=202, response_model=RunOut, tags=["runs"])
    async def create_run(eid: uuid.UUID, user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
        exp = await own_experiment(session, eid, user)
        return run_out(await submit(session, user, exp))

    @app.get("/api/runs", tags=["runs"])
    async def list_runs(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
        rows = (await session.scalars(select(Run).where(Run.owner_id == user.id).order_by(Run.created_at))).all()
        return [run_out(r) for r in rows]

    @app.get("/api/runs/{rid}", response_model=RunOut, tags=["runs"])
    async def get_run(rid: uuid.UUID, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
        run = await own_run(session, rid, user)
        await session.refresh(run)
        return run_out(run)

    @app.get("/api/runs/{rid}/result", tags=["runs"])
    async def get_result(rid: uuid.UUID, user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
        run = await own_run(session, rid, user)
        await session.refresh(run)
        if run.result is None:
            raise HTTPException(status.HTTP_409_CONFLICT, f"Run is {run.status}; no result")
        return run.result

    @app.post("/api/runs/{rid}/cancel", response_model=RunOut, tags=["runs"])
    async def cancel_run(rid: uuid.UUID, user: User = Depends(current_user),
                         session: AsyncSession = Depends(get_session)):
        run = await own_run(session, rid, user)
        if run.status == QUEUED:
            run.cancel_requested = True
            run.mark(CANCELLED, "cancelled", "cancelled by owner before start")
        elif run.status in ACTIVE:
            run.cancel_requested = True                 # takes effect between stages (FR-15)
        else:
            raise HTTPException(status.HTTP_409_CONFLICT, f"Run is already {run.status}")
        await session.commit()
        return run_out(run)

    @app.post("/api/runs/{rid}/rerun", status_code=202, response_model=RunOut, tags=["runs"])
    async def rerun(rid: uuid.UUID, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
        run = await own_run(session, rid, user)
        if run.status not in (FAILED, CANCELLED):
            raise HTTPException(status.HTTP_409_CONFLICT, "Only failed or cancelled runs can be started again")
        exp = await own_experiment(session, run.experiment_id, user)
        new = await submit(session, user, exp, parent=run.id, config=run.config)  # same immutable config
        return run_out(new)

    return app


def app_from_env() -> FastAPI:  # uvicorn "stochtrade.api.main:app_from_env" --factory
    return create_app(Settings.from_env())
