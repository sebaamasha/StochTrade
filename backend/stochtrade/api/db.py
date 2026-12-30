"""Database models: users and sessions (FastAPI Users), experiments and runs (FR-01, FR-02, FR-15)."""

from __future__ import annotations

import datetime as dt
import uuid

from fastapi_users_db_sqlalchemy import SQLAlchemyBaseUserTableUUID
from fastapi_users_db_sqlalchemy.access_token import SQLAlchemyBaseAccessTokenTableUUID
from fastapi_users_db_sqlalchemy.generics import GUID
from sqlalchemy import JSON, BigInteger, Boolean, DateTime, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED = "Queued", "Running", "Completed", "Failed", "Cancelled"
ACTIVE = (QUEUED, RUNNING)


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class User(SQLAlchemyBaseUserTableUUID, Base):
    pass


class AccessToken(SQLAlchemyBaseAccessTokenTableUUID, Base):
    """Server-side session: sign-out deletes it, so a reused cookie is rejected (FR-01-B)."""


class Experiment(Base):
    __tablename__ = "experiment"
    id: Mapped[uuid.UUID] = mapped_column(GUID, primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(GUID, ForeignKey("user.id", ondelete="cascade"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    config: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class SubmissionLock(Base):
    """One row that every submission updates first, so that submissions take their turn (NFR-04-E).

    The database holds the lock until commit, also between several server processes.
    """

    __tablename__ = "submission_lock"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    submissions: Mapped[int] = mapped_column(BigInteger, default=0)


class Run(Base):
    __tablename__ = "run"
    id: Mapped[uuid.UUID] = mapped_column(GUID, primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(GUID, ForeignKey("user.id", ondelete="cascade"), index=True)
    experiment_id: Mapped[uuid.UUID] = mapped_column(GUID, ForeignKey("experiment.id", ondelete="cascade"), index=True)
    config: Mapped[dict] = mapped_column(JSON)          # immutable copy taken at submission (FR-02-C)
    config_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default=QUEUED, index=True)
    stage: Mapped[str] = mapped_column(String(32), default="queued")
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    history: Mapped[list] = mapped_column(JSON, default=list)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    parent_run_id: Mapped[uuid.UUID | None] = mapped_column(GUID, nullable=True)
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    def mark(self, status: str, stage: str, reason: str | None = None) -> None:
        now = utcnow()
        self.status, self.stage, self.updated_at = status, stage, now
        if reason is not None:
            self.reason = reason
        self.history = list(self.history or []) + [{"status": status, "stage": stage, "at": now.isoformat()}]


def async_engine(url: str):
    return create_async_engine(url)


def async_sessions(engine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


def sync_engine(url: str):
    return create_engine(url)
