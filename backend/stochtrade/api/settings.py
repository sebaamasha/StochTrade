"""Settings read from environment variables; secrets are never stored in the repository (NFR-04-D)."""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass, field

log = logging.getLogger("stochtrade")


def _bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


def _secret() -> str:
    s = os.environ.get("STOCHTRADE_SECRET")
    if s:
        return s
    log.warning("STOCHTRADE_SECRET is not set: using a random per-process secret (sessions end on restart)")
    return secrets.token_urlsafe(48)


@dataclass(frozen=True)
class Settings:
    database_url: str = "sqlite+aiosqlite:///./stochtrade.db"
    secret: str = field(default_factory=_secret, repr=False)
    snapshot_dir: str = "./snapshots"
    ledger_path: str = "./holdout_ledger.json"
    queue_backend: str = "inline"       # inline | deferred | rq
    redis_url: str = "redis://localhost:6379/0"
    cookie_secure: bool = True          # HTTPS only (NFR-04-A); set false only for local HTTP tests
    session_seconds: int = 3600
    max_active_runs_per_user: int = 2   # NFR-04-E
    max_active_runs_total: int = 10
    job_timeout_seconds: int = 1200
    recovery_seconds: float = 60        # how often runs whose worker died are looked for (separate workers only)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=os.environ.get("DATABASE_URL", cls.database_url),
            snapshot_dir=os.environ.get("SNAPSHOT_DIR", cls.snapshot_dir),
            ledger_path=os.environ.get("HOLDOUT_LEDGER", cls.ledger_path),
            queue_backend=os.environ.get("QUEUE_BACKEND", cls.queue_backend),
            redis_url=os.environ.get("REDIS_URL", cls.redis_url),
            cookie_secure=_bool("COOKIE_SECURE", True),
        )

    @property
    def sync_database_url(self) -> str:
        return self.database_url.replace("+aiosqlite", "").replace("+asyncpg", "+psycopg")
