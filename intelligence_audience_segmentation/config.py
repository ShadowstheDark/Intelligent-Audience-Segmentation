"""
Configuration and connection management for Intelligence Audience Segmentation (IA-US-01).
Loads environment settings from .env and exposes PostgreSQL, optional Redis, and
synthetic data generation settings.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, Optional

try:
    from dotenv import load_dotenv

    _pkg_dir = Path(__file__).resolve().parent
    _project_dir = _pkg_dir.parent
    _workspace_dir = _project_dir.parent

    for _env_candidate in (_project_dir / ".env", _pkg_dir / ".env", _workspace_dir / ".env"):
        if _env_candidate.exists():
            load_dotenv(_env_candidate)
            break
    else:
        load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class DatabaseConfig:
    """PostgreSQL connection and schema settings."""

    host: str = field(default_factory=lambda: os.getenv("DB_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("DB_PORT", "5432")))
    dbname: str = field(default_factory=lambda: os.getenv("DB_NAME", "postgres"))
    user: str = field(default_factory=lambda: os.getenv("DB_USER", "postgres"))
    password: str = field(default_factory=lambda: os.getenv("DB_PASSWORD", "postgres"))
    schema: str = field(default_factory=lambda: os.getenv("DB_SCHEMA", "app_data"))

    def connection_kwargs(self) -> Dict[str, Any]:
        """Return keyword arguments suitable for psycopg2.connect()."""
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
        }


@dataclass(frozen=True)
class RedisConfig:
    """Optional Redis cache settings."""

    enabled: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("REDIS_ENABLED"), default=False)
    )
    host: str = field(default_factory=lambda: os.getenv("REDIS_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.getenv("REDIS_PORT", "6379")))
    db: int = field(default_factory=lambda: int(os.getenv("REDIS_DB", "0")))
    password: Optional[str] = field(
        default_factory=lambda: os.getenv("REDIS_PASSWORD") or None
    )
    ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("REDIS_CACHE_TTL_SECONDS", "3600"))
    )


@dataclass(frozen=True)
class SyntheticDataConfig:
    """Settings for synthetic customer data generation."""

    customer_count: int = field(
        default_factory=lambda: int(os.getenv("SYNTHETIC_CUSTOMER_COUNT", "25000"))
    )
    random_seed: int = field(
        default_factory=lambda: int(os.getenv("SYNTHETIC_RANDOM_SEED", "42"))
    )
    missing_rate: float = field(
        default_factory=lambda: float(os.getenv("SYNTHETIC_MISSING_RATE", "0.015"))
    )
    min_customers: int = 10000
    max_customers: int = 100000


@dataclass(frozen=True)
class AppConfig:
    """Aggregated configuration for IA-US-01."""

    db: DatabaseConfig = field(default_factory=DatabaseConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    synthetic: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)


def get_config() -> AppConfig:
    """Build and return an AppConfig instance from current environment variables."""
    return AppConfig()


def get_db_connection(db_config: Optional[DatabaseConfig] = None):
    """Create and return a raw PostgreSQL connection (supports psycopg2 or psycopg v3)."""
    cfg = db_config or DatabaseConfig()
    kwargs = cfg.connection_kwargs()
    try:
        import psycopg2

        return psycopg2.connect(**kwargs)
    except ImportError:
        import psycopg

        return psycopg.connect(**kwargs)


@contextmanager
def db_connection_scope(
    db_config: Optional[DatabaseConfig] = None,
) -> Generator[Any, None, None]:
    """Context manager yielding a psycopg2 connection that commits on success and closes on exit."""
    conn = get_db_connection(db_config)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_redis_client(redis_config: Optional[RedisConfig] = None) -> Optional[Any]:
    """Return a connected Redis client if enabled and reachable; otherwise None (graceful fallback)."""
    cfg = redis_config or RedisConfig()
    if not cfg.enabled:
        return None
    try:
        import redis

        client = redis.Redis(
            host=cfg.host,
            port=cfg.port,
            db=cfg.db,
            password=cfg.password,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        return client
    except Exception as exc:
        logger.warning("Redis unavailable or connection failed, falling back to DB: %s", exc)
        return None
