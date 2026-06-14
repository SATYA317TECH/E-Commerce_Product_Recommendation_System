"""SQLAlchemy 2.0 engine and connection pooling for MS SQL Server."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from typing import Generator

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import Connection

from src.config.settings import get_settings
from src.monitoring.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """
    Return a cached SQLAlchemy Engine (mssql+pyodbc).

    Pool settings are read from config.yaml database section via get_settings().
    """
    settings = get_settings()
    db_cfg = settings.database

    pool_size = int(db_cfg.get("pool_size", 5))
    max_overflow = int(db_cfg.get("max_overflow", 10))
    pool_pre_ping = bool(db_cfg.get("pool_pre_ping", True))

    logger.debug(
        "Creating SQLAlchemy engine (pool_size=%s, max_overflow=%s, pool_pre_ping=%s)",
        pool_size,
        max_overflow,
        pool_pre_ping,
    )

    try:
        engine = create_engine(
            settings.db_connection_string,
            pool_size=pool_size,
            max_overflow=max_overflow,
            pool_pre_ping=pool_pre_ping,
            future=True,
        )
    except Exception:
        logger.exception("Failed to create SQLAlchemy engine")
        raise

    return engine


@contextmanager
def get_connection() -> Generator[Connection, None, None]:
    """
    Yield a SQLAlchemy connection from the pooled engine.

    Rolls back on exception; always closes the connection when the context exits.
    """
    engine = get_engine()
    connection = engine.connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        logger.exception("Database connection error — rolling back")
        connection.rollback()
        raise
    finally:
        connection.close()


def dispose_engine() -> None:
    """Dispose the cached engine and clear the pool (for tests or shutdown)."""
    try:
        engine = get_engine()
        engine.dispose()
        logger.info("SQLAlchemy engine disposed")
    except Exception:
        logger.exception("Error while disposing SQLAlchemy engine")
    finally:
        get_engine.cache_clear()
