"""
FastAPI dependency injection — model singleton and database connections.
"""

from __future__ import annotations

from typing import Any, Generator

from fastapi import HTTPException, status
from sqlalchemy.engine import Connection

from src.database.connection import get_connection
from src.models.hybrid.fusion import HybridFusion
from src.monitoring.logger import get_logger

logger = get_logger(__name__)

_hybrid_model: HybridFusion | None = None
_product_catalog: dict[str, dict[str, Any]] = {}


def set_hybrid_model(model: HybridFusion | None) -> None:
    """Register the loaded hybrid model (called from application startup)."""
    global _hybrid_model
    _hybrid_model = model
    if model is not None:
        logger.info("HybridFusion registered for API (strategy=%s)", model.strategy)


def set_product_catalog(catalog: dict[str, dict[str, Any]] | None) -> None:
    """Register product metadata lookup table keyed by item_id."""
    global _product_catalog
    _product_catalog = catalog or {}
    logger.info("Product catalog cache size: %s", len(_product_catalog))


def is_model_loaded() -> bool:
    """Return True when HybridFusion has been loaded into memory."""
    return _hybrid_model is not None


def get_model() -> HybridFusion:
    """
    Return the in-memory HybridFusion instance.

    Raises
    ------
    HTTPException
        503 when the model has not been loaded yet.
    """
    if _hybrid_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Recommendation model is not loaded. Try again shortly.",
        )
    return _hybrid_model


def get_product_catalog() -> dict[str, dict[str, Any]]:
    """Return the cached product metadata map (may be empty)."""
    return _product_catalog


def get_db() -> Generator[Connection, None, None]:
    """
    Yield a SQLAlchemy connection from ``src.database.connection``.

    Commits on success and rolls back on error.
    """
    with get_connection() as connection:
        yield connection
