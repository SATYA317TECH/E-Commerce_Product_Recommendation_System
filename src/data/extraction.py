"""
Load DataFrames from SQL Server views via the database query layer.

This is the only module that creates DataFrames from SQL — always through execute_view().
"""

from __future__ import annotations

import pandas as pd

from src.database.queries import execute_view
from src.monitoring.logger import get_logger

logger = get_logger(__name__)


def _rows_to_dataframe(rows: list[dict]) -> pd.DataFrame:
    """Convert query result rows to a pandas DataFrame."""
    if not rows:
        logger.warning("Query returned zero rows")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    logger.debug("Loaded DataFrame with shape %s", df.shape)
    return df


def get_user_item_df(limit: int | None = None) -> pd.DataFrame:
    """
    Load implicit user-item matrix with product metadata from vw_user_item.

    SQL loaded from sql/views/vw_user_item.sql via execute_view().

    Args:
        limit: When set, fetch at most this many rows (``SELECT TOP n``).
            Use for EDA and prototyping. Omit for full extraction (training).
    """
    logger.info(
        "Extracting vw_user_item%s",
        f" (TOP {limit})" if limit is not None else "",
    )
    rows = execute_view("user_item", limit=limit)
    return _rows_to_dataframe(rows)


def get_product_catalog_df(limit: int | None = None) -> pd.DataFrame:
    """
    Load content-ready product catalog from vw_product_catalog.

    SQL loaded from sql/views/vw_product_catalog.sql via execute_view().

    Args:
        limit: When set, fetch at most this many rows (``SELECT TOP n``).
            Omit for full catalog extraction.
    """
    logger.info(
        "Extracting vw_product_catalog%s",
        f" (TOP {limit})" if limit is not None else "",
    )
    rows = execute_view("product_catalog", limit=limit)
    return _rows_to_dataframe(rows)


def get_user_interactions_df(limit: int | None = None) -> pd.DataFrame:
    """
    Load per-user RFM summaries from vw_user_interactions.

    SQL loaded from sql/views/vw_user_interactions.sql via execute_view().

    Args:
        limit: When set, fetch at most this many rows (``SELECT TOP n``).
            Omit for full user-level summaries.
    """
    logger.info(
        "Extracting vw_user_interactions%s",
        f" (TOP {limit})" if limit is not None else "",
    )
    rows = execute_view("user_interactions", limit=limit)
    return _rows_to_dataframe(rows)
