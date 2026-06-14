"""
Data quality checks for prepared CSVs and SQL-extracted DataFrames.

Raises ValueError with a clear message when critical checks fail.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.helpers import safe_divide
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)


def _null_summary(df: pd.DataFrame) -> dict[str, int]:
    """Count null values per column."""
    return {col: int(df[col].isna().sum()) for col in df.columns}


def validate_interactions_df(df: pd.DataFrame) -> None:
    """
    Validate interactions data (CSV or SQL).

    Checks: row count, nulls on required keys, rating range 1.0–5.0.
    """
    settings = get_settings()
    min_rows = int(settings.ingestion["validation"]["min_interactions"])

    if df.empty:
        raise ValueError("Interactions validation failed: DataFrame is empty.")

    if len(df) < min_rows:
        raise ValueError(
            f"Interactions validation failed: expected at least {min_rows} rows, "
            f"got {len(df)}."
        )

    required = {"user_id", "item_id", "event_timestamp"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Interactions validation failed: missing columns {sorted(missing_cols)}."
        )

    nulls = _null_summary(df[list(required)])
    if any(count > 0 for count in nulls.values()):
        raise ValueError(
            f"Interactions validation failed: null values in required columns: {nulls}."
        )

    if "rating" in df.columns:
        ratings = pd.to_numeric(df["rating"], errors="coerce").dropna()
        if not ratings.empty:
            invalid = ratings[(ratings < 1.0) | (ratings > 5.0)]
            if len(invalid) > 0:
                raise ValueError(
                    f"Interactions validation failed: {len(invalid)} ratings "
                    f"outside [1.0, 5.0]. Sample: {invalid.head(5).tolist()}"
                )

    if "helpful_vote" in df.columns:
        votes = pd.to_numeric(df["helpful_vote"], errors="coerce").fillna(0)
        if (votes < 0).any():
            raise ValueError(
                "Interactions validation failed: negative helpful_vote values found."
            )

    logger.info("Interactions validation passed (%s rows)", len(df))


def validate_items_df(df: pd.DataFrame) -> None:
    """
    Validate items catalog data (CSV or SQL).

    Checks: row count, nulls on keys, image URLs, numeric prices where present.
    """
    settings = get_settings()
    min_rows = int(settings.ingestion["validation"]["min_items"])
    require_image = bool(settings.ingestion["validation"]["require_image_url"])

    if df.empty:
        raise ValueError("Items validation failed: DataFrame is empty.")

    if len(df) < min_rows:
        raise ValueError(
            f"Items validation failed: expected at least {min_rows} rows, got {len(df)}."
        )

    required = {"item_id", "title"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Items validation failed: missing columns {sorted(missing_cols)}."
        )

    nulls = _null_summary(df[list(required)])
    if any(count > 0 for count in nulls.values()):
        raise ValueError(
            f"Items validation failed: null values in required columns: {nulls}."
        )

    if require_image and "image_url" in df.columns:
        urls = df["image_url"].fillna("").astype(str).str.strip()
        non_http = urls[(urls != "") & (~urls.str.startswith("http"))]
        if len(non_http) > 0:
            raise ValueError(
                f"Items validation failed: {len(non_http)} image_url values "
                f"do not start with 'http'. Sample: {non_http.head(3).tolist()}"
            )

    if "price" in df.columns:
        prices = df["price"].replace("", pd.NA)
        numeric = pd.to_numeric(prices, errors="coerce")
        present = prices.notna() & (prices.astype(str).str.strip() != "")
        bad = present & numeric.isna()
        if bad.any():
            raise ValueError(
                f"Items validation failed: {int(bad.sum())} non-empty price values "
                "are not numeric."
            )
        negative = numeric.dropna() < 0
        if negative.any():
            raise ValueError(
                f"Items validation failed: {int(negative.sum())} negative prices found."
            )

    if "avg_rating" in df.columns:
        avg_ratings = pd.to_numeric(df["avg_rating"], errors="coerce").dropna()
        if not avg_ratings.empty:
            invalid = avg_ratings[(avg_ratings < 1.0) | (avg_ratings > 5.0)]
            if len(invalid) > 0:
                raise ValueError(
                    f"Items validation failed: {len(invalid)} avg_rating values "
                    f"outside [1.0, 5.0]."
                )

    logger.info("Items validation passed (%s rows)", len(df))


def validate_sparsity(
    interactions_df: pd.DataFrame,
    *,
    max_sparsity_ratio: float | None = None,
) -> float:
    """
    Compute and validate user-item matrix sparsity.

    Returns sparsity_ratio (0 = dense, 1 = empty).
    """
    if max_sparsity_ratio is None:
        max_sparsity_ratio = float(
            get_settings().ingestion["validation"]["max_sparsity_ratio"]
        )

    n_users = interactions_df["user_id"].nunique()
    n_items = interactions_df["item_id"].nunique()
    n_interactions = len(interactions_df)

    if n_users == 0 or n_items == 0:
        raise ValueError(
            "Sparsity validation failed: zero distinct users or items."
        )

    possible_pairs = n_users * n_items
    density = safe_divide(n_interactions, possible_pairs, default=0.0)
    sparsity_ratio = 1.0 - density

    if sparsity_ratio > max_sparsity_ratio:
        raise ValueError(
            f"Sparsity validation failed: sparsity_ratio={sparsity_ratio:.6f} exceeds "
            f"max allowed {max_sparsity_ratio}. "
            f"(users={n_users}, items={n_items}, interactions={n_interactions})"
        )

    logger.info(
        "Sparsity check passed: ratio=%.6f (users=%s, items=%s, interactions=%s)",
        sparsity_ratio,
        n_users,
        n_items,
        n_interactions,
    )
    return sparsity_ratio


def validate_prepared_csvs(
    paths: ProjectPaths | None = None,
    *,
    check_sparsity: bool = True,
) -> dict[str, int | float]:
    """
    Read pipe-delimited CSVs from data/csv_temp/ and run all validations.

    Returns summary statistics.
    """
    project_paths = paths or ProjectPaths()
    settings = get_settings()
    delimiter = settings.ingestion["csv_delimiter"]

    interactions_path = project_paths.interactions_csv
    items_path = project_paths.items_csv

    if not interactions_path.is_file():
        raise FileNotFoundError(
            f"Interactions CSV not found: {interactions_path}. Run 01_prepare_csv.py first."
        )
    if not items_path.is_file():
        raise FileNotFoundError(
            f"Items CSV not found: {items_path}. Run 01_prepare_csv.py first."
        )

    logger.info("Validating prepared CSVs")

    interactions_df = pd.read_csv(
        interactions_path,
        sep=delimiter,
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    items_df = pd.read_csv(
        items_path,
        sep=delimiter,
        encoding="utf-8-sig",
        keep_default_na=False,
    )

    validate_interactions_df(interactions_df)
    validate_items_df(items_df)

    sparsity_ratio = 0.0
    if check_sparsity:
        sparsity_ratio = validate_sparsity(interactions_df)

    summary = {
        "interaction_rows": len(interactions_df),
        "item_rows": len(items_df),
        "distinct_users": int(interactions_df["user_id"].nunique()),
        "distinct_items_in_interactions": int(interactions_df["item_id"].nunique()),
        "sparsity_ratio": sparsity_ratio,
        "interactions_null_counts": _null_summary(interactions_df),
        "items_null_counts": _null_summary(items_df),
    }

    logger.info("Prepared CSV validation summary: %s", summary)
    return summary
