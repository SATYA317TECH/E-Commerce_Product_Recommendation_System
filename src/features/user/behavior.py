"""
User behaviour features — RFM scores, category affinity, recency/frequency.

Combines vw_user_interactions and vw_user_item via extraction.py.
Saves user_profiles.parquet plus legacy pkl artifacts from config.
"""

from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.settings import get_settings
from src.data.extraction import get_user_interactions_df, get_user_item_df
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

TOP_CATEGORY_COLUMNS = 10


def _compute_rfm_scores(df: pd.DataFrame, recency_cap_days: int) -> pd.DataFrame:
    """
    Compute normalised RFM component scores in [0, 1].

    Recency: lower days is better (inverted).
    Frequency: higher is better.
    Monetary: higher verified ratio is better.
    """
    result = df.copy()

    recency = pd.to_numeric(result["recency_days"], errors="coerce").fillna(recency_cap_days)
    frequency = pd.to_numeric(result["frequency"], errors="coerce").fillna(0)
    monetary = pd.to_numeric(result["monetary_ratio"], errors="coerce").fillna(0)

    recency_clipped = recency.clip(0, recency_cap_days)
    result["rfm_recency_score"] = 1.0 - (recency_clipped / recency_cap_days)

    freq_max = frequency.max()
    result["rfm_frequency_score"] = (
        frequency / freq_max if freq_max > 0 else 0.0
    )

    result["rfm_monetary_score"] = monetary.clip(0.0, 1.0)
    result["rfm_composite_score"] = (
        result["rfm_recency_score"] * 0.3
        + result["rfm_frequency_score"] * 0.4
        + result["rfm_monetary_score"] * 0.3
    )

    return result


def _compute_category_affinity(user_item: pd.DataFrame) -> pd.DataFrame:
    """
    Per-user category interaction shares (affinity vector over top categories).
    """
    if "main_category" not in user_item.columns:
        raise ValueError("user_item data missing main_category for affinity.")

    weighted = user_item.copy()
    weighted["interaction_count"] = (
        pd.to_numeric(weighted["interaction_count"], errors="coerce").fillna(1).clip(lower=1)
    )

    category_counts = (
        weighted.groupby(["user_id", "main_category"])["interaction_count"]
        .sum()
        .reset_index()
    )
    category_counts.columns = ["user_id", "main_category", "category_interactions"]

    user_totals = category_counts.groupby("user_id")["category_interactions"].transform("sum")
    category_counts["category_affinity"] = category_counts["category_interactions"] / user_totals.replace(
        0, np.nan
    )

    top_categories = (
        category_counts.groupby("main_category")["category_interactions"]
        .sum()
        .nlargest(TOP_CATEGORY_COLUMNS)
        .index.tolist()
    )

    wide = category_counts[category_counts["main_category"].isin(top_categories)].pivot_table(
        index="user_id",
        columns="main_category",
        values="category_affinity",
        fill_value=0.0,
    )
    wide.columns = [f"affinity_{str(c).replace(' ', '_')[:50]}" for c in wide.columns]
    return wide.reset_index()


def build_user_profiles(
    user_interactions: pd.DataFrame,
    user_item: pd.DataFrame,
    *,
    recency_cap_days: int = 365,
) -> pd.DataFrame:
    """Merge RFM, recency/frequency, and category affinity into one profile table."""
    base = user_interactions.copy()
    base = _compute_rfm_scores(base, recency_cap_days)

    affinity_wide = _compute_category_affinity(user_item)

    profiles = base.merge(affinity_wide, on="user_id", how="left")

    if "recency_days" in profiles.columns:
        profiles = profiles.rename(columns={"recency_days": "recency"})

    affinity_cols = [c for c in profiles.columns if c.startswith("affinity_")]
    profiles[affinity_cols] = profiles[affinity_cols].fillna(0.0)

    return profiles


def build_user_behavior_features(
    paths: ProjectPaths | None = None,
    *,
    user_interactions_df: pd.DataFrame | None = None,
    user_item_df: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """
    Build and persist user behaviour features.

    Saves user_profiles.parquet (primary) and pkl companions from config.yaml.
    """
    settings = get_settings()
    behavior_cfg = settings.features["behavior"]
    project_paths = paths or ProjectPaths()
    project_paths.data_features.mkdir(parents=True, exist_ok=True)

    profiles_path = project_paths.data_features / "user_profiles.parquet"
    behavior_pkl_path = project_paths.user_behavior
    affinity_pkl_path = project_paths.category_affinity
    recency_cap = int(behavior_cfg.get("rfm_recency_days", 365))

    logger.info("Loading user interactions and user-item data for behavior features")
    user_interactions = (
        user_interactions_df
        if user_interactions_df is not None
        else get_user_interactions_df()
    )
    user_item = user_item_df if user_item_df is not None else get_user_item_df()

    if user_interactions.empty:
        raise ValueError("Cannot build behavior features: vw_user_interactions is empty.")
    if user_item.empty:
        raise ValueError("Cannot build behavior features: vw_user_item is empty.")

    profiles = build_user_profiles(
        user_interactions,
        user_item,
        recency_cap_days=recency_cap,
    )

    profiles.to_parquet(profiles_path, index=False, engine="pyarrow")

    rfm_subset = profiles[
        [
            "user_id",
            "recency",
            "frequency",
            "monetary_ratio",
            "rfm_recency_score",
            "rfm_frequency_score",
            "rfm_monetary_score",
            "rfm_composite_score",
            "favourite_category",
        ]
    ].copy()
    joblib.dump(rfm_subset, behavior_pkl_path)

    affinity_cols = ["user_id"] + [c for c in profiles.columns if c.startswith("affinity_")]
    joblib.dump(profiles[affinity_cols], affinity_pkl_path)

    logger.info("Saved user profiles (%s users) to %s", len(profiles), profiles_path)
    logger.info("Saved RFM subset to %s", behavior_pkl_path)
    logger.info("Saved category affinity to %s", affinity_pkl_path)

    return {
        "user_profiles": profiles_path,
        "user_behavior": behavior_pkl_path,
        "category_affinity": affinity_pkl_path,
    }
