"""
Implicit feedback matrix — 5-core filter, implicit scores, sparse CSR matrix.

Loads vw_user_item via extraction.py. Saves encoders and user_item_matrix.npz.
"""

from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz
from sklearn.preprocessing import LabelEncoder

from src.config.settings import get_settings
from src.data.extraction import get_user_item_df
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

FIVE_CORE_MIN_INTERACTIONS = 5


def compute_implicit_score(
    rating: float,
    helpful_vote: float,
    verified_purchase: int,
    *,
    rating_weight: float = 1.0,
    helpful_vote_weight: float = 0.1,
    verified_purchase_weight: float = 0.2,
) -> float:
    """
    Implicit score per interaction (matches SQL vw_user_item formula).

    score = 1 + rating + helpful_vote_bonus + verified_bonus
    """
    rating_val = float(rating) if pd.notna(rating) else 0.0
    helpful_bonus = float(helpful_vote) * helpful_vote_weight if pd.notna(helpful_vote) else 0.0
    verified_bonus = verified_purchase_weight if int(verified_purchase) == 1 else 0.0
    return 1.0 + (rating_val * rating_weight) + helpful_bonus + verified_bonus


def apply_five_core_filter(
    df: pd.DataFrame,
    *,
    min_interactions: int = FIVE_CORE_MIN_INTERACTIONS,
    user_col: str = "user_id",
    item_col: str = "item_id",
    count_col: str = "interaction_count",
) -> pd.DataFrame:
    """
    Iterative 5-core filter: keep users and items with >= min_interactions each.

    Uses weighted interaction counts (sum of interaction_count per user/item).
    """
    filtered = df.copy()
    prev_rows = -1
    iteration = 0

    while len(filtered) != prev_rows:
        prev_rows = len(filtered)
        iteration += 1

        user_totals = filtered.groupby(user_col)[count_col].sum()
        item_totals = filtered.groupby(item_col)[count_col].sum()

        valid_users = user_totals[user_totals >= min_interactions].index
        valid_items = item_totals[item_totals >= min_interactions].index

        filtered = filtered[
            filtered[user_col].isin(valid_users) & filtered[item_col].isin(valid_items)
        ]

        logger.debug(
            "5-core iteration %s: %s pairs remaining",
            iteration,
            len(filtered),
        )

    logger.info(
        "5-core filter complete: %s -> %s pairs (%s iterations)",
        len(df),
        len(filtered),
        iteration,
    )
    return filtered.reset_index(drop=True)


def _prepare_scored_pairs(df: pd.DataFrame, implicit_cfg: dict) -> pd.DataFrame:
    """
    Ensure implicit_score column using view value or recomputation from available fields.

    vw_user_item stores MAX(implicit_score_row) per pair — preferred for matrix values.
    """
    result = df.copy()
    if "implicit_score" not in result.columns or result["implicit_score"].isna().all():
        result["implicit_score"] = result.apply(
            lambda row: compute_implicit_score(
                row.get("avg_rating", 0.0),
                row.get("helpful_vote", 0),
                row.get("verified_purchase", 0),
                rating_weight=float(implicit_cfg["rating_weight"]),
                helpful_vote_weight=float(implicit_cfg["helpful_vote_weight"]),
                verified_purchase_weight=float(implicit_cfg["verified_purchase_weight"]),
            ),
            axis=1,
        )
    else:
        result["implicit_score"] = pd.to_numeric(result["implicit_score"], errors="coerce")
        min_score = float(implicit_cfg.get("min_implicit_score", 0.0))
        max_score = float(implicit_cfg.get("max_implicit_score", 10.0))
        result["implicit_score"] = result["implicit_score"].clip(min_score, max_score)

    return result


def build_sparse_user_item_matrix(
    df: pd.DataFrame,
    *,
    user_encoder: LabelEncoder,
    item_encoder: LabelEncoder,
    score_col: str = "implicit_score",
) -> csr_matrix:
    """Build scipy CSR matrix from encoded user/item indices and implicit scores."""
    user_indices = user_encoder.transform(df["user_id"])
    item_indices = item_encoder.transform(df["item_id"])
    scores = df[score_col].astype(np.float32).values

    n_users = len(user_encoder.classes_)
    n_items = len(item_encoder.classes_)

    matrix = csr_matrix(
        (scores, (user_indices, item_indices)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    logger.info(
        "Built CSR matrix shape=%s, nnz=%s, density=%.6f",
        matrix.shape,
        matrix.nnz,
        matrix.nnz / (n_users * n_items) if n_users * n_items else 0.0,
    )
    return matrix


def build_implicit_features(
    paths: ProjectPaths | None = None,
    *,
    user_item_df: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """
    Full implicit feedback pipeline: load, 5-core, encode, save artifacts.

    Returns paths to saved files.
    """
    settings = get_settings()
    implicit_cfg = settings.features["implicit"]
    project_paths = paths or ProjectPaths()
    project_paths.data_features.mkdir(parents=True, exist_ok=True)

    matrix_path = project_paths.user_item_matrix
    user_encoder_path = project_paths.data_features / "user_encoder.pkl"
    item_encoder_path = project_paths.data_features / "item_encoder.pkl"

    logger.info("Loading user-item data for implicit features")
    df = user_item_df if user_item_df is not None else get_user_item_df()
    if df.empty:
        raise ValueError("Cannot build implicit features: vw_user_item is empty.")

    if "interaction_count" not in df.columns:
        df["interaction_count"] = 1

    df = apply_five_core_filter(df, min_interactions=FIVE_CORE_MIN_INTERACTIONS)
    if df.empty:
        raise ValueError("5-core filtering removed all user-item pairs.")

    df = _prepare_scored_pairs(df, implicit_cfg)

    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    user_encoder.fit(df["user_id"])
    item_encoder.fit(df["item_id"])

    matrix = build_sparse_user_item_matrix(
        df,
        user_encoder=user_encoder,
        item_encoder=item_encoder,
    )

    save_npz(matrix_path, matrix)
    joblib.dump(user_encoder, user_encoder_path)
    joblib.dump(item_encoder, item_encoder_path)

    logger.info("Saved user-item matrix to %s", matrix_path)
    logger.info("Saved encoders to %s and %s", user_encoder_path, item_encoder_path)

    return {
        "user_item_matrix": matrix_path,
        "user_encoder": user_encoder_path,
        "item_encoder": item_encoder_path,
    }
