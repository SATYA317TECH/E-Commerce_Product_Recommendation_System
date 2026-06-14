#!/usr/bin/env python
"""
Entry point: feature engineering pipeline (Section 9).

Run from project root (after SQL ingest + views)::

    # Activate venv, then:
    $env:PYTHONPATH = "."
    python scripts/03_clean_and_features.py

Memory notes (laptop / 16 GB RAM):
    - Loads one SQL view at a time (not all three at once).
    - ``FEATURE_USER_ITEM_ROW_LIMIT`` caps vw_user_item via SELECT TOP n.
    - Set limits to ``None`` only for full production runs on 32 GB+ RAM,
      outside Cursor, in an external terminal.

Order:
  1. Implicit feedback matrix (5-core, CSR, encoders)
  2. TF-IDF on product catalog
  3. Sentence-Transformer embeddings
  4. User behaviour profiles (RFM + category affinity)
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.extraction import (
    get_product_catalog_df,
    get_user_interactions_df,
    get_user_item_df,
)
from src.features.content.embeddings import build_embedding_features
from src.features.content.tfidf import build_tfidf_features
from src.features.implicit_feedback import build_implicit_features
from src.features.user.behavior import build_user_behavior_features
from src.monitoring.logger import get_logger
from src.utils.helpers import timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

# ============================================================
# Artifact checkpoint helpers
# ============================================================

def artifact_exists(path: Path) -> bool:
    return path.exists() and path.is_file()


def should_skip(step_name: str, required_files: list[Path]) -> bool:
    """
    Skip pipeline step if all required artifacts already exist.
    """
    all_exist = all(artifact_exists(p) for p in required_files)

    if all_exist:
        logger.info("Skipping %s — artifacts already exist", step_name)
        print(f"SKIP: {step_name} already completed.")
        return True

    return False

# --- Memory-safe defaults (same pattern as scripts/02_eda.py) ---
# None = full extract (production / 32 GB+). Integer = SELECT TOP n.
FEATURE_USER_ITEM_ROW_LIMIT: int | None = 500_000
FEATURE_CATALOG_ROW_LIMIT: int | None = 50_000
FEATURE_USER_INTERACTIONS_ROW_LIMIT: int | None = None


def _limit_label(limit: int | None) -> str:
    return f"TOP {limit:,}" if limit is not None else "full"


def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()

    logger.info("Starting feature engineering pipeline")
    print("=" * 60)
    print("HybridRecSys — Clean & Feature Engineering")
    print("=" * 60)
    print(
        f"Extraction limits: user_item={_limit_label(FEATURE_USER_ITEM_ROW_LIMIT)} | "
        f"catalog={_limit_label(FEATURE_CATALOG_ROW_LIMIT)} | "
        f"user_interactions={_limit_label(FEATURE_USER_INTERACTIONS_ROW_LIMIT)}"
    )
    print("Tip: run in Windows Terminal (not Cursor) to avoid IDE OOM.")
    print("=" * 60)

    outputs: dict[str, Path] = {}

    try:
        implicit_required = [
            paths.data_features / "user_item_matrix.npz",
            paths.data_features / "user_encoder.pkl",
            paths.data_features / "item_encoder.pkl",
        ]

        if not should_skip("Implicit feedback features", implicit_required):
        
            with timer("1/4 implicit feedback features"):
                print("Step 1/4: Implicit feedback (5-core + CSR matrix)...")

                user_item_df = get_user_item_df(
                    limit=FEATURE_USER_ITEM_ROW_LIMIT
                )

                print(f"  user_item rows: {len(user_item_df):,}")

                outputs.update(
                    build_implicit_features(
                        paths,
                        user_item_df=user_item_df
                    )
                )

                del user_item_df
                gc.collect()

        tfidf_required = [
            paths.data_features / "tfidf_matrix.npz",
            paths.data_features / "tfidf_vectorizer.pkl",
        ]

        if not should_skip("TF-IDF features", tfidf_required):
        
            with timer("2/4 TF-IDF features"):
                print("Step 2/4: TF-IDF on product catalog...")

                catalog_df = get_product_catalog_df(
                    limit=FEATURE_CATALOG_ROW_LIMIT
                )

                print(f"  catalog rows: {len(catalog_df):,}")

                outputs.update(
                    build_tfidf_features(
                        paths,
                        catalog_df=catalog_df
                    )
                )

        embedding_required = [
            paths.data_features / "product_embeddings.npy",
            paths.data_features / "embedding_item_ids.npy",
        ]

        if not should_skip("Embedding features", embedding_required):
        
            with timer("3/4 embedding features"):
                print("Step 3/4: Sentence-Transformer embeddings...")

                if "catalog_df" not in locals():
                    catalog_df = get_product_catalog_df(
                        limit=FEATURE_CATALOG_ROW_LIMIT
                    )

                outputs.update(
                    build_embedding_features(
                        paths,
                        catalog_df=catalog_df
                    )
                )

                del catalog_df
                gc.collect()

        behavior_required = [
            paths.data_features / "user_profiles.parquet",
            paths.data_features / "user_behavior.pkl",
            paths.data_features / "category_affinity.pkl",
        ]

        if not should_skip("User behavior features", behavior_required):
        
            with timer("4/4 user behavior features"):
                print("Step 4/4: User behaviour profiles...")

                user_interactions_df = get_user_interactions_df(
                    limit=FEATURE_USER_INTERACTIONS_ROW_LIMIT
                )

                user_item_df = get_user_item_df(
                    limit=FEATURE_USER_ITEM_ROW_LIMIT
                )

                print(
                    f"  user_interactions rows: {len(user_interactions_df):,} | "
                    f"user_item rows: {len(user_item_df):,}"
                )

                outputs.update(
                    build_user_behavior_features(
                        paths,
                        user_interactions_df=user_interactions_df,
                        user_item_df=user_item_df,
                    )
                )
    except Exception as exc:
        logger.exception("Feature engineering failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    # ============================================================
    # Save training baseline for monitoring drift detection
    # ============================================================

    baseline_path = (
        paths.data_processed / "training_interactions.parquet"
    )

    if baseline_path.exists():

        print("SKIP: training_interactions.parquet already exists.")

    else:

        print("Generating training_interactions.parquet...")

        user_item_df = get_user_item_df(
            limit=FEATURE_USER_ITEM_ROW_LIMIT
        )

        baseline_columns = [
            "user_id",
            "item_id",
            "implicit_score",
            "avg_rating",
            "interaction_count",
            "verified_count",
            "last_event_timestamp",
            "first_event_timestamp",
            "main_category",
            "price",
            "item_avg_rating",
            "item_rating_count",
        ]

        baseline_columns = [
            col for col in baseline_columns
            if col in user_item_df.columns
        ]

        baseline_df = user_item_df[baseline_columns].copy()

        baseline_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        baseline_df.to_parquet(
            baseline_path,
            index=False,
            engine="pyarrow"
        )

        print(f"Saved: {baseline_path}")
        logger.info(
            "Saved training baseline parquet to %s",
            baseline_path
        )

        del baseline_df
        del user_item_df
        gc.collect()
    print("-" * 60)
    print("Feature engineering complete. Artifacts:")
    for name, path in sorted(outputs.items()):
        exists = "OK" if path.is_file() else "MISSING"
        print(f"  [{exists}] {name}: {path}")
    print("=" * 60)
    print("Next step: python scripts/04_train_collaborative.py")
    print("=" * 60)

    logger.info("Feature engineering pipeline completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
