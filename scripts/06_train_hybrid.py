#!/usr/bin/env python
"""
Entry point: train hybrid stacking meta-learner and persist fusion configuration.

Run from project root (after scripts/04 and 05)::

    python scripts/06_train_hybrid.py
"""

from __future__ import annotations

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*force_all_finite.*",
    category=FutureWarning
)

import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config.settings import get_settings
from src.models.hybrid.fusion import (
    COMPARISON_STRATEGIES,
    HybridFusion,
    _normalize_strategy_name,
)
from src.models.utils.metrics import evaluate_all
from src.monitoring.logger import get_logger
from src.utils.helpers import set_seed, timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

MAX_TRAIN_USERS = 3000
MAX_EVAL_USERS = 2000
NEGATIVES_PER_USER = 20


def load_interaction_matrix(
    paths: ProjectPaths,
) -> tuple[csr_matrix, object, object]:
    """Load CSR matrix and label encoders."""
    matrix_path = paths.user_item_matrix
    user_encoder_path = paths.data_features / "user_encoder.pkl"
    item_encoder_path = paths.data_features / "item_encoder.pkl"

    for path in (matrix_path, user_encoder_path, item_encoder_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing feature artifact: {path}. Run scripts/03_clean_and_features.py first."
            )

    matrix = load_npz(matrix_path)
    if not isinstance(matrix, csr_matrix):
        matrix = csr_matrix(matrix)

    user_encoder = joblib.load(user_encoder_path)
    item_encoder = joblib.load(item_encoder_path)
    return matrix, user_encoder, item_encoder


def matrix_to_interactions_df(
    matrix: csr_matrix,
    user_encoder: object,
    item_encoder: object,
) -> pd.DataFrame:
    coo = matrix.tocoo()
    user_ids = user_encoder.inverse_transform(coo.row)
    item_ids = item_encoder.inverse_transform(coo.col)
    return pd.DataFrame(
        {
            "user_id": user_ids,
            "item_id": item_ids,
            "score": coo.data.astype(np.float32),
        }
    )


# In 06_train_hybrid.py — build a separate internal holdout for stacking
# that is independent of the 07_evaluate.py temporal split.

def build_stacking_holdout_from_train_matrix(
    interactions_df: pd.DataFrame,
    *,
    test_ratio: float = 0.15,
    random_state: int = 7,          # different from eval seed (42) — critical
    min_interactions: int = 5,
) -> tuple[dict[str, list[str]], list[str]]:
    """
    Build a TRAINING-INTERNAL holdout for stacking label generation only.

    This is completely separate from the temporal split used in 07_evaluate.py.
    Uses random splitting (not temporal) because it's for meta-learner training,
    not for measuring real-world recommendation quality.
    """
    rng = np.random.default_rng(random_state)
    stacking_gt: dict[str, list[str]] = {}
    eligible: list[str] = []

    for user_id, group in interactions_df.groupby("user_id"):
        if len(group) < min_interactions:
            continue
        n_hold = max(1, int(len(group) * test_ratio))
        chosen = rng.choice(len(group), size=n_hold, replace=False)
        held = group.iloc[chosen]["item_id"].astype(str).tolist()
        if held:
            stacking_gt[str(user_id)] = held
            eligible.append(str(user_id))
    return stacking_gt, eligible


def evaluate_hybrid_strategy(
    fusion: HybridFusion,
    test_ground_truth: dict[str, list[str]],
    strategy_name: str,
    *,
    top_k: int,
) -> dict[str, float]:
    """Evaluate one fusion strategy on the hold-out split."""
    eval_users = list(test_ground_truth.keys())
    if len(eval_users) > MAX_EVAL_USERS:
        rng = np.random.default_rng(42)
        eval_users = list(rng.choice(eval_users, size=MAX_EVAL_USERS, replace=False))

    predicted_batch: list[list[str]] = []
    truth_batch: list[list[str]] = []

    for user_id in eval_users:
        preds = fusion.recommend(user_id, top_k=top_k, strategy=strategy_name)
        predicted_batch.append(preds)
        truth_batch.append(test_ground_truth[user_id])

    k_values = get_settings().evaluation.get("k_values", [5, 10, 20])
    metrics = evaluate_all(predicted_batch, truth_batch, k_values=k_values)
    logger.info("Hybrid evaluation (%s): %s", strategy_name, metrics)
    return metrics


def _sanitize_mlflow_key(name: str) -> str:
    return (
        name.replace("@", "_at_")
        .replace(" ", "_")
        .replace(".", "_")
        .replace(":", "_")
    )


def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()
    settings = get_settings()
    hybrid_cfg = settings.hybrid
    collab_split = settings.collaborative["train_test_split"]
    k_values = settings.evaluation.get("k_values", [5, 10, 20])
    max_k = max(k_values)

    set_seed(42)

    print("=" * 60)
    print("HybridRecSys — Train Hybrid Fusion (ALS + NCF + Content)")
    print("=" * 60)

    try:
        with timer("load models and matrix"):
            fusion = HybridFusion().load_models()
            matrix, user_encoder, item_encoder = load_interaction_matrix(paths)
            interactions_df = matrix_to_interactions_df(
                matrix, user_encoder, item_encoder
            )
            print(f"  Interactions: {len(interactions_df):,}")

        with timer("hold-out split for stacking"):
            stacking_gt, eligible_users = build_stacking_holdout_from_train_matrix(
                interactions_df,
                test_ratio=0.15,
                random_state=7,  # must differ from eval split seed
                min_interactions=5,
            )
            print(f"  Users for stacking: {len(eligible_users):,}")

        train_users = eligible_users
        if len(train_users) > MAX_TRAIN_USERS:
            rng = np.random.default_rng(42)
            train_users = list(rng.choice(train_users, size=MAX_TRAIN_USERS, replace=False))
            logger.info("Subsampled stacking users to %s", len(train_users))

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri())
        mlflow.set_experiment("HybridRecSys_Hybrid")

        with mlflow.start_run(run_name="train_hybrid"):
            with timer("build stacking training data"):
                print("Building stacking feature matrix...")
                X, y = HybridFusion.build_stacking_training_matrix(
                    train_users,
                    stacking_gt,
                    fusion,
                    negatives_per_user=NEGATIVES_PER_USER,
                )
                print(f"  Training rows: {len(y):,} (positives={int(y.sum()):,})")
                mlflow.log_param("stacking_samples", len(y))
                mlflow.log_param("stacking_positives", int(y.sum()))

            with timer("train LightGBM meta-learner"):
                print("Training LightGBM stacking meta-learner...")
                stacking_cfg = fusion.stacking_cfg
                meta_model = HybridFusion.train_stacking_meta_learner(
                    X,
                    y,
                    stacking_config=stacking_cfg,
                )
                meta_path = fusion.save_meta_learner(meta_model, paths=paths)
                mlflow.log_artifact(str(meta_path), artifact_path="models")

            fusion.meta_learner = meta_model
            print("Skipping hybrid evaluation during training.")
            print("Use scripts/07_evaluate.py for proper offline evaluation.")

            metrics = {}

            fusion.strategy = "weighted"
            config_path = fusion.save_config(
                paths=paths,
                extra={
                    "training": {
                        "n_users": len(train_users),
                        "n_samples": int(len(y)),
                        "n_positives": int(y.sum()),
                        "best_strategy": fusion.strategy,
                        "strategy_metrics": metrics,
                    },
                },
            )
            mlflow.log_artifact(str(config_path), artifact_path="hybrid")

            print("-" * 60)
            for strategy_name, strategy_metrics in metrics.items():
                print(f"{strategy_name} (sample metrics):")
                for key in sorted(strategy_metrics)[:3]:
                    print(f"  {key}: {strategy_metrics[key]:.4f}")
            print(f"Meta-learner: {meta_path}")
            print(f"Hybrid config: {config_path}")

    except FileNotFoundError as exc:
        logger.exception("Missing model or feature artifacts")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        logger.exception("Missing dependency for hybrid training")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Hybrid training failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("Next step: python scripts/07_evaluate.py")
    print("=" * 60)
    logger.info("Hybrid training completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
