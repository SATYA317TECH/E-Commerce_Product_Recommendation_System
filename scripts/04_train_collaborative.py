#!/usr/bin/env python
"""
Entry point: train ALS and NCF collaborative filtering models.

Run from project root (after scripts/03_clean_and_features.py)::

    python scripts/04_train_collaborative.py
"""

from __future__ import annotations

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
from src.models.collaborative.als import ALSModel
from src.models.collaborative.ncf import NCFModel
from src.evaluation.recommender_eval import evaluate_recommender
from src.models.utils.save_load import save_model
from src.monitoring.logger import get_logger
from src.utils.helpers import set_seed, timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)


def load_training_artifacts(
    paths: ProjectPaths,
) -> tuple[csr_matrix, object, object]:
    """Load CSR matrix and label encoders from data/features/."""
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

    logger.info(
        "Loaded matrix %s with shape %s, nnz=%s",
        matrix_path,
        matrix.shape,
        matrix.nnz,
    )
    return matrix, user_encoder, item_encoder


def matrix_to_interactions_df(
    matrix: csr_matrix,
    user_encoder: object,
    item_encoder: object,
) -> pd.DataFrame:
    """Convert CSR matrix to interaction DataFrame with string ids."""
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


def build_train_split(
    interactions_df: pd.DataFrame,
    user_encoder: object,
    item_encoder: object,
    *,
    test_ratio: float,
    random_state: int,
    min_user_interactions: int,
) -> tuple[pd.DataFrame, dict[str, list[str]], csr_matrix]:
    """Hold-out split using existing encoders (filter to train pairs only)."""
    rng = np.random.default_rng(random_state)
    train_rows: list[pd.DataFrame] = []
    test_ground_truth: dict[str, list[str]] = {}

    for user_id, group in interactions_df.groupby("user_id"):
        if len(group) < min_user_interactions:
            continue
        n_test = max(1, int(len(group) * test_ratio))
        indices = np.arange(len(group))
        test_idx = set(rng.choice(indices, size=n_test, replace=False))

        test_ground_truth[str(user_id)] = (
            group.iloc[list(test_idx)]["item_id"].astype(str).tolist()
        )
        train_rows.append(group.iloc[[i not in test_idx for i in indices]])

    train_df = pd.concat(train_rows, ignore_index=True)

    user_idx = user_encoder.transform(train_df["user_id"].astype(str))
    item_idx = item_encoder.transform(train_df["item_id"].astype(str))
    scores = train_df["score"].astype(np.float32).values

    train_matrix = csr_matrix(
        (scores, (user_idx, item_idx)),
        shape=(len(user_encoder.classes_), len(item_encoder.classes_)),
        dtype=np.float32,
    )
    return train_df, test_ground_truth, train_matrix


def log_metrics_to_mlflow(metrics: dict[str, float], prefix: str) -> None:
    """Log evaluation metrics with a model prefix."""
    for key, value in metrics.items():
        safe_key = (key.replace("@", "_at_").replace(" ", "_").replace(".", "_"))
        safe_key = safe_key.replace(":", "_")
        metric_name = f"{prefix}_{safe_key}"
        mlflow.log_metric(metric_name, float(value))


def log_params_to_mlflow(params: dict, prefix: str) -> None:
    """Log hyperparameters with a model prefix."""
    for key, value in params.items():
        mlflow.log_param(f"{prefix}_{key}", value)


def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()
    settings = get_settings()
    collab_cfg = settings.collaborative
    split_cfg = collab_cfg["train_test_split"]
    k_values = settings.evaluation.get("k_values", [5, 10, 20])
    max_k = max(k_values)

    set_seed(int(collab_cfg["als"].get("random_state", 42)))

    print("=" * 60)
    print("HybridRecSys — Train Collaborative Models (ALS + NCF)")
    print("=" * 60)

    try:
        with timer("load feature matrix"):
            matrix, user_encoder, item_encoder = load_training_artifacts(paths)
            interactions_df = matrix_to_interactions_df(
                matrix, user_encoder, item_encoder
            )
            print(f"  Interactions: {len(interactions_df):,}")

        with timer("train/test split"):
            train_df, test_gt, train_matrix = build_train_split(
                interactions_df,
                user_encoder,
                item_encoder,
                test_ratio=float(split_cfg.get("test_ratio", 0.2)),
                random_state=int(collab_cfg["als"].get("random_state", 42)),
                min_user_interactions=int(split_cfg.get("min_user_interactions", 5)),
            )
            print(f"  Train pairs: {len(train_df):,} | Test users: {len(test_gt):,}")

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri())
        mlflow.set_experiment("HybridRecSys_Collaborative")

        with mlflow.start_run(run_name="train_collaborative"):
            # --- ALS ---
            with timer("train ALS"):
                print("Training ALS...")
                als_model = ALSModel()
                log_params_to_mlflow(als_model.config, "als")
                als_model.fit(train_matrix, user_encoder=user_encoder, item_encoder=item_encoder)

            with timer("evaluate ALS"):
                print("Evaluating ALS...")
                als_metrics = evaluate_recommender(
                    als_model, test_gt, top_k=max_k, model_name="ALS"
                )
                log_metrics_to_mlflow(als_metrics, "als")

            als_artifact = save_model(als_model, paths.als_model)
            mlflow.log_artifact(str(als_artifact), artifact_path="models")

            # --- NCF ---
            with timer("train NCF"):
                print("Training NCF...")
                ncf_model = NCFModel()
                log_params_to_mlflow(ncf_model.config, "ncf")
                ncf_model.fit(train_df)

            with timer("evaluate NCF"):
                print("Evaluating NCF...")
                ncf_metrics = evaluate_recommender(
                    ncf_model, test_gt, top_k=max_k, model_name="NCF"
                )
                log_metrics_to_mlflow(ncf_metrics, "ncf")

            ncf_bundle = ncf_model.state_dict_bundle()
            ncf_artifact = save_model(ncf_bundle, paths.ncf_model)
            mlflow.log_artifact(str(ncf_artifact), artifact_path="models")

            print("-" * 60)
            print("ALS metrics (sample):")
            for key in sorted(als_metrics)[:4]:
                print(f"  {key}: {als_metrics[key]:.4f}")
            print("NCF metrics (sample):")
            for key in sorted(ncf_metrics)[:4]:
                print(f"  {key}: {ncf_metrics[key]:.4f}")
            print(f"ALS model: {als_artifact}")
            print(f"NCF model: {ncf_artifact}")

    except FileNotFoundError as exc:
        logger.exception("Missing feature artifacts")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Collaborative training failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("Next step: python scripts/05_train_content.py")
    print("=" * 60)
    logger.info("Collaborative training completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
