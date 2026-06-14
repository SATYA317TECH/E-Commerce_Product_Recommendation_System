#!/usr/bin/env python
"""
Entry point: build FAISS content index and evaluate item-item similarity.

Run from project root (after scripts/03_clean_and_features.py)::

    python scripts/05_train_content.py
"""

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
from scipy.sparse import csr_matrix, load_npz

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config.settings import get_settings
from src.models.content.similarity import ContentModel
from src.models.utils.metrics import evaluate_all
from src.models.utils.save_load import load_embeddings
from src.monitoring.logger import get_logger
from src.utils.helpers import set_seed, timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

MAX_EVAL_ITEMS = 500
MIN_COOCCURRENCE = 2


def _sanitize_mlflow_metric_name(name: str) -> str:
    """MLflow metric keys cannot contain @ or other reserved characters."""
    return (
        name.replace("@", "_at_")
        .replace(" ", "_")
        .replace(".", "_")
        .replace(":", "_")
    )


def load_embeddings_and_ids(
    paths: ProjectPaths,
) -> tuple[np.ndarray, list[str]]:
    """Load product embeddings and aligned item id list."""
    emb_path = paths.product_embeddings
    id_path = paths.embedding_item_ids

    for path in (emb_path, id_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing embedding artifact: {path}. "
                "Run scripts/03_clean_and_features.py first."
            )

    embeddings = load_embeddings(emb_path)
    item_ids = joblib.load(id_path)
    item_ids = [str(i) for i in item_ids]

    if len(item_ids) != embeddings.shape[0]:
        raise ValueError(
            f"item_ids ({len(item_ids)}) and embeddings rows ({embeddings.shape[0]}) "
            "are misaligned."
        )

    logger.info("Loaded embeddings %s shape=%s", emb_path, embeddings.shape)
    return embeddings.astype(np.float32), item_ids


def build_cooccurrence_ground_truth(
    matrix: csr_matrix,
    item_encoder: object,
    *,
    min_cooccurrence: int = MIN_COOCCURRENCE,
    max_neighbors: int = 20,
) -> dict[str, list[str]]:
    """
    Build item → related items ground truth from shared user interactions.

    Two items are related if they are interacted with by at least
    ``min_cooccurrence`` common users.

    ``item_encoder`` must be the item LabelEncoder (matrix column indices → ASIN).
    Using ``user_encoder`` here maps column indices to reviewer IDs and breaks FAISS lookup.
    """
    coo = matrix.tocoo()
    n_items = matrix.shape[1]

    user_to_items: dict[int, set[int]] = {}
    for user_idx, item_idx in zip(coo.row, coo.col):
        user_to_items.setdefault(int(user_idx), set()).add(int(item_idx))

    item_pair_counts: dict[tuple[int, int], int] = {}
    for items in user_to_items.values():
        item_list = list(items)
        for i in range(len(item_list)):
            for j in range(i + 1, len(item_list)):
                a, b = item_list[i], item_list[j]
                pair = (a, b) if a < b else (b, a)
                item_pair_counts[pair] = item_pair_counts.get(pair, 0) + 1

    neighbors: dict[int, list[tuple[int, int]]] = {idx: [] for idx in range(n_items)}
    for (a, b), count in item_pair_counts.items():
        if count >= min_cooccurrence:
            neighbors[a].append((b, count))
            neighbors[b].append((a, count))

    ground_truth: dict[str, list[str]] = {}
    for item_idx, neigh_list in neighbors.items():
        if not neigh_list:
            continue
        neigh_list.sort(key=lambda x: x[1], reverse=True)
        top_neighbors = [n[0] for n in neigh_list[:max_neighbors]]
        item_id = str(item_encoder.inverse_transform([item_idx])[0])
        neighbor_ids = item_encoder.inverse_transform(top_neighbors).tolist()
        ground_truth[item_id] = [str(n) for n in neighbor_ids]

    logger.info(
        "Built co-occurrence ground truth for %s items (of %s total)",
        len(ground_truth),
        n_items,
    )
    return ground_truth


def evaluate_content_model(
    model: ContentModel,
    ground_truth: dict[str, list[str]],
    *,
    top_k: int,
) -> dict[str, float]:
    """Evaluate item-item recommendations against co-occurrence ground truth."""
    # Only evaluate seed items present in the FAISS id map (embedding catalog).
    indexed_items = set(model.item_id_to_idx.keys())
    eval_items = [item_id for item_id in ground_truth if item_id in indexed_items]
    if len(eval_items) > MAX_EVAL_ITEMS:
        rng = np.random.default_rng(42)
        eval_items = list(rng.choice(eval_items, size=MAX_EVAL_ITEMS, replace=False))
        logger.info(
            "Evaluating content model on %s sampled items (%s in ground truth, %s indexed)",
            len(eval_items),
            len(ground_truth),
            len(indexed_items),
        )

    predicted_batch: list[list[str]] = []
    truth_batch: list[list[str]] = []

    for item_id in eval_items:
        truth = ground_truth[item_id]
        if not truth:
            continue
        preds = model.recommend(item_id, top_k=top_k)
        predicted_batch.append(preds)
        truth_batch.append(truth)

    k_values = get_settings().evaluation.get("k_values", [5, 10, 20])
    metrics = evaluate_all(predicted_batch, truth_batch, k_values=k_values)
    logger.info("Content model evaluation: %s", metrics)
    return metrics


def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()
    settings = get_settings()
    k_values = settings.evaluation.get("k_values", [5, 10, 20])
    max_k = max(k_values)

    set_seed(42)

    print("=" * 60)
    print("HybridRecSys — Train Content Model (FAISS IVFFlat)")
    print("=" * 60)

    try:
        with timer("load embeddings"):
            embeddings, item_ids = load_embeddings_and_ids(paths)
            print(f"  Products indexed: {len(item_ids):,}")
            print(f"  Embedding dim:    {embeddings.shape[1]}")

        with timer("build FAISS index"):
            print("Building IVFFlat FAISS index...")
            content_model = ContentModel()
            content_model.build_index(embeddings, item_ids)

        with timer("load interaction matrix for evaluation"):
            matrix_path = paths.user_item_matrix
            # Column index → ASIN; must match CSR matrix columns (not user_encoder.pkl).
            item_encoder_path = paths.data_features / "item_encoder.pkl"
            if matrix_path.is_file() and item_encoder_path.is_file():
                matrix = load_npz(matrix_path)
                if not isinstance(matrix, csr_matrix):
                    matrix = csr_matrix(matrix)
                item_encoder = joblib.load(item_encoder_path)
                ground_truth = build_cooccurrence_ground_truth(matrix, item_encoder)
            else:
                logger.warning(
                    "User-item matrix or item_encoder.pkl not found — skipping evaluation"
                )
                ground_truth = {}

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri())
        mlflow.set_experiment("HybridRecSys_Content")

        with mlflow.start_run(run_name="train_content"):
            for key, value in content_model.faiss_config.items():
                mlflow.log_param(f"faiss_{key}", value)

            metrics: dict[str, float] = {}
            if ground_truth:
                with timer("evaluate content model"):
                    print("Evaluating item-item similarity...")
                    metrics = evaluate_content_model(
                        content_model,
                        ground_truth,
                        top_k=max_k,
                    )
                    for name, value in metrics.items():
                        safe_name = _sanitize_mlflow_metric_name(name)
                        mlflow.log_metric(f"content_{safe_name}", float(value))

            with timer("save artifacts"):
                artifact_paths = content_model.save_artifacts(paths)
                mlflow.log_artifact(str(artifact_paths["faiss_index"]), artifact_path="faiss")
                mlflow.log_artifact(str(artifact_paths["id_map"]), artifact_path="faiss")

            print("-" * 60)
            if metrics:
                print("Content metrics (sample):")
                for key in sorted(metrics)[:4]:
                    print(f"  {key}: {metrics[key]:.4f}")
            else:
                print("Evaluation skipped (no ground truth available).")
            print(f"FAISS index: {paths.faiss_index}")
            print(f"ID map:      {paths.faiss_id_map}")

    except FileNotFoundError as exc:
        logger.exception("Missing feature artifacts")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Content training failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("Next step: python scripts/06_train_hybrid.py")
    print("=" * 60)
    logger.info("Content training completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
