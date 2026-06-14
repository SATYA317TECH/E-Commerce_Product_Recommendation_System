"""
Batch evaluation helpers for collaborative recommenders with timing breakdowns.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np

from src.config.settings import get_settings
from src.models.collaborative.als import ALSModel
from src.models.collaborative.ncf import NCFModel
from src.models.utils.metrics import evaluate_all
from src.monitoring.logger import get_logger
from src.utils.helpers import timer

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)

DEFAULT_MAX_EVAL_USERS = 2000


def _sample_eval_users(
    test_ground_truth: dict[str, list[str]],
    max_eval_users: int,
    random_state: int,
) -> list[str]:
    """Return eval user ids, subsampled when test set exceeds max_eval_users."""
    eval_users = list(test_ground_truth.keys())
    if len(eval_users) > max_eval_users:
        rng = np.random.default_rng(random_state)
        eval_users = list(rng.choice(eval_users, size=max_eval_users, replace=False))
        logger.info(
            "Subsampled evaluation to %s users (of %s)",
            len(eval_users),
            len(test_ground_truth),
        )
    return eval_users


def _predictions_for_users(
    recommender: ALSModel | NCFModel,
    eval_users: list[str],
    *,
    top_k: int,
    model_name: str,
) -> list[list[str]]:
    """Generate top-k lists aligned with eval_users order."""
    if isinstance(recommender, NCFModel):
        pair_batch_size = int(
            recommender.config.get("eval_pair_batch_size", 65_536)
        )
        user_chunk_size = int(recommender.config.get("eval_user_chunk_size", 256))
        item_chunk_size = int(recommender.config.get("eval_item_chunk_size", 512))
        return recommender.recommend_batch(
            eval_users,
            top_k=top_k,
            pair_batch_size=pair_batch_size,
            user_chunk_size=user_chunk_size,
            item_chunk_size=item_chunk_size,
        )

    predicted_batch: list[list[str]] = []
    for user_id in eval_users:
        predicted_batch.append(recommender.recommend(user_id, top_k=top_k))
    return predicted_batch


def evaluate_recommender(
    recommender: ALSModel | NCFModel,
    test_ground_truth: dict[str, list[str]],
    *,
    top_k: int,
    model_name: str,
    max_eval_users: int = DEFAULT_MAX_EVAL_USERS,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Evaluate a fitted recommender on held-out users.

    NCF uses batched tensor scoring across the catalog; ALS uses per-user recommend
    (already fast via implicit). Logs wall time for scoring/ranking vs metrics.
    """
    eval_users = _sample_eval_users(test_ground_truth, max_eval_users, random_state)
    if eval_users and len(eval_users) <= max_eval_users:
        logger.info(
            "Evaluating %s on %s users",
            model_name,
            len(eval_users),
        )

    truth_batch = [test_ground_truth[user_id] for user_id in eval_users]

    t0 = time.perf_counter()
    with timer(f"{model_name} scoring and ranking"):
        predicted_batch = _predictions_for_users(
            recommender,
            eval_users,
            top_k=top_k,
            model_name=model_name,
        )
    scoring_ranking_s = time.perf_counter() - t0
    logger.info(
        "%s scoring+ranking: %.3fs (%s users, top_k=%s)",
        model_name,
        scoring_ranking_s,
        len(eval_users),
        top_k,
    )

    t1 = time.perf_counter()
    with timer(f"{model_name} metric computation"):
        k_values = get_settings().evaluation.get("k_values", [5, 10, 20])
        metrics = evaluate_all(predicted_batch, truth_batch, k_values=k_values)
    metrics_s = time.perf_counter() - t1
    logger.info(
        "%s metric computation: %.3fs",
        model_name,
        metrics_s,
    )

    logger.info("%s evaluation: %s", model_name, metrics)
    return metrics
