"""
Recommendation evaluation metrics — single source of truth for the project.

All metric functions accept ranked predicted item lists and ground-truth relevant items.
Never redefine these metrics in evaluation scripts or elsewhere.
"""

from __future__ import annotations

import math
from typing import Any, Hashable, Sequence

# Type aliases for ranked item identifiers (str, int, etc.)
ItemId = Hashable
PredictedList = Sequence[ItemId]
GroundTruthList = Sequence[ItemId]
BatchPredicted = Sequence[PredictedList]
BatchGroundTruth = Sequence[GroundTruthList]


def _is_batch(
    predicted: PredictedList | BatchPredicted,
    ground_truth: GroundTruthList | BatchGroundTruth,
) -> bool:
    """Return True when inputs are collections of per-user lists."""
    if not predicted or not ground_truth:
        return False
    first_pred = predicted[0]
    first_truth = ground_truth[0]
    return isinstance(first_pred, (list, tuple, set)) and not isinstance(
        first_pred, (str, bytes)
    ) and isinstance(first_truth, (list, tuple, set)) and not isinstance(
        first_truth, (str, bytes)
    )


def _to_relevance_vector(
    predicted: PredictedList,
    ground_truth: GroundTruthList,
    k: int,
) -> list[int]:
    """Binary relevance vector for the first k predicted items."""
    gt_set = set(ground_truth)
    return [1 if item in gt_set else 0 for item in predicted[:k]]


def _dcg(relevances: Sequence[int], k: int) -> float:
    """Discounted cumulative gain at k."""
    score = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            score += (2**rel - 1) / math.log2(i + 2)
    return score


def ndcg_at_k(
    predicted: PredictedList,
    ground_truth: GroundTruthList,
    k: int,
) -> float:
    """
    Normalized discounted cumulative gain at k.

    Parameters
    ----------
    predicted:
        Ranked list of recommended item ids (best first).
    ground_truth:
        List of relevant item ids for the user.
    k:
        Cut-off rank.
    """
    if k <= 0:
        return 0.0

    gt_set = set(ground_truth)
    if not gt_set:
        return 0.0

    relevances = _to_relevance_vector(predicted, ground_truth, k)
    dcg = _dcg(relevances, k)

    ideal_length = min(len(gt_set), k)
    ideal_relevances = [1] * ideal_length + [0] * (k - ideal_length)
    idcg = _dcg(ideal_relevances, k)

    if idcg <= 0.0:
        return 0.0
    return dcg / idcg


def precision_at_k(
    predicted: PredictedList,
    ground_truth: GroundTruthList,
    k: int,
) -> float:
    """
    Precision at k: fraction of top-k recommendations that are relevant.
    """
    if k <= 0:
        return 0.0

    gt_set = set(ground_truth)
    if not gt_set:
        return 0.0

    top_k = predicted[:k]
    hits = sum(1 for item in top_k if item in gt_set)
    return hits / k


def recall_at_k(
    predicted: PredictedList,
    ground_truth: GroundTruthList,
    k: int,
) -> float:
    """
    Recall at k: fraction of relevant items found in top-k.
    """
    if k <= 0:
        return 0.0

    gt_set = set(ground_truth)
    if not gt_set:
        return 0.0

    top_k = predicted[:k]
    hits = sum(1 for item in top_k if item in gt_set)
    return hits / len(gt_set)


def average_precision_at_k(
    predicted: PredictedList,
    ground_truth: GroundTruthList,
    k: int,
) -> float:
    """Average precision at k for a single user."""
    if k <= 0:
        return 0.0

    gt_set = set(ground_truth)
    if not gt_set:
        return 0.0

    hits = 0
    sum_precision = 0.0
    for rank, item in enumerate(predicted[:k], start=1):
        if item in gt_set:
            hits += 1
            sum_precision += hits / rank

    return sum_precision / min(len(gt_set), k)


def map_at_k(
    predicted: PredictedList,
    ground_truth: GroundTruthList,
    k: int,
) -> float:
    """
    Mean average precision at k.

    For a single user this equals average precision at k.
    """
    return average_precision_at_k(predicted, ground_truth, k)


def _mean_metric(
    metric_fn: Any,
    predicted_batch: BatchPredicted,
    ground_truth_batch: BatchGroundTruth,
    k: int,
) -> float:
    """Average a per-user metric across users (skip empty ground truth)."""
    scores: list[float] = []
    for pred, truth in zip(predicted_batch, ground_truth_batch):
        if not truth:
            continue
        scores.append(float(metric_fn(pred, truth, k)))
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def evaluate_all(
    predicted: PredictedList | BatchPredicted,
    ground_truth: GroundTruthList | BatchGroundTruth,
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """
    Evaluate all metrics at each k.

    Parameters
    ----------
    predicted:
        Single ranked list, or list of ranked lists (one per user).
    ground_truth:
        Single relevant-item list, or list of relevant-item lists.
    k_values:
        Cut-off ranks (default [5, 10, 20]).

    Returns
    -------
    dict
        Keys like ``ndcg@10``, ``precision@5``, ``recall@20``, ``map@10``.
    """
    if k_values is None:
        k_values = [5, 10, 20]

    results: dict[str, float] = {}
    batch_mode = _is_batch(predicted, ground_truth)

    metric_fns = {
        "ndcg": ndcg_at_k,
        "precision": precision_at_k,
        "recall": recall_at_k,
        "map": map_at_k,
    }

    for k in k_values:
        for name, fn in metric_fns.items():
            key = f"{name}@{k}"
            if batch_mode:
                results[key] = _mean_metric(
                    fn,
                    predicted,  # type: ignore[arg-type]
                    ground_truth,  # type: ignore[arg-type]
                    k,
                )
            else:
                results[key] = float(
                    fn(
                        predicted,  # type: ignore[arg-type]
                        ground_truth,  # type: ignore[arg-type]
                        k,
                    )
                )

    return results
