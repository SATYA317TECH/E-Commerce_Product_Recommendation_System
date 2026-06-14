"""
A/B simulation for recommendation models on temporal test users.

Splits test users into control and treatment cohorts and compares metric lifts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.config.settings import get_settings
from src.evaluation.split import TemporalSplit
from src.models.utils.metrics import evaluate_all
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

RecommenderFn = Callable[[str, int], list[str]]


@dataclass
class ABSimulationResult:
    """Container for A/B simulation outputs."""

    results_df: pd.DataFrame
    control_metrics: dict[str, float]
    treatment_metrics: dict[str, float]
    control_users: list[str]
    treatment_users: list[str]


def _assign_cohorts(
    test_users: list[str],
    control_ratio: float,
    random_state: int,
) -> tuple[list[str], list[str]]:
    users = list(test_users)
    rng = np.random.default_rng(random_state)
    rng.shuffle(users)

    n_control = int(len(users) * control_ratio)
    n_control = max(1, min(n_control, len(users) - 1)) if len(users) > 1 else len(users)

    control = users[:n_control]
    treatment = users[n_control:]
    if not treatment and len(users) > 1:
        treatment = [control.pop()]

    return control, treatment


def _evaluate_cohort(
    users: list[str],
    ground_truth: dict[str, list[str]],
    recommender: RecommenderFn,
    *,
    top_k: int,
    k_values: list[int],
) -> dict[str, float]:
    predicted_batch: list[list[str]] = []
    truth_batch: list[list[str]] = []

    for user_id in users:
        truth = ground_truth.get(user_id, [])
        if not truth:
            continue
        predicted_batch.append(recommender(user_id, top_k=top_k))
        truth_batch.append(truth)

    return evaluate_all(predicted_batch, truth_batch, k_values=k_values)


def run_ab_simulation(
    split: TemporalSplit,
    control_recommender: RecommenderFn,
    treatment_recommender: RecommenderFn,
    *,
    control_model_name: str = "control",
    treatment_model_name: str = "treatment",
    top_k: int | None = None,
    n_users: int | None = None,
    control_ratio: float | None = None,
    random_state: int | None = None,
    simulation_config: dict | None = None,
    eligible_users: list[str] | None = None,
    ground_truth: dict[str, list[str]] | None = None,
) -> ABSimulationResult:
    """
    Simulate an A/B test by splitting temporal test users into cohorts.

    Parameters
    ----------
    split:
        Temporal hold-out from ``temporal_train_test_split``.
    control_recommender:
        Recommender for the control arm (e.g. ALS baseline).
    treatment_recommender:
        Recommender for the treatment arm (e.g. HybridFusion).
    """
    cfg = simulation_config or get_settings().evaluation.get("simulation", {})
    k_values = get_settings().evaluation.get("k_values", [5, 10, 20])
    max_k = max(k_values)
    eval_k = int(top_k or max_k)

    ratio = float(control_ratio if control_ratio is not None else cfg.get("control_ratio", 0.5))
    seed = int(random_state if random_state is not None else cfg.get("random_state", 42))
    cap = int(n_users if n_users is not None else cfg.get("n_users", 1000))

    users = list(eligible_users if eligible_users is not None else split.test_users)
    if not users:
        raise ValueError("A/B simulation has no eligible test users.")
    if len(users) > cap:
        rng = np.random.default_rng(seed)
        users = list(rng.choice(users, size=cap, replace=False))

    control_users, treatment_users = _assign_cohorts(users, ratio, seed)
    eval_ground_truth = ground_truth if ground_truth is not None else split.test_ground_truth

    control_metrics = _evaluate_cohort(
        control_users,
        eval_ground_truth,
        control_recommender,
        top_k=eval_k,
        k_values=k_values,
    )
    treatment_metrics = _evaluate_cohort(
        treatment_users,
        eval_ground_truth,
        treatment_recommender,
        top_k=eval_k,
        k_values=k_values,
    )

    rows: list[dict] = []
    all_metrics = sorted(set(control_metrics) | set(treatment_metrics))

    for metric in all_metrics:
        c_val = control_metrics.get(metric, 0.0)
        t_val = treatment_metrics.get(metric, 0.0)
        lift = t_val - c_val
        lift_pct = (lift / c_val * 100.0) if c_val > 0 else 0.0
        rows.append(
            {
                "metric": metric,
                "control_model": control_model_name,
                "treatment_model": treatment_model_name,
                "control_value": c_val,
                "treatment_value": t_val,
                "absolute_lift": lift,
                "relative_lift_pct": lift_pct,
                "n_control_users": len(control_users),
                "n_treatment_users": len(treatment_users),
                "top_k": eval_k,
            }
        )

    results_df = pd.DataFrame(rows)

    logger.info(
        "A/B simulation: control=%s (%s users) treatment=%s (%s users)",
        control_model_name,
        len(control_users),
        treatment_model_name,
        len(treatment_users),
    )

    return ABSimulationResult(
        results_df=results_df,
        control_metrics=control_metrics,
        treatment_metrics=treatment_metrics,
        control_users=control_users,
        treatment_users=treatment_users,
    )


def save_ab_simulation_results(
    result: ABSimulationResult,
    path: Path | None = None,
    *,
    paths: ProjectPaths | None = None,
) -> Path:
    """Write ``ab_simulation_results.csv`` to artifacts/metrics/."""
    project_paths = paths or ProjectPaths()
    target = path or (project_paths.artifacts_metrics / "ab_simulation_results.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    result.results_df.to_csv(target, index=False)
    logger.info("Saved A/B simulation results to %s", target)
    return target
