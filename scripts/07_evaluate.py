#!/usr/bin/env python
"""
Entry point: full offline evaluation and A/B simulation on temporal test split.

Run from project root (after training pipeline)::

    python scripts/07_evaluate.py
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

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import mlflow
import pandas as pd

from src.config.settings import get_settings
from src.evaluation.offline import OfflineEvaluator
from src.evaluation.simulation import run_ab_simulation, save_ab_simulation_results
from src.monitoring.logger import get_logger
from src.utils.helpers import set_seed, timer
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

def _sanitize_mlflow_metric_name(name: str) -> str:
    """
    MLflow metric names cannot contain reserved characters
    like @, :, spaces, or periods.
    """
    return (
        name.replace("@", "_at_")
            .replace(" ", "_")
            .replace(".", "_")
            .replace(":", "_")
            .replace("-", "_")
            .replace("+", "_")
            .replace("*", "_")
            .replace("/", "_")
            .replace("\\", "_")
            .replace("|", "_")
            .replace("?", "_")
            .replace("!", "_")
    )

def _print_comparison_table(df: pd.DataFrame) -> None:
    """Pretty-print model comparison to the terminal."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print("\nModel comparison (offline, temporal split):")
    print("-" * 60)
    print(df.to_string())
    print("-" * 60)

def debug_hybrid_candidate_overlap(evaluator: OfflineEvaluator, n_users: int = 5):
    """
    Print per-user candidate counts and GT overlap before/after seen filtering.
    Run this before the main evaluation to confirm bugs.
    """
    from src.models.hybrid.fusion import _min_max_normalize
    split = evaluator.split
    hybrid = evaluator.hybrid_model
    test_users = list(split.test_ground_truth.keys())[:n_users]

    print("\n=== HYBRID CANDIDATE OVERLAP DEBUG ===")
    for uid in test_users:
        gt = set(split.test_ground_truth.get(uid, []))
        train_items = split.train_items_by_user.get(uid, set())

        # Raw scores BEFORE seen filter (using full matrix)
        pool = hybrid.candidate_pool
        raw_als  = hybrid._als_scores(uid, pool)
        raw_ncf  = hybrid._ncf_scores(uid, pool)
        raw_cbf  = hybrid._cbf_scores(uid, pool)
        raw_union = set(raw_als) | set(raw_ncf) | set(raw_cbf)

        # After seen filter (current broken behavior)
        filtered_als, filtered_ncf, filtered_cbf = hybrid._channel_scores(uid, pool)
        filtered_union = set(filtered_als) | set(filtered_ncf) | set(filtered_cbf)

        gt_in_raw      = gt & raw_union
        gt_in_filtered = gt & filtered_union
        gt_in_train    = gt & train_items  # test items that are ALSO in full train history

        # Add to debug_hybrid_candidate_overlap in 07_evaluate.py
        als_set = set(raw_als.keys())
        ncf_set = set(raw_ncf.keys())
        overlap = als_set & ncf_set
        print(f"  ALS ∩ NCF candidate overlap: {len(overlap)} / {min(len(als_set), len(ncf_set))}")
        print(f"  ALS candidates: {len(als_set)}")
        print(f"  NCF candidates: {len(ncf_set)}")

        print(f"\nUser {uid}:")
        print(f"  GT items:               {len(gt)}")
        print(f"  GT ∩ train history:     {len(gt_in_train)}  ← these get wiped by seen filter")
        print(f"  Candidates (raw):       {len(raw_union)}")
        print(f"  Candidates (filtered):  {len(filtered_union)}")
        print(f"  GT ∩ candidates (raw):      {len(gt_in_raw)}")
        print(f"  GT ∩ candidates (filtered): {len(gt_in_filtered)}  ← should match raw after fix")
    print("=== END DEBUG ===\n")

def main() -> int:
    setup_logging()
    paths = ProjectPaths()
    paths.make_all()
    settings = get_settings()
    set_seed(int(settings.evaluation.get("simulation", {}).get("random_state", 42)))

    print("=" * 60)
    print("HybridRecSys — Offline Evaluation")
    print("=" * 60)

    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri())
        mlflow.set_experiment("HybridRecSys_Evaluation")

        with mlflow.start_run(run_name="offline_evaluation"):
            evaluator = OfflineEvaluator(paths=paths)

            with timer("offline evaluation (all models)"):
                print("Running temporal split and model evaluation...")
                evaluator.load_models()
                evaluator.build_temporal_split()
                debug_hybrid_candidate_overlap(evaluator)
                results = evaluator.evaluate_all_models()
                comparison_df = evaluator.build_comparison_table(results)
                evaluator.save_results(results, comparison_df=comparison_df)

                for model_name, metrics in results.items():
                    safe_model_name = _sanitize_mlflow_metric_name(model_name)
                    for metric_name, value in metrics.items():
                        safe_metric_name = _sanitize_mlflow_metric_name(metric_name)
                        mlflow.log_metric(
                            f"{safe_model_name}_{safe_metric_name}",
                            float(value)
                        )

                mlflow.log_artifact(str(paths.metrics_json), artifact_path="metrics")
                mlflow.log_artifact(str(paths.comparison_csv), artifact_path="metrics")

            _print_comparison_table(comparison_df)

            with timer("A/B simulation"):
                print("\nRunning A/B simulation (ALS control vs HybridFusion treatment)...")
                from src.evaluation.offline import (
                    _als_trained_item_ids,
                    _als_trained_user_ids,
                    _filter_ground_truth_to_items,
                )

                split = evaluator.split  # type: ignore[union-attr]
                als_users = list(split.test_users)
                ab_ground_truth = split.test_ground_truth
                if evaluator.als_model is not None:
                    known = _als_trained_user_ids(evaluator.als_model)
                    als_users = [u for u in als_users if u in known]
                    ab_ground_truth = _filter_ground_truth_to_items(
                        ab_ground_truth,
                        _als_trained_item_ids(evaluator.als_model),
                    )
                ab_result = run_ab_simulation(
                    split,
                    evaluator.recommend_als,
                    evaluator.recommend_hybrid,
                    control_model_name="ALS",
                    treatment_model_name="HybridFusion",
                    eligible_users=als_users,
                    ground_truth=ab_ground_truth,
                )
                ab_path = save_ab_simulation_results(ab_result, paths=paths)
                mlflow.log_artifact(str(ab_path), artifact_path="metrics")

                print("\nA/B simulation summary (selected metrics):")
                preview = ab_result.results_df.head(8)
                print(preview.to_string(index=False))

            print(f"\nMetrics JSON:    {paths.metrics_json}")
            print(f"Comparison CSV:  {paths.comparison_csv}")
            print(f"A/B results CSV: {paths.artifacts_metrics / 'ab_simulation_results.csv'}")

    except FileNotFoundError as exc:
        logger.exception("Missing data or model artifacts")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("Evaluation failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("=" * 60)
    print("Next step: python scripts/08_generate_explanations.py")
    print("=" * 60)
    logger.info("Offline evaluation completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
