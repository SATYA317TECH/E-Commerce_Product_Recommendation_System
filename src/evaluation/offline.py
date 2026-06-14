"""
Offline evaluation of all recommendation models on a temporal test split.

Metrics are imported only from ``src.models.utils.metrics`` — never redefined here.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import pandas as pd

from src.config.settings import get_settings
from src.evaluation.split import (
    TemporalSplit,
    load_interactions,
    load_interactions_aligned_to_training_matrix,
    temporal_train_test_split,
)
from src.models.collaborative.als import ALSModel
from src.models.collaborative.ncf import NCFModel
from src.models.content.similarity import ContentModel
from src.models.hybrid.fusion import COMPARISON_STRATEGIES, HybridFusion
from src.models.utils.metrics import evaluate_all
from src.models.utils.save_load import load_model
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

MAX_EVAL_USERS = 2000
CONTENT_SEED_ITEMS = 5


def _als_trained_user_ids(als_model: ALSModel) -> set[str]:
    """
    User ids the fitted ALS model can score (sklearn LabelEncoder classes).

    ALSModel does not expose ``user_id_to_idx``; training stores encoders only.
    """
    if als_model.user_encoder is None:
        return set()
    return {str(uid) for uid in als_model.user_encoder.classes_}


def _ncf_trained_user_ids(ncf_model: NCFModel) -> set[str]:
    """User ids seen during NCF training."""
    if ncf_model._user_id_to_idx:
        return set(ncf_model._user_id_to_idx.keys())
    if ncf_model.user_encoder is not None:
        return {str(uid) for uid in ncf_model.user_encoder.classes_}
    return set()


def _als_trained_item_ids(als_model: ALSModel) -> set[str]:
    """Item ids (ASINs) the fitted ALS model can recommend."""
    if als_model.item_encoder is None:
        return set()
    return {str(iid) for iid in als_model.item_encoder.classes_}


def _ncf_trained_item_ids(ncf_model: NCFModel) -> set[str]:
    """Item ids seen during NCF training."""
    if ncf_model.item_encoder is not None:
        return {str(iid) for iid in ncf_model.item_encoder.classes_}
    return set()


def _filter_ground_truth_to_items(
    ground_truth: dict[str, list[str]],
    valid_items: set[str],
) -> dict[str, list[str]]:
    """Keep only test labels that exist in the model (or FAISS) catalog."""
    filtered: dict[str, list[str]] = {}
    for user_id, items in ground_truth.items():
        kept = [str(item) for item in items if str(item) in valid_items]
        if kept:
            filtered[user_id] = kept
    return filtered


def _filter_users_to_trained(
    users: list[str],
    valid_users: set[str],
    *,
    model_name: str,
) -> list[str]:
    """Keep only test users the model was trained on (avoids empty recommend())."""
    filtered = [user_id for user_id in users if user_id in valid_users]
    logger.info(
        "%s evaluation: %s / %s test users known to trained model",
        model_name,
        len(filtered),
        len(users),
    )
    return filtered


class RecommenderFn(Protocol):
    def __call__(self, user_id: str, top_k: int) -> list[str]: ...


class OfflineEvaluator:
    """
    Load trained models and evaluate them on a temporal hold-out set.
    """

    MODEL_NAMES = ("ALS", "NCF", "ContentModel", "HybridFusion")

    def __init__(self, paths: ProjectPaths | None = None) -> None:
        self.paths = paths or ProjectPaths()
        self.settings = get_settings()
        self.k_values = self.settings.evaluation.get("k_values", [5, 10, 20])
        self.max_k = max(self.k_values)
        self._full_user_history: dict[str, set[str]] | None = None
        self.als_model: ALSModel | None = None
        self.ncf_model: NCFModel | None = None
        self.content_model: ContentModel | None = None
        self.hybrid_model: HybridFusion | None = None
        self.split: TemporalSplit | None = None

    def _build_full_user_history(self) -> None:
        """
        Build the complete user→item history from the ALS training matrix.
        This covers ALL interactions the ALS model was trained on, not just
        the 90-day temporal training window.

        Must be called after load_models() and before any recommend_als call.
        """
        if self.als_model is None or self.als_model.matrix is None:
            return
        matrix = self.als_model.matrix       # CSR, shape (n_users, n_items)
        user_enc = self.als_model.user_encoder
        item_enc = self.als_model.item_encoder
        if user_enc is None or item_enc is None:
            return

        coo = matrix.tocoo()
        history: dict[str, set[str]] = {}
        user_ids = user_enc.inverse_transform(coo.row)
        item_ids = item_enc.inverse_transform(coo.col)
        for uid, iid in zip(user_ids, item_ids):
            key = str(uid)
            if key not in history:
                history[key] = set()
            history[key].add(str(iid))
        self._full_user_history = history
        logger.info(
            "Built full user history from ALS matrix: %s users, %s items",
            len(history),
            sum(len(v) for v in history.values()),
        )

    def load_models(self) -> OfflineEvaluator:
        """Load ALS, NCF, content, and hybrid artifacts from disk."""
        als_path = self.paths.als_model
        ncf_path = self.paths.ncf_model

        if not als_path.is_file():
            raise FileNotFoundError(f"ALS model not found: {als_path}")
        if not ncf_path.is_file():
            raise FileNotFoundError(f"NCF model not found: {ncf_path}")

        self.als_model = load_model(als_path)
        ncf_bundle = load_model(ncf_path)
        self.ncf_model = NCFModel()
        self.ncf_model.load_state_dict_bundle(ncf_bundle)

        self.content_model = ContentModel().load_artifacts(self.paths)
        self.hybrid_model = HybridFusion(paths=self.paths).load_models()
        
        logger.info("Loaded all models for offline evaluation")
        self._build_full_user_history()   # ADD THIS after loading ALS
        return self

    def build_temporal_split(
        self,
        interactions: pd.DataFrame | None = None,
        *,
        cutoff_date: int | None = None,
        align_to_training_catalog: bool = True,
    ) -> TemporalSplit:
        """
        Create or reuse the temporal train/test split.

        By default, interactions are restricted to the ALS/NCF training catalog
        (``user_item_matrix`` encoders) so test labels overlap recommendable items.
        """
        if interactions is not None:
            df = interactions
        elif align_to_training_catalog:
            df = load_interactions_aligned_to_training_matrix(self.paths)
        else:
            df = load_interactions(self.paths)
        self.split = temporal_train_test_split(df, cutoff_date=cutoff_date)
        # CRITICAL: inject temporal-aware seen-items into hybrid so it doesn't
        # filter out test candidates that happen to be in the full matrix.
        if self.hybrid_model is not None:
            self.hybrid_model.set_train_items_by_user(self.split.train_items_by_user)

        return self.split
    
    def _filter_seen(
        self,
        ranked: list[str],
        user_id: str,
        *,
        top_k: int,
        use_full_history: bool = False,   # NEW parameter
    ) -> list[str]:
        if use_full_history and self._full_user_history is not None:
            seen = self._full_user_history.get(user_id, set())
        elif self.split is not None:
            seen = self.split.train_items_by_user.get(user_id, set())
        else:
            seen = set()
        filtered = [item for item in ranked if item not in seen]
        return filtered[:top_k]

    def recommend_als(self, user_id: str, top_k: int) -> list[str]:
        if self.als_model is None:
            raise RuntimeError("ALS model not loaded")
        pool_k = min(top_k * 10, 500)  # larger pool after removing double-filter waste
        # Use filter_seen=False since _filter_seen below handles exclusion correctly
        recs_with_scores = self.als_model.recommend_with_scores(user_id, top_k=pool_k, filter_seen=False)
        recs = [r.item_id for r in recs_with_scores]
        # Use full ALS matrix history, not just the 90-day temporal window
        return self._filter_seen(recs, user_id, top_k=top_k, use_full_history=True)

    def recommend_ncf(self, user_id: str, top_k: int) -> list[str]:
        if self.ncf_model is None:
            raise RuntimeError("NCF model not loaded")
        pool_k = self.ncf_model._n_items  # score all items
        recs = self.ncf_model.recommend(user_id, top_k=pool_k)
        # Use full history from ALS matrix if available (ALS and NCF share the training catalog)
        return self._filter_seen(recs, user_id, top_k=top_k, use_full_history=True)

    def recommend_content(self, user_id: str, top_k: int) -> list[str]:
        if self.content_model is None or self.split is None:
            raise RuntimeError("Content model or split not ready")

        train_items = list(self.split.train_items_by_user.get(user_id, set()))
        if not train_items:
            return []

        seeds = train_items[:CONTENT_SEED_ITEMS]
        seen = set(train_items)
        aggregated: dict[str, float] = defaultdict(float)

        indexed_items = set(self.content_model.item_id_to_idx.keys())
        valid_seeds = [seed for seed in seeds if seed in indexed_items]
        logger.debug(
            "ContentModel user=%s: %s / %s FAISS-indexed seeds",
            user_id,
            len(valid_seeds),
            len(seeds),
        )

        for seed in valid_seeds:
        
            recs = self.content_model.recommend_with_scores(
                seed,
                top_k=top_k * 3
            )
        
            if not recs:
                continue
            
            for rec in recs:
            
                if rec.item_id in seen:
                    continue
                
                aggregated[rec.item_id] = max(
                    aggregated[rec.item_id],
                    rec.score
                )

        ranked = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)
        return [item_id for item_id, _ in ranked[:top_k]]

    def recommend_hybrid(self, user_id: str, top_k: int) -> list[str]:
        if self.hybrid_model is None:
            raise RuntimeError("Hybrid model not loaded")
        # Inject the FULL ALS training history as seen-items override.
        # This ensures hybrid seen-filter matches standalone ALS behaviour
        # and prevents the inflated leakage metrics from the partial
        # temporal-split train_items_by_user history.
        if self._full_user_history is not None:
            seen = self._full_user_history.get(str(user_id), set())
            return self.hybrid_model.recommend(
                user_id,
                top_k=top_k,
                seen_items_override=seen,
            )
        # Fallback: no full history built — call without override
        return self.hybrid_model.recommend(user_id, top_k=top_k)

    def get_recommender(self, model_name: str) -> RecommenderFn:
        mapping: dict[str, RecommenderFn] = {
            "ALS": self.recommend_als,
            "NCF": self.recommend_ncf,
            "ContentModel": self.recommend_content,
            "HybridFusion": self.recommend_hybrid,
        }
        key = model_name.strip()
        if key not in mapping:
            raise ValueError(f"Unknown model: {model_name}. Expected one of {self.MODEL_NAMES}")
        return mapping[key]

    def evaluate_model(
        self,
        model_name: str,
        *,
        test_users: list[str] | None = None,
        top_k: int | None = None,
    ) -> dict[str, float]:
        """Evaluate a single model; metrics from ``evaluate_all`` only."""
        if self.split is None:
            raise RuntimeError("Temporal split not built. Call build_temporal_split() first.")

        k = int(top_k or self.max_k)
        users = list(test_users or self.split.test_users)

        # Restrict to users each model was trained on (temporal test users are global).
        if model_name == "ALS" and self.als_model is not None:
            users = _filter_users_to_trained(
                users,
                _als_trained_user_ids(self.als_model),
                model_name="ALS",
            )
        elif model_name == "NCF" and self.ncf_model is not None:
            users = _filter_users_to_trained(
                users,
                _ncf_trained_user_ids(self.ncf_model),
                model_name="NCF",
            )
        elif model_name == "HybridFusion":
            als_known = (
                _als_trained_user_ids(self.als_model)
                if self.als_model is not None
                else set()
            )
            ncf_known = (
                _ncf_trained_user_ids(self.ncf_model)
                if self.ncf_model is not None
                else set()
            )
            valid_users = als_known & ncf_known if als_known and ncf_known else als_known or ncf_known
            users = _filter_users_to_trained(users, valid_users, model_name="HybridFusion")
        elif model_name == "ContentModel" and self.content_model is not None:
            indexed_items = set(self.content_model.item_id_to_idx.keys())
            filtered_users: list[str] = []
            for user_id in users:
                train_items = self.split.train_items_by_user.get(user_id, set())
                if any(item in indexed_items for item in train_items):
                    filtered_users.append(user_id)
            logger.info(
                "ContentModel evaluation: %s / %s users with FAISS-indexed train seeds",
                len(filtered_users),
                len(users),
            )
            users = filtered_users

        if not users:
            logger.warning(
                "%s: no eval users overlap trained model coverage; returning zero metrics",
                model_name,
            )
            return {f"{name}@{k}": 0.0 for k in self.k_values for name in ("ndcg", "precision", "recall", "map")}

        if len(users) > MAX_EVAL_USERS:
            rng = np.random.default_rng(42)
            users = list(rng.choice(users, size=MAX_EVAL_USERS, replace=False))
            logger.info("Subsampled eval users to %s for %s", len(users), model_name)

        test_gt = {
            user_id: self.split.test_ground_truth.get(user_id, [])
            for user_id in users
        }
        test_gt = {uid: truth for uid, truth in test_gt.items() if truth}

        if model_name == "ALS" and self.als_model is not None:
            test_gt = _filter_ground_truth_to_items(
                test_gt, _als_trained_item_ids(self.als_model)
            )
            return self._evaluate_user_recommender(
                self.recommend_als,
                test_gt,
                top_k=k,
                model_name="ALS",
            )
        if model_name == "NCF" and self.ncf_model is not None:
            test_gt = _filter_ground_truth_to_items(
                test_gt, _ncf_trained_item_ids(self.ncf_model)
            )
            return self._evaluate_user_recommender(
                self.recommend_ncf,
                test_gt,
                top_k=k,
                model_name="NCF",
            )

        if model_name == "HybridFusion":
            catalog: set[str] = set()
            if self.als_model is not None:
                catalog = _als_trained_item_ids(self.als_model)
            if self.ncf_model is not None:
                ncf_items = _ncf_trained_item_ids(self.ncf_model)
                # Use INTERSECTION: only items both models can score
                # so the fused ranking actually covers the GT label space
                catalog = catalog & ncf_items if catalog else ncf_items
                
            test_gt = _filter_ground_truth_to_items(test_gt, catalog)
            return self._evaluate_user_recommender(
                self.recommend_hybrid,
                test_gt,
                top_k=k,
                model_name="HybridFusion",
            )

        if model_name == "ContentModel" and self.content_model is not None:
            indexed = set(self.content_model.item_id_to_idx.keys())
            test_gt = _filter_ground_truth_to_items(test_gt, indexed)

        recommender = self.get_recommender(model_name)
        predicted_batch: list[list[str]] = []
        truth_batch: list[list[str]] = []

        for user_id in test_gt:
            truth = test_gt[user_id]
            if not truth:
                continue
            preds = recommender(user_id, top_k=k)
            predicted_batch.append(preds)
            truth_batch.append(truth)

        metrics = evaluate_all(predicted_batch, truth_batch, k_values=self.k_values)
        logger.info("%s offline metrics: %s", model_name, metrics)
        return metrics

    def _evaluate_user_recommender(
        self,
        recommender_fn: RecommenderFn,
        test_ground_truth: dict[str, list[str]],
        *,
        top_k: int,
        model_name: str,
    ) -> dict[str, float]:
        """
        Score a user-level recommender with temporal ``_filter_seen`` wrappers.

        Uses ``recommend_als`` / ``recommend_ncf`` (not raw model.recommend) so
        train items from the temporal split are removed from rankings.
        """
        if not test_ground_truth:
            logger.warning(
                "%s: no ground-truth labels in model catalog; returning zero metrics",
                model_name,
            )
            return {
                f"{name}@{kv}": 0.0
                for kv in self.k_values
                for name in ("ndcg", "precision", "recall", "map")
            }

        eval_users = list(test_ground_truth.keys())
        if len(eval_users) > MAX_EVAL_USERS:
            rng = np.random.default_rng(42)
            eval_users = list(rng.choice(eval_users, size=MAX_EVAL_USERS, replace=False))
            logger.info(
                "Subsampled %s eval users to %s", model_name, len(eval_users)
            )

        predicted_batch: list[list[str]] = []
        truth_batch: list[list[str]] = []
        for user_id in eval_users:
            truth = test_ground_truth[user_id]
            if not truth:
                continue
            predicted_batch.append(recommender_fn(user_id, top_k=top_k))
            truth_batch.append(truth)

        metrics = evaluate_all(
            predicted_batch, truth_batch, k_values=self.k_values
        )
        logger.info("%s offline metrics: %s", model_name, metrics)
        return metrics

    def evaluate_hybrid_strategies(
        self,
        *,
        test_users: list[str] | None = None,
        strategies: tuple[str, ...] | None = None,
    ) -> dict[str, dict[str, float]]:
        """
        Compare fusion strategies (RRF, weighted_als_ncf, stacking, etc.) on the same split.

        Keys are strategy names; values are metric dicts. Also logs ``HybridFusion_<strategy>``.
        """
        if self.hybrid_model is None or self.split is None:
            raise RuntimeError("Models or split not ready.")

        k = self.max_k
        users = list(test_users or self.split.test_users)
        als_known = (
            _als_trained_user_ids(self.als_model) if self.als_model else set()
        )
        ncf_known = (
            _ncf_trained_user_ids(self.ncf_model) if self.ncf_model else set()
        )
        valid_users = als_known & ncf_known if als_known and ncf_known else als_known or ncf_known
        users = [u for u in users if u in valid_users]

        catalog: set[str] = set()
        if self.als_model is not None:
            catalog = _als_trained_item_ids(self.als_model)
        if self.ncf_model is not None:
            catalog |= _ncf_trained_item_ids(self.ncf_model)

        test_gt = {
            uid: self.split.test_ground_truth.get(uid, [])
            for uid in users
        }
        test_gt = _filter_ground_truth_to_items(test_gt, catalog)
        test_gt = {uid: t for uid, t in test_gt.items() if t}

        strategy_list = strategies or COMPARISON_STRATEGIES
        results: dict[str, dict[str, float]] = {}

        hybrid = self.hybrid_model

        def _hybrid_fn(strategy: str) -> RecommenderFn:
            def _recommend(user_id: str, top_k: int) -> list[str]:
                # Inject full ALS training history so seen-item filtering
                # is consistent with standalone ALS evaluation.
                seen: set[str] = set()
                if self._full_user_history is not None:
                    seen = self._full_user_history.get(str(user_id), set())
                return hybrid.recommend(
                    user_id,
                    top_k=top_k,
                    strategy=strategy,
                    seen_items_override=seen,
                )

            return _recommend

        for strategy_name in strategy_list:
            label = f"HybridFusion_{strategy_name}"
            metrics = self._evaluate_user_recommender(
                _hybrid_fn(strategy_name),
                test_gt,
                top_k=k,
                model_name=label,
            )
            results[strategy_name] = metrics
            logger.info("%s metrics: %s", label, metrics)

        return results

    def evaluate_all_models(
        self,
        *,
        test_users: list[str] | None = None,
        include_hybrid_strategy_comparison: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Evaluate ALS, NCF, ContentModel, HybridFusion (default strategy), and variants."""
        results: dict[str, dict[str, float]] = {}
        for name in self.MODEL_NAMES:
            results[name] = self.evaluate_model(name, test_users=test_users)

        if include_hybrid_strategy_comparison and self.hybrid_model is not None:
            variant_metrics = self.evaluate_hybrid_strategies(test_users=test_users)
            for strategy_name, metrics in variant_metrics.items():
                results[f"HybridFusion_{strategy_name}"] = metrics

        return results

    @staticmethod
    def build_comparison_table(
        results: dict[str, dict[str, float]],
    ) -> pd.DataFrame:
        """Wide comparison table: rows = models, columns = metrics."""
        rows: list[dict[str, Any]] = []
        for model_name, metrics in results.items():
            row: dict[str, Any] = {"model": model_name}
            row.update(metrics)
            rows.append(row)
        return pd.DataFrame(rows).set_index("model")

    def save_results(
        self,
        results: dict[str, dict[str, float]],
        *,
        comparison_df: pd.DataFrame | None = None,
    ) -> dict[str, Path]:
        """Persist metrics.json and comparison_table.csv under artifacts/metrics/."""
        self.paths.artifacts_metrics.mkdir(parents=True, exist_ok=True)

        metrics_path = self.paths.metrics_json
        csv_path = self.paths.comparison_csv

        payload = {
            "split": {
                "cutoff_timestamp": self.split.cutoff_timestamp if self.split else None,
                "n_test_users": len(self.split.test_users) if self.split else 0,
            },
            "k_values": self.k_values,
            "models": results,
        }

        with metrics_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        table = comparison_df if comparison_df is not None else self.build_comparison_table(
            results
        )
        table.to_csv(csv_path, index=True)

        logger.info("Saved metrics to %s and %s", metrics_path, csv_path)
        return {"metrics_json": metrics_path, "comparison_csv": csv_path}


def run_offline_evaluation(
    paths: ProjectPaths | None = None,
    *,
    interactions: pd.DataFrame | None = None,
    cutoff_date: int | None = None,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """
    End-to-end offline evaluation: temporal split → all models → saved artifacts.

    Returns
    -------
    tuple
        (per-model metrics dict, comparison DataFrame)
    """
    evaluator = OfflineEvaluator(paths=paths)
    evaluator.load_models()
    evaluator.build_temporal_split(interactions, cutoff_date=cutoff_date)
    results = evaluator.evaluate_all_models()
    comparison_df = evaluator.build_comparison_table(results)
    evaluator.save_results(results, comparison_df=comparison_df)
    return results, comparison_df
