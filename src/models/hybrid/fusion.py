"""
Hybrid fusion of ALS, NCF, and optional FAISS content signals.

Production patterns:
  - Per-channel score normalization before blending
  - Candidate union capped per source (reduces dilution)
  - Reciprocal rank fusion (RRF) — scale-free, robust default
  - weighted_als_ncf — strong CF-only blend without weak content noise
  - stacking — optional LightGBM on normalized channel scores
  - Fallback to best single channel when fusion returns empty
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from scipy.sparse import csr_matrix, load_npz

from src.config.settings import get_settings
from src.models.collaborative.als import ALSModel
from src.models.collaborative.ncf import NCFModel
from src.models.content.similarity import ContentModel
from src.models.utils.save_load import load_model, save_model
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

FusionStrategy = Literal[
    "weighted",
    "weighted_als_ncf",
    "cascade",
    "stacking",
    "rrf",
    "als_only",
    "ncf_only",
]

_STRATEGY_ALIASES: dict[str, FusionStrategy] = {
    "weighted": "weighted",
    "weighted_blend": "weighted",
    "blend": "weighted",
    "weighted_als_ncf": "weighted_als_ncf",
    "als_ncf": "weighted_als_ncf",
    "cascade": "cascade",
    "stacking": "stacking",
    "stack": "stacking",
    "rrf": "rrf",
    "reciprocal_rank_fusion": "rrf",
    "als_only": "als_only",
    "ncf_only": "ncf_only",
}

# Strategies evaluated during hybrid training / offline comparison
COMPARISON_STRATEGIES: tuple[str, ...] = (
    "als_only",
    "ncf_only",
    "weighted_als_ncf",
    "rrf",
    "weighted",
    "stacking",
)


@dataclass
class HybridRecommendation:
    """Single hybrid recommendation with fused score."""

    item_id: str
    score: float


def _normalize_strategy_name(name: str) -> FusionStrategy:
    key = str(name).strip().lower()
    if key not in _STRATEGY_ALIASES:
        raise ValueError(
            f"Unknown hybrid strategy '{name}'. "
            f"Expected one of: {sorted(set(_STRATEGY_ALIASES))}"
        )
    return _STRATEGY_ALIASES[key]


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi <= lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def _z_score_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Z-score normalize; falls back to min-max when variance is zero."""
    if not scores:
        return {}
    values = np.asarray(list(scores.values()), dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-8:
        return _min_max_normalize(scores)
    return {k: float((v - mean) / std) for k, v in scores.items()}


def _top_k_score_dict(scores: dict[str, float], k: int) -> dict[str, float]:
    """Keep only the top-k items by score to limit candidate dilution."""
    if len(scores) <= k:
        return scores
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
    return dict(ranked)


def _ranked_item_list(scores: dict[str, float]) -> list[str]:
    return [item for item, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


def _reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    weights: list[float] | None = None,
    rank_constant: int = 60,
) -> dict[str, float]:
    """
    RRF score = sum_s w_s / (k + rank_s(item)).

    Scale-free; standard production ensemble for heterogeneous rankers.
    """
    fused: dict[str, float] = defaultdict(float)
    if weights is None:
        weights = [1.0] * len(rankings)
    for ranking, weight in zip(rankings, weights):
        for rank, item_id in enumerate(ranking):
            fused[item_id] += weight / (rank_constant + rank + 1)
    return dict(fused)


class HybridFusion:
    """
    Combine ALS, NCF, and optional FAISS content-based signals.

    NCF is included by default — previous versions only fused ALS + content,
    which caused hybrid to underperform the strongest single model (NCF).
    """

    META_MODEL_FILENAME = "hybrid_stacking_model.pkl"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        paths: ProjectPaths | None = None,
        strategy: str | None = None,
    ) -> None:
        settings = get_settings()
        self.paths = paths or ProjectPaths(settings)
        self.config = config or settings.hybrid
        self.settings = settings

        strategy_name = strategy or self.config.get("default_strategy", "weighted")
        self.strategy: FusionStrategy = _normalize_strategy_name(strategy_name)

        self.cf_model: ALSModel | None = None
        self.ncf_model: NCFModel | None = None
        self.cbf_model: ContentModel | None = None
        self.meta_learner: Any | None = None
        self._matrix: csr_matrix | None = None
        self._user_item_history: dict[str, set[str]] | None = None
        self._train_items_by_user: dict[str, set[str]] | None = None

    @property
    def strategies_cfg(self) -> dict[str, Any]:
        return self.config.get("strategies", {})

    @property
    def weighted_cfg(self) -> dict[str, Any]:
        return self.strategies_cfg.get(
            "weighted_blend",
            self.strategies_cfg.get("weighted", {}),
        )

    @property
    def weighted_als_ncf_cfg(self) -> dict[str, Any]:
        return self.strategies_cfg.get("weighted_als_ncf", {})

    @property
    def cascade_cfg(self) -> dict[str, Any]:
        return self.strategies_cfg.get("cascade", {})

    @property
    def stacking_cfg(self) -> dict[str, Any]:
        return self.strategies_cfg.get("stacking", {})

    @property
    def rrf_cfg(self) -> dict[str, Any]:
        return self.strategies_cfg.get("rrf", {})

    @property
    def als_weight(self) -> float:
        return float(self.weighted_cfg.get("als_weight", self.weighted_cfg.get("cf_weight", 0.20)))

    @property
    def ncf_weight(self) -> float:
        return float(self.weighted_cfg.get("ncf_weight", 0.75))

    @property
    def cbf_weight(self) -> float:
        return float(self.weighted_cfg.get("cbf_weight", 0.05))

    @property
    def cascade_candidate_pool(self) -> int:
        return int(
            self.cascade_cfg.get(
                "cascade_candidate_pool",
                self.cascade_cfg.get("cf_candidates", 100),
            )
        )

    @property
    def default_top_k(self) -> int:
        return int(self.config.get("default_top_k", 10))

    # fusion.py — make pool dynamic relative to catalog size
    @property
    def candidate_pool(self) -> int:
        configured = int(self.config.get("candidate_pool", 100))
        # When catalog is small, use full catalog automatically
        if self.ncf_model is not None and self.ncf_model._n_items > 0:
            return min(configured, self.ncf_model._n_items)
        return configured

    @property
    def min_candidates(self) -> int:
        return int(self.config.get("min_candidates", 50))

    @property
    def filter_seen_items(self) -> bool:
        return bool(self.config.get("filter_seen_items", True))

    @property
    def fallback_channel(self) -> str:
        return str(self.config.get("fallback_channel", "ncf")).lower()

    def _meta_model_path(self) -> Path:
        return self.paths.artifacts_models / self.META_MODEL_FILENAME

    def load_models(self) -> HybridFusion:
        """Load ALS, NCF, content (FAISS), matrix history, and optional meta-learner."""
        als_path = self.paths.als_model
        ncf_path = self.paths.ncf_model
        if not als_path.is_file():
            raise FileNotFoundError(
                f"ALS model not found: {als_path}. Run scripts/04_train_collaborative.py."
            )
        if not ncf_path.is_file():
            raise FileNotFoundError(
                f"NCF model not found: {ncf_path}. Run scripts/04_train_collaborative.py."
            )

        self.cf_model = load_model(als_path)
        if not isinstance(self.cf_model, ALSModel):
            logger.warning("Loaded ALS artifact is not ALSModel instance; using as-is.")

        ncf_bundle = load_model(ncf_path)
        self.ncf_model = NCFModel()
        self.ncf_model.load_state_dict_bundle(ncf_bundle)

        self.cbf_model = ContentModel().load_artifacts(self.paths)

        matrix_path = self.paths.user_item_matrix
        if matrix_path.is_file():
            matrix = load_npz(matrix_path)
            self._matrix = matrix if isinstance(matrix, csr_matrix) else csr_matrix(matrix)
            self._user_item_history = self._build_user_history(self._matrix, self.cf_model)
        else:
            logger.warning("User-item matrix missing; user history for CBF will be empty.")

        meta_path = self._meta_model_path()
        if meta_path.is_file():
            self.meta_learner = load_model(meta_path)
            logger.info("Loaded stacking meta-learner from %s", meta_path)
        elif self.strategy == "stacking":
            logger.warning(
                "Stacking strategy selected but meta-learner not found at %s.",
                meta_path,
            )

        if self.paths.hybrid_config.is_file():
            self._apply_saved_config(self.paths.hybrid_config)

        logger.info(
            "HybridFusion ready (strategy=%s, als=%s, ncf=loaded, faiss=%s items)",
            self.strategy,
            als_path.name,
            len(self.cbf_model.idx_to_item_id) if self.cbf_model else 0,
        )
        return self

    def _apply_saved_config(self, config_path: Path) -> None:
        with config_path.open(encoding="utf-8") as handle:
            saved = json.load(handle)
        if "strategy" in saved:
            self.strategy = _normalize_strategy_name(saved["strategy"])
        if "meta_model_file" in saved:
            meta_file = Path(saved["meta_model_file"])
            if not meta_file.is_absolute():
                meta_file = self.paths.root / meta_file
            if meta_file.is_file():
                self.meta_learner = load_model(meta_file)

    @staticmethod
    def _build_user_history(
        matrix: csr_matrix,
        cf_model: ALSModel | None,
    ) -> dict[str, set[str]]:
        if cf_model is None or cf_model.user_encoder is None or cf_model.item_encoder is None:
            return {}
        history: dict[str, set[str]] = {}
        coo = matrix.tocoo()
        for user_idx, item_idx in zip(coo.row, coo.col):
            user_id = str(cf_model.user_encoder.inverse_transform([int(user_idx)])[0])
            item_id = str(cf_model.item_encoder.inverse_transform([int(item_idx)])[0])
            history.setdefault(user_id, set()).add(item_id)
        return history
    
    def set_train_items_by_user(self, train_items_by_user: dict[str, set[str]]) -> None:
        """
        Inject the temporal-split train items so seen-item filter uses
        only pre-cutoff interactions, not the full matrix.
        Call this from OfflineEvaluator before running recommend().
        """
        self._train_items_by_user = train_items_by_user

    def _seen_items(self, user_id: str) -> set[str]:
        # Prefer injected temporal-split history; fall back to matrix history
        if self._train_items_by_user is not None:
            return self._train_items_by_user.get(user_id, set())
        if self._user_item_history is None:
            return set()
        return self._user_item_history.get(user_id, set())

    def _apply_seen_filter(self, scores: dict[str, float], user_id: str) -> dict[str, float]:
        if not self.filter_seen_items:
            return scores
        seen = self._seen_items(user_id)
        if not seen:
            return scores
        return {k: v for k, v in scores.items() if k not in seen}

    def _seed_items(self, user_id: str, max_seeds: int = 5) -> list[str]:
        if self.cf_model is None or self._matrix is None:
            return []
        if self.cf_model.user_encoder is None or user_id not in self.cf_model.user_encoder.classes_:
            return []

        user_idx = int(self.cf_model.user_encoder.transform([user_id])[0])
        row = self._matrix.getrow(user_idx)
        if row.nnz == 0:
            return []

        cols = row.indices
        data = row.data
        order = np.argsort(-data)
        item_indices = cols[order[:max_seeds]]
        if self.cf_model.item_encoder is None:
            return []
        return self.cf_model.item_encoder.inverse_transform(item_indices).tolist()

    def _als_scores(self, user_id: str, pool: int) -> dict[str, float]:
        if self.cf_model is None:
            return {}
        recs = self.cf_model.recommend_with_scores(user_id, top_k=pool, filter_seen=False)
        return {r.item_id: float(r.score) for r in recs}

    def _ncf_scores(self, user_id: str, pool: int) -> dict[str, float]:
        if self.ncf_model is None:
            return {}
        user_idx = self.ncf_model._user_id_to_idx.get(str(user_id))
        if user_idx is None:
            return {}

        user_indices = np.array([user_idx], dtype=np.int64)
        matrix = self.ncf_model._score_matrix_from_indices(user_indices)
        row = matrix[0]
        n_items = row.shape[0]
        k = min(pool, n_items)
        if k <= 0:
            return {}

        top_idx = np.argpartition(row, -k)[-k:]
        top_idx = top_idx[np.argsort(row[top_idx])[::-1]]

        item_ids = self.ncf_model._item_ids_ordered
        n_item_ids = len(item_ids)

        # Guard against index-space mismatch between score matrix and item list
        result: dict[str, float] = {}
        for i in top_idx:
            if int(i) < n_item_ids:
                result[str(item_ids[int(i)])] = float(row[int(i)])
            else:
                logger.warning(
                    "NCF score index %s out of range for item_ids list (len=%s) — skipping",
                    i, n_item_ids,
                )
        return result

    def _cbf_scores(self, user_id: str, pool: int) -> dict[str, float]:
        if self.cbf_model is None:
            return {}

        seeds = self._seed_items(user_id)
        seen = self._seen_items(user_id)
        if not seeds:
            return {}

        aggregated: dict[str, float] = defaultdict(float)
        per_seed_k = max(10, pool // max(len(seeds), 1))

        for seed in seeds:
            if seed not in self.cbf_model.item_id_to_idx:
                continue
            for rec in self.cbf_model.recommend_with_scores(seed, top_k=per_seed_k):
                if rec.item_id in seen or rec.item_id == seed:
                    continue
                aggregated[rec.item_id] = max(aggregated[rec.item_id], rec.score)

        return dict(aggregated)

    def _user_profile_vector(self, user_id: str) -> np.ndarray | None:
        if self.cbf_model is None or self.cbf_model.embeddings is None:
            return None
        seeds = self._seed_items(user_id, max_seeds=10)
        indices = [
            self.cbf_model.item_id_to_idx[s]
            for s in seeds
            if s in self.cbf_model.item_id_to_idx
        ]
        if not indices:
            return None
        profile = self.cbf_model.embeddings[indices].mean(axis=0).astype(np.float32)
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile /= norm
        return profile

    def _content_score_vs_profile(self, item_id: str, profile: np.ndarray) -> float:
        if self.cbf_model is None or self.cbf_model.embeddings is None:
            return 0.0
        idx = self.cbf_model.item_id_to_idx.get(item_id)
        if idx is None:
            return 0.0
        return float(np.dot(profile, self.cbf_model.embeddings[idx]))

    def _channel_scores(self, user_id: str, pool: int) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
        pool = max(pool, self.min_candidates)
        als = self._apply_seen_filter(self._als_scores(user_id, pool), user_id)
        ncf = self._apply_seen_filter(self._ncf_scores(user_id, pool), user_id)
        cbf = self._apply_seen_filter(self._cbf_scores(user_id, pool), user_id)
        cap = self.candidate_pool
        return (
            _top_k_score_dict(als, cap),
            _top_k_score_dict(ncf, cap),
            _top_k_score_dict(cbf, cap),
        )

    def _fuse_weighted(
        self,
        als_scores: dict[str, float],
        ncf_scores: dict[str, float],
        cbf_scores: dict[str, float],
        *,
        als_w: float | None = None,
        ncf_w: float | None = None,
        cbf_w: float | None = None,
    ) -> dict[str, float]:
        norm_als = _min_max_normalize(als_scores)
        norm_ncf = _min_max_normalize(ncf_scores)
        norm_cbf = _min_max_normalize(cbf_scores)
        aw = self.als_weight if als_w is None else als_w
        nw = self.ncf_weight if ncf_w is None else ncf_w
        cw = self.cbf_weight if cbf_w is None else cbf_w

        items = set(norm_als) | set(norm_ncf) | set(norm_cbf)
        fused: dict[str, float] = {}
        for item_id in items:
            fused[item_id] = (
                aw * norm_als.get(item_id, 0.0)
                + nw * norm_ncf.get(item_id, 0.0)
                + cw * norm_cbf.get(item_id, 0.0)
            )
        return fused

    def _fuse_weighted_als_ncf(
        self,
        als_scores: dict[str, float],
        ncf_scores: dict[str, float],
    ) -> dict[str, float]:
        cfg = self.weighted_als_ncf_cfg
        aw = float(cfg.get("als_weight", 0.2))
        nw = float(cfg.get("ncf_weight", 0.8))
        return self._fuse_weighted(als_scores, ncf_scores, {}, als_w=aw, ncf_w=nw, cbf_w=0.0)

    def _fuse_rrf(
        self,
        als_scores: dict[str, float],
        ncf_scores: dict[str, float],
        cbf_scores: dict[str, float],
    ) -> dict[str, float]:
        cfg = self.rrf_cfg
        k_const = int(cfg.get("rank_constant", 60))
        w_als = float(cfg.get("als_weight", 1.0))
        w_ncf = float(cfg.get("ncf_weight", 1.0))
        w_cbf = float(cfg.get("cbf_weight", 0.35))

        rankings: list[list[str]] = []
        weights: list[float] = []
        if als_scores:
            rankings.append(_ranked_item_list(als_scores))
            weights.append(w_als)
        if ncf_scores:
            rankings.append(_ranked_item_list(ncf_scores))
            weights.append(w_ncf)
        if cbf_scores and w_cbf > 0:
            rankings.append(_ranked_item_list(cbf_scores))
            weights.append(w_cbf)

        if not rankings:
            return {}
        return _reciprocal_rank_fusion(rankings, weights=weights, rank_constant=k_const)

    def _fuse_cascade(self, user_id: str, als_scores: dict[str, float]) -> dict[str, float]:
        pool_size = self.cascade_candidate_pool
        if self.cf_model is not None:
            cf_ranked = self.cf_model.recommend_with_scores(user_id, top_k=pool_size)
            als_scores = {r.item_id: float(r.score) for r in cf_ranked}

        if not als_scores:
            return {}

        profile = self._user_profile_vector(user_id)
        if profile is None:
            return _min_max_normalize(als_scores)

        reranked: dict[str, float] = {}
        for item_id in als_scores:
            reranked[item_id] = self._content_score_vs_profile(item_id, profile)
        return reranked

    def _stacking_feature_row(
        self,
        als_score: float,
        ncf_score: float,
        cbf_score: float,
    ) -> np.ndarray:
        return np.array([[als_score, ncf_score, cbf_score]], dtype=np.float32)

    def _predict_stacking(
        self,
        als_scores: dict[str, float],
        ncf_scores: dict[str, float],
        cbf_scores: dict[str, float],
    ) -> dict[str, float]:
        if self.meta_learner is None:
            logger.warning("No meta-learner; falling back to weighted_als_ncf.")
            return self._fuse_weighted_als_ncf(als_scores, ncf_scores)

        norm_als = _min_max_normalize(als_scores)
        norm_ncf = _min_max_normalize(ncf_scores)
        norm_cbf = _min_max_normalize(cbf_scores)

        items = list(set(norm_als) | set(norm_ncf) | set(norm_cbf))
        if not items:
            return {}

        # ── BATCH all items in ONE predict_proba call ──────────────────
        # Previous code called predict_proba once per item (1M+ calls for
        # 285 users × 4000 candidates each = 37 minutes).
        # One batched call takes <1 second for the same data.
        feature_matrix = np.array(
            [
                [
                    norm_als.get(item_id, 0.0),
                    norm_ncf.get(item_id, 0.0),
                    norm_cbf.get(item_id, 0.0),
                ]
                for item_id in items
            ],
            dtype=np.float32,
        )
        probs = self.meta_learner.predict_proba(feature_matrix)[:, 1]
        return {item_id: float(prob) for item_id, prob in zip(items, probs)}

    def _fallback_scores(
        self,
        als_scores: dict[str, float],
        ncf_scores: dict[str, float],
        cbf_scores: dict[str, float],
    ) -> dict[str, float]:
        channel = self.fallback_channel
        if channel == "ncf" and ncf_scores:
            return ncf_scores
        if als_scores:
            return als_scores
        if ncf_scores:
            return ncf_scores
        return cbf_scores

    def _fuse_channels(
        self,
        user_id: str,
        als_scores: dict[str, float],
        ncf_scores: dict[str, float],
        cbf_scores: dict[str, float],
        *,
        strategy: FusionStrategy | None = None,
    ) -> dict[str, float]:
        active = strategy or self.strategy

        if active == "als_only":
            fused = als_scores
        elif active == "ncf_only":
            fused = ncf_scores
        elif active == "weighted_als_ncf":
            fused = self._fuse_weighted_als_ncf(als_scores, ncf_scores)
        elif active == "weighted":
            fused = self._fuse_weighted(als_scores, ncf_scores, cbf_scores)
        elif active == "rrf":
            fused = self._fuse_rrf(als_scores, ncf_scores, cbf_scores)
        elif active == "cascade":
            fused = self._fuse_cascade(user_id, als_scores)
        elif active == "stacking":
            fused = self._predict_stacking(als_scores, ncf_scores, cbf_scores)
        else:
            raise ValueError(f"Unsupported strategy: {active}")

        if not fused:
            fused = self._fallback_scores(als_scores, ncf_scores, cbf_scores)
        return fused

    def recommend_with_scores(
        self,
        user_id: str,
        top_k: int | None = None,
        *,
        strategy: str | FusionStrategy | None = None,
    ) -> list[HybridRecommendation]:
        if self.cf_model is None or self.ncf_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        k = int(top_k or self.default_top_k)
        pool = max(k, self.candidate_pool, self.min_candidates)
        als_scores, ncf_scores, cbf_scores = self._channel_scores(user_id, pool)

        active_strategy: FusionStrategy | None = None
        if strategy is not None:
            active_strategy = (
                _normalize_strategy_name(strategy)
                if isinstance(strategy, str)
                else strategy
            )

        fused = self._fuse_channels(
            user_id,
            als_scores,
            ncf_scores,
            cbf_scores,
            strategy=active_strategy,
        )

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        return [HybridRecommendation(item_id=iid, score=score) for iid, score in ranked]

    def recommend(
        self,
        user_id: str,
        top_k: int | None = None,
        strategy: str | None = None,
        seen_items_override: set[str] | None = None,
    ) -> list[str]:
        """
        Return top-k ranked item_ids for a user.
    
        Parameters
        ----------
        seen_items_override:
            When provided, replaces the internal seen-item filter with this
            exact set. Used by OfflineEvaluator to inject the full ALS
            training history so evaluation is comparable across all models.
        """
        if self.cf_model is None or self.ncf_model is None:
            raise RuntimeError("Models not loaded. Call load_models() first.")
    
        k = int(top_k or self.default_top_k)
        pool = max(k, self.candidate_pool, self.min_candidates)
    
        # ── Temporarily override the seen-items source if caller provides one ──
        # We swap _train_items_by_user, run scoring, then restore it.
        _original_train_items = self._train_items_by_user
        _original_history = self._user_item_history
    
        if seen_items_override is not None:
            # Inject as single-user override by building a one-entry dict
            # _apply_seen_filter → _seen_items will find it via _train_items_by_user
            self._train_items_by_user = {str(user_id): seen_items_override}
    
        try:
            als_scores, ncf_scores, cbf_scores = self._channel_scores(user_id, pool)
            fused = self._fuse_channels(
                user_id, als_scores, ncf_scores, cbf_scores,
                strategy=_normalize_strategy_name(strategy) if strategy else None,
            )
        finally:
            # Always restore original state even if an exception occurs
            self._train_items_by_user = _original_train_items
            self._user_item_history = _original_history
    
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        return [item_id for item_id, _ in ranked]

    def save_config(
        self,
        *,
        paths: ProjectPaths | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        project_paths = paths or self.paths
        payload: dict[str, Any] = {
            "strategy": self.strategy,
            "default_top_k": self.default_top_k,
            "candidate_pool": self.candidate_pool,
            "filter_seen_items": self.filter_seen_items,
            "fallback_channel": self.fallback_channel,
            "weighted": {
                "als_weight": self.als_weight,
                "ncf_weight": self.ncf_weight,
                "cbf_weight": self.cbf_weight,
            },
            "weighted_als_ncf": dict(self.weighted_als_ncf_cfg),
            "rrf": dict(self.rrf_cfg),
            "cascade": {"cascade_candidate_pool": self.cascade_candidate_pool},
            "stacking": dict(self.stacking_cfg),
            "meta_model_file": str(
                self._meta_model_path().relative_to(project_paths.root)
            ),
        }
        if extra:
            payload.update(extra)

        project_paths.hybrid_config.parent.mkdir(parents=True, exist_ok=True)
        with project_paths.hybrid_config.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        logger.info("Saved hybrid config to %s", project_paths.hybrid_config)
        return project_paths.hybrid_config

    def save_meta_learner(
        self,
        model: Any,
        *,
        paths: ProjectPaths | None = None,
    ) -> Path:
        project_paths = paths or self.paths
        target = project_paths.artifacts_models / self.META_MODEL_FILENAME
        saved = save_model(model, target)
        self.meta_learner = model
        return saved

    @staticmethod
    def build_stacking_training_matrix(
        users: list[str],
        stacking_ground_truth: dict[str, list[str]],
        fusion: "HybridFusion",
        *,
        negatives_per_user: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Build (X, y) for stacking meta-learner.
        
        CRITICAL: Scores positives and negatives from the SAME scoring function
        so LightGBM learns the correct ordering signal.
        
        For each user:
        - Get scores for ALL known items (not pool-capped)
        - Label positive items as 1, sampled negatives as 0
        """
        features_list: list[list[float]] = []
        labels_list: list[int] = []
        rng = np.random.default_rng(42)
    
        for user_id in users:
            positives = stacking_ground_truth.get(str(user_id), [])
            if not positives:
                continue
            
            # Score ALL items (no pool cap) to get meaningful features
            # This is the key fix: use a large pool covering all known items
            full_pool = max(
                fusion.ncf_model._n_items if fusion.ncf_model else 1000,
                1000,
            )
            als_scores = fusion._als_scores(user_id, full_pool)
            ncf_scores = fusion._ncf_scores(user_id, full_pool)
            cbf_scores = fusion._cbf_scores(user_id, full_pool)
    
            all_items = list(set(als_scores) | set(ncf_scores) | set(cbf_scores))
            if len(all_items) < negatives_per_user + len(positives):
                continue
            
            pos_set = set(str(p) for p in positives)
    
            # Positives
            for item_id in pos_set:
                features_list.append([
                    float(als_scores.get(item_id, 0.0)),
                    float(ncf_scores.get(item_id, 0.0)),
                    float(cbf_scores.get(item_id, 0.0)),
                ])
                labels_list.append(1)
    
            # Negatives — sample from scored items only (not zero-score unknowns)
            scored_non_pos = [i for i in all_items if i not in pos_set]
            n_neg = min(negatives_per_user * len(pos_set), len(scored_non_pos))
            neg_items = rng.choice(scored_non_pos, size=n_neg, replace=False)
    
            for item_id in neg_items:
                features_list.append([
                    float(als_scores.get(item_id, 0.0)),
                    float(ncf_scores.get(item_id, 0.0)),
                    float(cbf_scores.get(item_id, 0.0)),
                ])
                labels_list.append(0)
    
        X = np.array(features_list, dtype=np.float32)
        y = np.array(labels_list, dtype=np.float32)
        logger.info(
            "Stacking training matrix: samples=%s, positives=%s, positive_rate=%.3f",
            len(y), int(y.sum()), float(y.sum()) / max(len(y), 1),
        )
        return X, y

    @staticmethod
    def train_stacking_meta_learner(
        X: np.ndarray,
        y: np.ndarray,
        *,
        stacking_config: dict[str, Any] | None = None,
    ) -> Any:
        if len(X) == 0:
            raise ValueError("Cannot train stacking model on empty feature matrix.")

        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm is required for stacking fusion. Install via: pip install lightgbm"
            ) from exc

        cfg = stacking_config or {}
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "boosting_type": "gbdt",
            "learning_rate": float(cfg.get("learning_rate", 0.05)),
            "num_leaves": int(cfg.get("num_leaves", 31)),
            "max_depth": int(cfg.get("max_depth", 6)),
            "n_estimators": int(cfg.get("n_estimators", 100)),
            "min_child_samples": int(cfg.get("min_child_samples", 20)),
            "subsample": float(cfg.get("subsample", 0.8)),
            "colsample_bytree": float(cfg.get("colsample_bytree", 0.8)),
            "reg_alpha": float(cfg.get("reg_alpha", 0.1)),
            "reg_lambda": float(cfg.get("reg_lambda", 0.1)),
            "random_state": int(cfg.get("random_state", 42)),
        }

        model = lgb.LGBMClassifier(**params)
        model.fit(X, y)
        logger.info(
            "Trained LightGBM stacking (features=%s, samples=%s, positive rate=%.3f)",
            X.shape[1],
            len(y),
            float(y.mean()) if len(y) else 0.0,
        )
        return model

    def select_best_strategy(
        self,
        metrics_by_strategy: dict[str, dict[str, float]],
        *,
        primary_metric: str = "ndcg@20",
    ) -> str:
        """Pick strategy with highest primary_metric from offline-style metric dict."""
        best_name = self.strategy
        best_val = -1.0
        for name, metrics in metrics_by_strategy.items():
            val = float(metrics.get(primary_metric, 0.0))
            if val > best_val:
                best_val = val
                best_name = _normalize_strategy_name(name)
        logger.info(
            "Selected hybrid strategy '%s' (%s=%.4f)",
            best_name,
            primary_metric,
            best_val,
        )
        return best_name
