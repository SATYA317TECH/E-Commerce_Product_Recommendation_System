"""
Alternating Least Squares collaborative filtering via the implicit library.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder

from src.config.settings import get_settings
from src.monitoring.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ALSRecommendation:
    """Single recommendation result."""

    item_id: str
    score: float


class ALSModel:
    """
    Wrapper around ``implicit.als.AlternatingLeastSquares``.

    Expects a users × items CSR confidence matrix and fitted LabelEncoders.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        settings = get_settings()
        self.config = config or settings.collaborative["als"]
        self.model: Any = None
        self.matrix: csr_matrix | None = None
        self.user_encoder: LabelEncoder | None = None
        self.item_encoder: LabelEncoder | None = None

    def _build_implicit_model(self) -> Any:
        try:
            from implicit.als import AlternatingLeastSquares
        except ImportError as exc:
            raise ImportError(
                "implicit library is required for ALS. Install via: pip install implicit"
            ) from exc

        return AlternatingLeastSquares(
            factors=int(self.config.get("factors", 64)),
            regularization=float(self.config.get("regularization", 0.01)),
            iterations=int(self.config.get("iterations", 20)),
            use_gpu=bool(self.config.get("use_gpu", False)),
            random_state=int(self.config.get("random_state", 42)),
        )

    def _apply_confidence_weights(self, matrix: csr_matrix) -> csr_matrix:
        """Scale non-zero entries: confidence = 1 + alpha * value."""
        alpha = float(self.config.get("alpha", 40.0))
        weighted = matrix.astype(np.float32).copy()
        if weighted.nnz > 0:
            weighted.data = 1.0 + alpha * weighted.data
        return weighted

    def fit(
        self,
        matrix: csr_matrix,
        *,
        user_encoder: LabelEncoder,
        item_encoder: LabelEncoder,
    ) -> ALSModel:
        """
        Fit ALS on a users × items sparse matrix.

        Parameters
        ----------
        matrix:
            CSR matrix (users × items) with implicit confidence values.
        user_encoder:
            Fitted sklearn LabelEncoder for user_id strings.
        item_encoder:
            Fitted sklearn LabelEncoder for item_id strings.
        """
        if not isinstance(matrix, csr_matrix):
            matrix = csr_matrix(matrix)

        self.user_encoder = user_encoder
        self.item_encoder = item_encoder
        self.matrix = matrix

        confidence = self._apply_confidence_weights(matrix)
        self.model = self._build_implicit_model()

        logger.info(
            "Training ALS (factors=%s, iterations=%s, nnz=%s)",
            self.config.get("factors"),
            self.config.get("iterations"),
            confidence.nnz,
        )
        self.model.fit(confidence)
        logger.info("ALS training complete")
        return self

    def _user_index(self, user_id: str) -> int | None:
        if self.user_encoder is None:
            raise RuntimeError("ALSModel is not fitted.")
        if user_id not in self.user_encoder.classes_:
            logger.warning("Unknown user_id for ALS recommend: %s", user_id)
            return None
        return int(self.user_encoder.transform([user_id])[0])

    def _indices_to_item_ids(self, item_indices: np.ndarray) -> list[str]:
        if self.item_encoder is None:
            raise RuntimeError("ALSModel is not fitted.")
        return self.item_encoder.inverse_transform(item_indices).tolist()

    def recommend(self, user_id: str, top_k: int = 10) -> list[str]:
        """
        Return top-k item ids for a user (excluding already-seen items).
        """
        if self.model is None or self.matrix is None:
            raise RuntimeError("ALSModel is not fitted.")

        user_idx = self._user_index(user_id)
        if user_idx is None:
            return []

        item_indices, scores = self.model.recommend(
            user_idx,
            self.matrix[user_idx],
            N=int(top_k),
            filter_already_liked_items=True,
        )
        logger.debug(
            "ALS recommend user=%s top_%s scores=%s",
            user_id,
            top_k,
            scores[:3].tolist() if len(scores) else [],
        )
        return self._indices_to_item_ids(item_indices)

    # als.py — add a flag so fusion can get raw scores without internal filtering
    def recommend_with_scores(
        self,
        user_id: str,
        top_k: int = 10,
        *,
        filter_seen: bool = True,  # NEW parameter
    ) -> list[ALSRecommendation]:
        if self.model is None or self.matrix is None:
            raise RuntimeError("ALSModel is not fitted.")
        user_idx = self._user_index(user_id)
        if user_idx is None:
            return []
        item_indices, scores = self.model.recommend(
            user_idx,
            self.matrix[user_idx],
            N=int(top_k),
            filter_already_liked_items=filter_seen,  # controlled externally
        )
        item_ids = self._indices_to_item_ids(item_indices)
        return [
            ALSRecommendation(item_id=iid, score=float(score))
            for iid, score in zip(item_ids, scores)
        ]

    def recommend_batch(
        self,
        user_ids: list[str],
        top_k: int = 10,
    ) -> dict[str, list[str]]:
        """
        Generate recommendations for multiple users.

        Returns a dict mapping user_id → ranked item_id list.
        """
        if self.model is None or self.matrix is None:
            raise RuntimeError("ALSModel is not fitted.")

        results: dict[str, list[str]] = {}
        for user_id in user_ids:
            results[user_id] = self.recommend(user_id, top_k=top_k)
        return results
