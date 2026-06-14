"""
Content-based product similarity using FAISS IVFFlat on sentence embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np

from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)


@dataclass
class ContentRecommendation:
    """A single similar-item result."""

    item_id: str
    score: float


class ContentModel:
    """
    FAISS-backed content similarity model with internal item_id ↔ index mapping.
    """

    def __init__(
        self,
        faiss_config: dict[str, Any] | None = None,
        similarity_config: dict[str, Any] | None = None,
    ) -> None:
        settings = get_settings()
        self.faiss_config = faiss_config or settings.content["faiss"]
        self.similarity_config = similarity_config or settings.content["similarity"]
        self.index: Any = None
        self.embeddings: np.ndarray | None = None
        self.item_id_to_idx: dict[str, int] = {}
        self.idx_to_item_id: list[str] = []
        self._embedding_model: Any = None

    @property
    def embedding_dim(self) -> int:
        if self.embeddings is None:
            raise RuntimeError("ContentModel index is not built.")
        return int(self.embeddings.shape[1])

    def _get_faiss(self) -> Any:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for content similarity. "
                "Install via: pip install faiss-cpu"
            ) from exc
        return faiss

    def _prepare_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize to float32 contiguous array for FAISS inner product search."""
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"embeddings must be 2-D, got shape {matrix.shape}")
        faiss = self._get_faiss()
        faiss.normalize_L2(matrix)
        return np.ascontiguousarray(matrix)

    def _build_item_mapping(self, item_ids: list[str] | np.ndarray) -> None:
        ids = [str(i) for i in item_ids]
        if len(ids) != len(set(ids)):
            raise ValueError("item_ids must be unique for FAISS index mapping.")
        self.idx_to_item_id = ids
        self.item_id_to_idx = {item_id: idx for idx, item_id in enumerate(ids)}

    def _create_ivfflat_index(self, embeddings: np.ndarray) -> Any:
        """Build and train an IVFFlat FAISS index."""
        faiss = self._get_faiss()
        n_samples, dim = embeddings.shape
        nlist = int(self.faiss_config.get("nlist", 100))
        nlist = max(1, min(nlist, n_samples // 10 or 1))
        metric = str(self.faiss_config.get("metric", "inner_product")).lower()
        train_sample_size = int(self.faiss_config.get("train_sample_size", 10000))

        if metric in ("inner_product", "ip", "cosine"):
            quantizer = faiss.IndexFlatIP(dim)
            faiss_metric = faiss.METRIC_INNER_PRODUCT
        else:
            quantizer = faiss.IndexFlatL2(dim)
            faiss_metric = faiss.METRIC_L2

        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss_metric)

        if n_samples <= train_sample_size:
            train_vectors = embeddings
        else:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(n_samples, size=train_sample_size, replace=False)
            train_vectors = embeddings[sample_idx]

        logger.info(
            "Training IVFFlat index (n_samples=%s, nlist=%s, train_samples=%s)",
            n_samples,
            nlist,
            len(train_vectors),
        )
        index.train(train_vectors)
        index.add(embeddings)
        index.nprobe = int(self.faiss_config.get("nprobe", 10))

        logger.info(
            "IVFFlat index ready: ntotal=%s, nprobe=%s",
            index.ntotal,
            index.nprobe,
        )
        return index

    def build_index(
        self,
        embeddings: np.ndarray,
        item_ids: list[str] | np.ndarray | None = None,
        *,
        paths: ProjectPaths | None = None,
    ) -> ContentModel:
        """
        Build the FAISS IVFFlat index from product embeddings.

        Parameters
        ----------
        embeddings:
            Matrix of shape (n_items, embedding_dim), row-aligned with item_ids.
        item_ids:
            Product identifiers per row. If None, loads ``embedding_item_ids.pkl``.
        """
        if item_ids is None:
            project_paths = paths or ProjectPaths()
            map_path = project_paths.embedding_item_ids
            if not map_path.is_file():
                raise FileNotFoundError(
                    f"item_ids map not found: {map_path}. Run feature engineering first."
                )
            item_ids = joblib.load(map_path)

        prepared = self._prepare_embeddings(embeddings)
        if len(item_ids) != prepared.shape[0]:
            raise ValueError(
                f"item_ids length ({len(item_ids)}) must match "
                f"embeddings rows ({prepared.shape[0]})."
            )

        self._build_item_mapping(item_ids)
        self.embeddings = prepared
        self.index = self._create_ivfflat_index(prepared)
        return self

    def _resolve_item_index(self, item_id: str) -> int | None:
        if item_id not in self.item_id_to_idx:
            logger.warning("Unknown item_id for content recommend: %s", item_id)
            return None
        return self.item_id_to_idx[item_id]

    def _search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        *,
        exclude_item_id: str | None = None,
    ) -> list[ContentRecommendation]:
        if self.index is None:
            raise RuntimeError("ContentModel index is not built.")

        faiss = self._get_faiss()
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(query)

        k_search = min(top_k + (1 if exclude_item_id else 0), self.index.ntotal)
        k_search = max(k_search, 1)
        scores, indices = self.index.search(query, k_search)

        min_score = float(self.similarity_config.get("min_score", 0.0))
        results: list[ContentRecommendation] = []

        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            candidate_id = self.idx_to_item_id[int(idx)]
            if exclude_item_id and candidate_id == exclude_item_id:
                continue
            if float(score) < min_score:
                continue
            results.append(
                ContentRecommendation(item_id=candidate_id, score=float(score))
            )
            if len(results) >= top_k:
                break

        return results

    def recommend(self, item_id: str, top_k: int | None = None) -> list[str]:
        """
        Return top-k item ids similar to the given item (content-based).
        """
        if top_k is None:
            top_k = int(self.similarity_config.get("default_top_k", 10))

        item_idx = self._resolve_item_index(item_id)
        if item_idx is None or self.embeddings is None:
            return []

        query_vector = self.embeddings[item_idx]
        recs = self._search(
            query_vector,
            int(top_k),
            exclude_item_id=item_id,
        )
        return [r.item_id for r in recs]

    def recommend_with_scores(
        self,
        item_id: str,
        top_k: int | None = None,
    ) -> list[ContentRecommendation]:
        """Return similar items with similarity scores."""
        if top_k is None:
            top_k = int(self.similarity_config.get("default_top_k", 10))

        item_idx = self._resolve_item_index(item_id)
        if item_idx is None or self.embeddings is None:
            return []

        return self._search(
            self.embeddings[item_idx],
            int(top_k),
            exclude_item_id=item_id,
        )

    def _load_embedding_model(self) -> Any:
        """Lazy-load SentenceTransformer for text queries."""
        if self._embedding_model is not None:
            return self._embedding_model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for recommend_by_text."
            ) from exc

        model_name = get_settings().features["embeddings"].get(
            "model_name", "all-MiniLM-L6-v2"
        )
        logger.info("Loading SentenceTransformer for query encoding: %s", model_name)
        self._embedding_model = SentenceTransformer(model_name)
        return self._embedding_model

    def recommend_by_text(
        self,
        query_text: str,
        top_k: int | None = None,
    ) -> list[str]:
        """
        Encode free-text query and return top-k similar product item ids.
        """
        if top_k is None:
            top_k = int(self.similarity_config.get("default_top_k", 10))

        text = str(query_text).strip()
        if not text:
            logger.warning("Empty query_text for recommend_by_text")
            return []

        model = self._load_embedding_model()
        vector = model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]

        recs = self._search(vector, int(top_k))
        return [r.item_id for r in recs]

    def save_artifacts(self, paths: ProjectPaths | None = None) -> dict[str, Any]:
        """
        Persist FAISS index and item id mapping via save_load conventions.
        """
        from src.models.utils.save_load import save_faiss_index

        if self.index is None:
            raise RuntimeError("Cannot save — index is not built.")

        project_paths = paths or ProjectPaths()
        project_paths.artifacts_faiss_index.parent.mkdir(parents=True, exist_ok=True)

        index_path = save_faiss_index(self.index, project_paths.faiss_index)
        id_map = {
            "item_id_to_idx": self.item_id_to_idx,
            "idx_to_item_id": self.idx_to_item_id,
            "faiss_config": self.faiss_config,
            "similarity_config": self.similarity_config,
        }
        joblib.dump(id_map, project_paths.faiss_id_map)
        logger.info("Saved item id map to %s", project_paths.faiss_id_map)

        return {"faiss_index": index_path, "id_map": project_paths.faiss_id_map}

    def load_artifacts(self, paths: ProjectPaths | None = None) -> ContentModel:
        """Load FAISS index and item id mapping from disk."""
        from src.models.utils.save_load import load_faiss_index, load_embeddings

        project_paths = paths or ProjectPaths()
        self.index = load_faiss_index(project_paths.faiss_index)

        id_map = joblib.load(project_paths.faiss_id_map)
        self.item_id_to_idx = id_map["item_id_to_idx"]
        self.idx_to_item_id = id_map["idx_to_item_id"]
        self.faiss_config = id_map.get("faiss_config", self.faiss_config)
        self.similarity_config = id_map.get("similarity_config", self.similarity_config)

        self.embeddings = load_embeddings(project_paths.product_embeddings)
        self.embeddings = self._prepare_embeddings(self.embeddings)

        logger.info("Loaded ContentModel with %s indexed items", len(self.idx_to_item_id))
        return self
