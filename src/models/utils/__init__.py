"""Model utilities — metrics and artifact I/O."""

from src.models.utils.metrics import (
    evaluate_all,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.models.utils.save_load import (
    get_artifact_kind,
    load_embeddings,
    load_faiss_index,
    load_model,
    save_embeddings,
    save_faiss_index,
    save_model,
)

__all__ = [
    "evaluate_all",
    "get_artifact_kind",
    "load_embeddings",
    "load_faiss_index",
    "load_model",
    "map_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "save_embeddings",
    "save_faiss_index",
    "save_model",
]
