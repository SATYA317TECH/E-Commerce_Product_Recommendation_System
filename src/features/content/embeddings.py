"""
Sentence-Transformer embeddings for product catalog content.

Uses all-MiniLM-L6-v2 with batched encoding and tqdm progress.
"""

from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config.settings import get_settings
from src.data.extraction import get_product_catalog_df
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

EMBEDDING_BATCH_SIZE = 256


def build_embedding_features(
    paths: ProjectPaths | None = None,
    *,
    catalog_df: pd.DataFrame | None = None,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> dict[str, Path]:
    """
    Encode content_text with sentence-transformers and save embeddings + item id map.

    Returns paths to saved artifacts.
    """
    settings = get_settings()
    emb_cfg = settings.features["embeddings"]
    project_paths = paths or ProjectPaths()
    project_paths.data_features.mkdir(parents=True, exist_ok=True)

    output_path = project_paths.product_embeddings
    item_map_path = project_paths.embedding_item_ids
    model_name = emb_cfg.get("model_name", "all-MiniLM-L6-v2")
    normalize = bool(emb_cfg.get("normalize", True))

    logger.info("Loading product catalog for embeddings")
    catalog = catalog_df if catalog_df is not None else get_product_catalog_df()
    if catalog.empty:
        raise ValueError("Cannot build embeddings: vw_product_catalog is empty.")

    if "content_text" not in catalog.columns:
        raise ValueError("Catalog missing content_text column.")

    texts = (
        catalog["content_text"]
        .fillna("")
        .astype(str)
        .str.strip()
        .tolist()
    )
    item_ids = catalog["item_id"].astype(str).tolist()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is required for embeddings. "
            "Install via: pip install sentence-transformers"
        ) from exc

    logger.info("Loading SentenceTransformer model: %s", model_name)
    model = SentenceTransformer(model_name)

    embeddings_list: list[np.ndarray] = []
    for start in tqdm(
        range(0, len(texts), batch_size),
        desc="Encoding product embeddings",
        unit="batch",
    ):
        batch = texts[start : start + batch_size]
        batch_emb = model.encode(
            batch,
            batch_size=min(batch_size, len(batch)),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
        embeddings_list.append(batch_emb)

    embeddings = np.vstack(embeddings_list).astype(np.float32)
    np.save(output_path, embeddings)
    joblib.dump(item_ids, item_map_path)

    logger.info(
        "Saved embeddings shape=%s to %s",
        embeddings.shape,
        output_path,
    )
    logger.info("Saved item id map (%s items) to %s", len(item_ids), item_map_path)

    return {
        "product_embeddings": output_path,
        "embedding_item_ids": item_map_path,
    }
