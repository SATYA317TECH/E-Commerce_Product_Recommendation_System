"""
TF-IDF vectorization of product catalog content_text.

Uses vw_product_catalog via extraction.py. Saves sparse matrix and vectorizer.
"""

from __future__ import annotations

import joblib
from pathlib import Path

import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config.settings import get_settings
from src.data.extraction import get_product_catalog_df
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)


def build_tfidf_features(
    paths: ProjectPaths | None = None,
    *,
    catalog_df: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """
    Fit TfidfVectorizer on content_text and save matrix + vectorizer.

    Returns paths to saved artifacts.
    """
    settings = get_settings()
    tfidf_cfg = settings.features["tfidf"]
    project_paths = paths or ProjectPaths()
    project_paths.data_features.mkdir(parents=True, exist_ok=True)

    matrix_path = project_paths.tfidf_matrix
    vectorizer_path = project_paths.tfidf_vectorizer

    logger.info("Loading product catalog for TF-IDF")
    catalog = catalog_df if catalog_df is not None else get_product_catalog_df()
    if catalog.empty:
        raise ValueError("Cannot build TF-IDF features: vw_product_catalog is empty.")

    if "content_text" not in catalog.columns:
        raise ValueError("Catalog missing content_text column.")

    texts = (
        catalog["content_text"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    item_ids = catalog["item_id"].astype(str).values

    ngram_range = tuple(tfidf_cfg.get("ngram_range", [1, 2]))
    vectorizer = TfidfVectorizer(
        max_features=int(tfidf_cfg.get("max_features", 10000)),
        ngram_range=ngram_range,
        min_df=int(tfidf_cfg.get("min_df", 2)),
        max_df=float(tfidf_cfg.get("max_df", 0.95)),
        sublinear_tf=True,
    )

    logger.info("Fitting TfidfVectorizer on %s products", len(texts))
    tfidf_matrix = vectorizer.fit_transform(texts)

    save_npz(matrix_path, tfidf_matrix)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "item_ids": item_ids,
        },
        vectorizer_path,
    )

    logger.info(
        "Saved TF-IDF matrix %s shape=%s to %s",
        tfidf_matrix.shape,
        tfidf_matrix.nnz,
        matrix_path,
    )
    logger.info("Saved vectorizer and item_ids to %s", vectorizer_path)

    return {
        "tfidf_matrix": matrix_path,
        "tfidf_vectorizer": vectorizer_path,
    }
