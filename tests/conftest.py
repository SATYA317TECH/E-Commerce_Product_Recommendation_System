"""
Shared pytest fixtures for the HybridRecSys test suite.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# DataFrames
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_interactions_df() -> pd.DataFrame:
    """Minimal valid interactions (meets config min_interactions=1)."""
    return pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2", "U3"],
            "item_id": ["I1", "I2", "I2", "I3", "I3"],
            "rating": [5.0, 4.0, 3.0, 5.0, 4.0],
            "helpful_vote": [1, 0, 2, 1, 0],
            "verified_purchase": [1, 0, 1, 1, 0],
            "event_timestamp": [1000, 1001, 1002, 1003, 1004],
        }
    )


@pytest.fixture
def sample_items_df() -> pd.DataFrame:
    """Minimal valid items catalog."""
    return pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3"],
            "title": ["Alpha Phone", "Beta Headphones", "Gamma Cable"],
            "brand": ["BrandA", "BrandB", "BrandC"],
            "main_category": ["Phones", "Audio", "Accessories"],
            "avg_rating": [4.5, 4.2, 3.8],
            "rating_count": [100, 50, 20],
            "price": [299.99, 79.99, 12.50],
            "image_url": [
                "https://example.com/i1.jpg",
                "https://example.com/i2.jpg",
                "https://example.com/i3.jpg",
            ],
            "features": ["smartphone", "wireless audio", "usb cable"],
            "description": ["A phone", "Headphones", "A cable"],
        }
    )


@pytest.fixture
def sample_catalog_df() -> pd.DataFrame:
    """Product catalog rows for TF-IDF / content tests."""
    return pd.DataFrame(
        {
            "item_id": ["I1", "I2", "I3", "I4", "I5"],
            "title": ["Phone A", "Phone B", "Headphones", "Earbuds", "Cable"],
            "brand": ["A", "B", "C", "C", "D"],
            "main_category": ["Phones", "Phones", "Audio", "Audio", "Accessories"],
            "content_text": [
                "wireless smartphone phone",
                "android smartphone mobile",
                "bluetooth headphones audio",
                "wireless earbuds audio",
                "usb charging cable",
            ],
            "price": [199.0, 249.0, 89.0, 59.0, 15.0],
            "image_url": [f"https://example.com/{i}.jpg" for i in range(1, 6)],
            "popularity_score": [5.0, 4.8, 4.5, 4.2, 3.0],
        }
    )


@pytest.fixture
def sample_user_item_df() -> pd.DataFrame:
    """User-item pairs for behavior / implicit tests."""
    return pd.DataFrame(
        {
            "user_id": ["U1", "U1", "U2", "U2"],
            "item_id": ["I1", "I2", "I2", "I3"],
            "implicit_score": [7.2, 6.0, 5.5, 4.0],
            "interaction_count": [3, 2, 4, 1],
            "main_category": ["Phones", "Audio", "Audio", "Accessories"],
            "avg_rating": [5.0, 4.0, 3.0, 4.0],
            "helpful_vote": [1, 0, 2, 0],
            "verified_purchase": [1, 0, 1, 0],
        }
    )


@pytest.fixture
def sample_user_interactions_df() -> pd.DataFrame:
    """Per-user RFM summaries for behavior tests."""
    return pd.DataFrame(
        {
            "user_id": ["U1", "U2"],
            "recency_days": [10.0, 50.0],
            "frequency": [5.0, 2.0],
            "monetary_ratio": [0.8, 0.3],
            "distinct_items": [3, 2],
            "favourite_category": ["Phones", "Audio"],
        }
    )


# ---------------------------------------------------------------------------
# Collaborative filtering
# ---------------------------------------------------------------------------


@pytest.fixture
def small_user_item_matrix() -> tuple[csr_matrix, LabelEncoder, LabelEncoder]:
    """Tiny users×items matrix with fitted encoders."""
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    users = ["U1", "U2", "U3"]
    items = ["I1", "I2", "I3", "I4"]
    user_encoder.fit(users)
    item_encoder.fit(items)

    rows = [0, 0, 1, 1, 2]
    cols = [0, 1, 1, 2, 3]
    data = [5.0, 3.0, 4.0, 2.0, 6.0]
    matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(len(users), len(items)),
        dtype=np.float32,
    )
    return matrix, user_encoder, item_encoder


@pytest.fixture
def fitted_als_model(
    small_user_item_matrix: tuple[csr_matrix, LabelEncoder, LabelEncoder],
) -> Any:
    """ALS model trained on the small matrix (fast config)."""
    from src.models.collaborative.als import ALSModel

    matrix, user_encoder, item_encoder = small_user_item_matrix
    config = {
        "factors": 8,
        "regularization": 0.1,
        "iterations": 3,
        "alpha": 1.0,
        "use_gpu": False,
        "random_state": 42,
    }
    model = ALSModel(config=config)
    model.fit(matrix, user_encoder=user_encoder, item_encoder=item_encoder)
    return model


# ---------------------------------------------------------------------------
# Content / FAISS
# ---------------------------------------------------------------------------


@pytest.fixture
def small_embeddings() -> np.ndarray:
    """Normalized random embeddings (n_items=6, dim=32 for fast FAISS)."""
    rng = np.random.default_rng(42)
    emb = rng.standard_normal((6, 32)).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.clip(norms, 1e-8, None)


@pytest.fixture
def small_item_ids() -> list[str]:
    return ["I1", "I2", "I3", "I4", "I5", "I6"]


@pytest.fixture
def fitted_content_model(
    small_embeddings: np.ndarray,
    small_item_ids: list[str],
) -> Any:
    """ContentModel with a small in-memory FAISS index."""
    from src.models.content.similarity import ContentModel

    model = ContentModel(
        faiss_config={"nlist": 2, "nprobe": 1, "metric": "inner_product", "train_sample_size": 6},
        similarity_config={"default_top_k": 3, "min_score": 0.0},
    )
    model.build_index(small_embeddings, item_ids=small_item_ids)
    return model


# ---------------------------------------------------------------------------
# Hybrid fusion mocks
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_hybrid_fusion() -> Any:
    """HybridFusion with mocked CF/CBF models for unit tests."""
    from unittest.mock import MagicMock

    from src.models.collaborative.als import ALSRecommendation
    from src.models.content.similarity import ContentRecommendation
    from src.models.hybrid.fusion import HybridFusion

    fusion = HybridFusion(strategy="weighted")

    cf_mock = MagicMock()
    cf_mock.recommend_with_scores.return_value = [
        ALSRecommendation(item_id="I2", score=0.9),
        ALSRecommendation(item_id="I3", score=0.7),
        ALSRecommendation(item_id="I1", score=0.5),
    ]
    cf_mock.user_encoder = None

    cbf_mock = MagicMock()
    cbf_mock.recommend_with_scores.return_value = [
        ContentRecommendation(item_id="I3", score=0.95),
        ContentRecommendation(item_id="I4", score=0.6),
    ]
    cbf_mock.item_id_to_idx = {}
    cbf_mock.embeddings = None
    cbf_mock.idx_to_item_id = []

    fusion.cf_model = cf_mock
    fusion.cbf_model = cbf_mock
    fusion._user_item_history = {"U1": {"I1"}}
    fusion._matrix = None
    return fusion
