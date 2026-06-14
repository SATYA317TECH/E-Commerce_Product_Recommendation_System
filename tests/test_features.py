"""Tests for feature engineering modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.features.implicit_feedback import compute_implicit_score
from src.features.user.behavior import build_user_profiles


class TestImplicitScore:
    def test_implicit_score_formula(self) -> None:
        score = compute_implicit_score(
            rating=5.0,
            helpful_vote=10,
            verified_purchase=1,
            rating_weight=1.0,
            helpful_vote_weight=0.1,
            verified_purchase_weight=0.2,
        )
        assert score == pytest.approx(7.2)

    def test_implicit_score_missing_rating_uses_zero(self) -> None:
        score = compute_implicit_score(
            rating=float("nan"),
            helpful_vote=0,
            verified_purchase=0,
        )
        assert score == pytest.approx(1.0)


class TestTfidfOutputShape:
    def test_tfidf_matrix_shape_matches_catalog(
        self, sample_catalog_df: pd.DataFrame, tmp_path, monkeypatch
    ) -> None:
        from src.features.content import tfidf as tfidf_module
        from src.utils.paths import ProjectPaths

        paths = ProjectPaths()
        matrix_path = tmp_path / "tfidf_matrix.npz"
        vectorizer_path = tmp_path / "tfidf_vectorizer.pkl"
        monkeypatch.setattr(paths, "tfidf_matrix", matrix_path)
        monkeypatch.setattr(paths, "tfidf_vectorizer", vectorizer_path)
        monkeypatch.setattr(paths, "data_features", tmp_path)

        texts = sample_catalog_df["content_text"].astype(str).tolist()
        vectorizer = TfidfVectorizer(max_features=50, min_df=1, ngram_range=(1, 1))
        expected = vectorizer.fit_transform(texts)

        result_paths = tfidf_module.build_tfidf_features(
            paths=paths,
            catalog_df=sample_catalog_df,
        )
        loaded = load_npz(result_paths["tfidf_matrix"])

        assert loaded.shape[0] == len(sample_catalog_df)
        assert loaded.shape[1] > 0
        assert loaded.shape[0] == expected.shape[0]


class TestEmbeddingDimensions:
    def test_minilm_embedding_dim_is_384(
        self, sample_catalog_df: pd.DataFrame, tmp_path, monkeypatch
    ) -> None:
        from src.features.content import embeddings as emb_module
        from src.utils.paths import ProjectPaths

        class FakeTransformer:
            def encode(self, texts, **kwargs):
                batch = len(texts) if isinstance(texts, list) else 1
                return np.ones((batch, 384), dtype=np.float32)

        monkeypatch.setattr(
            "sentence_transformers.SentenceTransformer",
            lambda model_name: FakeTransformer(),
        )

        paths = ProjectPaths()
        out_emb = tmp_path / "product_embeddings.npy"
        out_map = tmp_path / "embedding_item_ids.pkl"
        monkeypatch.setattr(paths, "product_embeddings", out_emb)
        monkeypatch.setattr(paths, "embedding_item_ids", out_map)
        monkeypatch.setattr(paths, "data_features", tmp_path)

        emb_module.build_embedding_features(paths=paths, catalog_df=sample_catalog_df)

        embeddings = np.load(out_emb)
        assert embeddings.shape == (len(sample_catalog_df), 384)


class TestBehaviorFeatureColumns:
    def test_behavior_profile_has_expected_columns(
        self,
        sample_user_interactions_df: pd.DataFrame,
        sample_user_item_df: pd.DataFrame,
    ) -> None:
        profiles = build_user_profiles(
            sample_user_interactions_df,
            sample_user_item_df,
            recency_cap_days=365,
        )

        required = {
            "user_id",
            "recency",
            "frequency",
            "monetary_ratio",
            "rfm_recency_score",
            "rfm_frequency_score",
            "rfm_monetary_score",
            "rfm_composite_score",
        }
        assert required.issubset(profiles.columns)
        assert any(col.startswith("affinity_") for col in profiles.columns)
        assert len(profiles) == len(sample_user_interactions_df)
