"""Tests for FAISS content-based ContentModel."""

from __future__ import annotations

from src.models.content.similarity import ContentModel


class TestContentModel:
    def test_faiss_index_built(self, fitted_content_model: ContentModel) -> None:
        assert fitted_content_model.index is not None
        assert fitted_content_model.index.ntotal == 6
        assert fitted_content_model.embeddings is not None

    def test_recommend_returns_top_k_item_ids(
        self, fitted_content_model: ContentModel
    ) -> None:
        results = fitted_content_model.recommend("I1", top_k=3)
        assert len(results) == 3
        assert all(isinstance(item_id, str) for item_id in results)
        assert "I1" not in results

    def test_recommend_with_scores_respects_top_k(
        self, fitted_content_model: ContentModel
    ) -> None:
        recs = fitted_content_model.recommend_with_scores("I2", top_k=2)
        assert len(recs) == 2
        scores = [r.score for r in recs]
        assert scores == sorted(scores, reverse=True)

    def test_item_id_mapping_round_trip(
        self, fitted_content_model: ContentModel, small_item_ids: list[str]
    ) -> None:
        for item_id in small_item_ids:
            idx = fitted_content_model.item_id_to_idx[item_id]
            assert fitted_content_model.idx_to_item_id[idx] == item_id

        assert len(fitted_content_model.item_id_to_idx) == len(small_item_ids)

    def test_unknown_item_returns_empty(self, fitted_content_model: ContentModel) -> None:
        assert fitted_content_model.recommend("UNKNOWN", top_k=5) == []
