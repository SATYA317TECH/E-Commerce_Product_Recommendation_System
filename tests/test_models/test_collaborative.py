"""Tests for ALS collaborative filtering."""

from __future__ import annotations

from src.models.collaborative.als import ALSModel, ALSRecommendation


class TestALSModel:
    def test_fit_on_small_matrix(self, fitted_als_model: ALSModel) -> None:
        assert fitted_als_model.model is not None
        assert fitted_als_model.matrix is not None
        assert fitted_als_model.user_encoder is not None
        assert fitted_als_model.item_encoder is not None

    def test_recommend_returns_list_of_strings(
        self, fitted_als_model: ALSModel
    ) -> None:
        recs = fitted_als_model.recommend("U1", top_k=2)
        assert isinstance(recs, list)
        assert len(recs) <= 2
        assert all(isinstance(item_id, str) for item_id in recs)

    def test_recommend_with_scores_shape_and_types(
        self, fitted_als_model: ALSModel
    ) -> None:
        recs = fitted_als_model.recommend_with_scores("U1", top_k=3)
        assert isinstance(recs, list)
        assert len(recs) <= 3
        for rec in recs:
            assert isinstance(rec, ALSRecommendation)
            assert isinstance(rec.item_id, str)
            assert isinstance(rec.score, float)
            assert not (rec.score != rec.score)  # not NaN

    def test_unknown_user_returns_empty(self, fitted_als_model: ALSModel) -> None:
        assert fitted_als_model.recommend("UNKNOWN", top_k=5) == []
        assert fitted_als_model.recommend_with_scores("UNKNOWN", top_k=5) == []
