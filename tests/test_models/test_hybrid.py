"""Tests for HybridFusion strategies."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.models.hybrid.fusion import HybridFusion


class TestWeightedBlend:
    def test_weighted_blend_orders_by_fused_score(
        self, mock_hybrid_fusion: HybridFusion
    ) -> None:
        mock_hybrid_fusion.strategy = "weighted"
        recs = mock_hybrid_fusion.recommend_with_scores("U1", top_k=3)

        assert len(recs) == 3
        scores = [r.score for r in recs]
        assert scores == sorted(scores, reverse=True)
        assert recs[0].item_id in {"I2", "I3"}

    def test_fuse_weighted_prefers_high_cf_and_cbf(self) -> None:
        fusion = HybridFusion(strategy="weighted")
        cf_scores = {"A": 1.0, "B": 0.2}
        cbf_scores = {"B": 1.0, "C": 0.5}
        fused = fusion._fuse_weighted(cf_scores, cbf_scores)

        assert fused["A"] > fused["C"]
        assert fused["B"] > fused["C"]


class TestCascadePipeline:
    def test_cascade_calls_cf_then_content_rerank(
        self, mock_hybrid_fusion: HybridFusion
    ) -> None:
        mock_hybrid_fusion.strategy = "cascade"
        cf_scores = {"I1": 0.4, "I2": 0.9, "I3": 0.7}

        with patch.object(
            mock_hybrid_fusion, "_cf_scores", return_value=cf_scores
        ):
            with patch.object(
                mock_hybrid_fusion,
                "_fuse_cascade",
                return_value={"I2": 0.9, "I3": 0.7},
            ) as mock_cascade:
                recs = mock_hybrid_fusion.recommend_with_scores("U1", top_k=2)

        mock_cascade.assert_called_once()
        assert len(recs) == 2
        assert recs[0].item_id == "I2"
        assert recs[0].score >= recs[1].score

    def test_fuse_cascade_reranks_cf_pool(self, mock_hybrid_fusion: HybridFusion) -> None:
        cf_scores = {"I1": 0.5, "I2": 0.8, "I3": 0.3}
        profile = MagicMock()

        with patch.object(
            mock_hybrid_fusion, "_user_profile_vector", return_value=profile
        ):
            with patch.object(
                mock_hybrid_fusion,
                "_content_score_vs_profile",
                side_effect=lambda item_id, _: {"I1": 0.1, "I2": 0.9, "I3": 0.5}[item_id],
            ):
                reranked = mock_hybrid_fusion._fuse_cascade("U1", cf_scores, top_k=2)

        assert reranked["I2"] > reranked["I3"] > reranked["I1"]
