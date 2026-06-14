"""FastAPI endpoint tests using TestClient."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api import dependencies
from src.api.main import create_app
from src.models.hybrid.fusion import HybridRecommendation


@pytest.fixture
def mock_catalog() -> dict[str, dict[str, Any]]:
    return {
        "I2": {
            "title": "Test Product",
            "brand": "TestBrand",
            "main_category": "Electronics",
            "avg_rating": 4.5,
            "rating_count": 10,
            "price": 99.99,
            "image_url": "https://example.com/i2.jpg",
        }
    }


@pytest.fixture
def mock_fusion() -> MagicMock:
    fusion = MagicMock()
    fusion.strategy = "weighted"
    fusion.recommend_with_scores.return_value = [
        HybridRecommendation(item_id="I2", score=0.91),
        HybridRecommendation(item_id="I3", score=0.75),
    ]
    return fusion


@pytest.fixture
def api_client(mock_fusion: MagicMock, mock_catalog: dict[str, dict[str, Any]]):
    """TestClient with mocked model and catalog (lifespan disabled)."""
    dependencies.set_hybrid_model(mock_fusion)
    dependencies.set_product_catalog(mock_catalog)

    with patch("src.api.main._warmup_hybrid_model", return_value=mock_fusion):
        with patch("src.api.main._load_product_catalog", return_value=mock_catalog):
            app = create_app()
            with TestClient(app) as client:
                yield client

    dependencies.set_hybrid_model(None)
    dependencies.set_product_catalog({})


class TestHealthEndpoint:
    def test_health_returns_ok(self, api_client: TestClient) -> None:
        response = api_client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] in ("ok", "degraded")
        assert body["model_loaded"] is True
        assert "timestamp" in body


class TestRecommendEndpoint:
    @patch("src.api.routers.recommend.call_procedure")
    def test_recommend_success(
        self,
        mock_call_procedure: MagicMock,
        api_client: TestClient,
        mock_fusion: MagicMock,
    ) -> None:
        mock_call_procedure.return_value = [
            {"user_id": "U1", "item_id": "I1", "implicit_score": 5.0},
        ]

        response = api_client.get("/recommend", params={"user_id": "U1", "top_k": 2})

        assert response.status_code == 200
        body = response.json()
        assert body["user_id"] == "U1"
        assert body["top_k"] == 2
        assert body["history_count"] == 1
        assert len(body["recommendations"]) == 2
        assert body["recommendations"][0]["item_id"] == "I2"
        assert body["recommendations"][0]["metadata"]["title"] == "Test Product"
        mock_fusion.recommend_with_scores.assert_called_once_with("U1", top_k=2)

    @patch("src.api.routers.recommend.call_procedure")
    def test_recommend_user_not_found(
        self,
        mock_call_procedure: MagicMock,
        api_client: TestClient,
    ) -> None:
        mock_call_procedure.return_value = []

        response = api_client.get("/recommend", params={"user_id": "UNKNOWN"})

        assert response.status_code == 404
        assert "No interaction history" in response.json()["detail"]

    def test_recommend_model_not_loaded(self, mock_catalog: dict[str, dict[str, Any]]) -> None:
        dependencies.set_hybrid_model(None)
        dependencies.set_product_catalog(mock_catalog)
        with patch("src.api.main._warmup_hybrid_model", return_value=None):
            with patch("src.api.main._load_product_catalog", return_value=mock_catalog):
                app = create_app()
                with TestClient(app) as client:
                    response = client.get("/recommend", params={"user_id": "U1"})
        assert response.status_code == 503
        assert "not loaded" in response.json()["detail"]
        dependencies.set_product_catalog({})


class TestExplainEndpoint:
    @patch("src.api.routers.recommend._get_llm_reranker")
    def test_explain_success(
        self,
        mock_get_reranker: MagicMock,
        api_client: TestClient,
        mock_fusion: MagicMock,
    ) -> None:
        mock_fusion.recommend_with_scores.return_value = [
            HybridRecommendation(item_id="I2", score=0.88),
        ]
        reranker = MagicMock()
        reranker.rerank_and_explain.return_value = [
            ("I2", 0.88, "Great match for your electronics history."),
        ]
        mock_get_reranker.return_value = reranker

        response = api_client.get(
            "/explain",
            params={"user_id": "U1", "item_id": "I2"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["user_id"] == "U1"
        assert body["item_id"] == "I2"
        assert body["explanation"]
        assert body["score"] == pytest.approx(0.88)

    def test_explain_empty_user_id(self, api_client: TestClient) -> None:
        response = api_client.get(
            "/explain",
            params={"user_id": "  ", "item_id": "I2"},
        )
        assert response.status_code == 400
        assert "must not be empty" in response.json()["detail"]
