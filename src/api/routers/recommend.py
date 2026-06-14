"""
Recommendation, health, and explanation endpoints.
"""

from __future__ import annotations

import math

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.api.dependencies import get_model, get_product_catalog
from src.config.settings import get_settings
from src.database.queries import DatabaseQueryError, call_procedure
from src.models.hybrid.fusion import HybridFusion
from src.models.hybrid.llm_rerank import LLMReranker
from src.monitoring.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["recommendations"])

_llm_reranker: LLMReranker | None = None


# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------


class ProductMetadata(BaseModel):
    """Product fields returned with each recommendation."""

    title: str | None = None
    brand: str | None = None
    main_category: str | None = None
    avg_rating: float | None = None
    rating_count: int | None = None
    price: float | None = None
    image_url: str | None = None


class ProductRecommendation(BaseModel):
    """Single ranked recommendation with score and catalog metadata."""

    item_id: str
    score: float = Field(..., ge=0.0)
    metadata: ProductMetadata


class RecommendResponse(BaseModel):
    """Response for GET /recommend."""

    user_id: str
    top_k: int
    model_used: str
    history_count: int
    recommendations: list[ProductRecommendation]


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: str
    model_loaded: bool
    timestamp: datetime


class ExplainResponse(BaseModel):
    """Response for GET /explain."""

    user_id: str
    item_id: str
    score: float = Field(..., ge=0.0)
    explanation: str
    model_used: str


class ErrorResponse(BaseModel):
    """Standard error body."""

    detail: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_llm_reranker() -> LLMReranker:
    global _llm_reranker
    if _llm_reranker is None:
        _llm_reranker = LLMReranker()
    return _llm_reranker


def _model_used_label(fusion: HybridFusion) -> str:
    return f"hybrid_{fusion.strategy}"


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _build_metadata(
    item_id: str,
    catalog: dict[str, dict[str, Any]],
) -> ProductMetadata:
    row = catalog.get(item_id, {})
    return ProductMetadata(
        title=row.get("title"),
        brand=row.get("brand"),
        main_category=row.get("main_category"),
        avg_rating=_coerce_float(row.get("avg_rating") or row.get("item_avg_rating")),
        rating_count=_coerce_int(row.get("rating_count") or row.get("item_rating_count")),
        price=_coerce_float(row.get("price")),
        image_url=row.get("image_url"),
    )


def _fetch_user_history(user_id: str, top_n: int = 50) -> list[dict[str, Any]]:
    """Call ``sp_get_user_history`` via the database query layer."""
    return call_procedure(
        "get_user_history",
        {"user_id": user_id, "top_n": top_n},
    )

def _get_popular_products(
    catalog: dict[str, dict[str, Any]],
    top_k: int = 10,
) -> list[ProductRecommendation]:

    popular_items = []

    for item_id, meta in catalog.items():

        rating_count = (
            meta.get("rating_count")
            or meta.get("item_rating_count")
            or 0
        )
        
        avg_rating = (
            meta.get("avg_rating")
            or meta.get("item_avg_rating")
            or 0
        )
        
        try:
            rating_count = float(rating_count)
        except Exception:
            rating_count = 0.0
        
        try:
            avg_rating = float(avg_rating)
        except Exception:
            avg_rating = 0.0
        
        if math.isnan(rating_count):
            rating_count = 0.0
        
        if math.isnan(avg_rating):
            avg_rating = 0.0
        
        popularity_score = (
            avg_rating * 0.7
            + math.log1p(rating_count) * 0.3
        )

        popular_items.append(
            (item_id, popularity_score)
        )

    popular_items.sort(
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for item_id, score in popular_items[:top_k]:

        if math.isnan(score):
            score = 0.0
        
        if score < 0:
            score = 0.0

        recommendations.append(
            ProductRecommendation(
                item_id=item_id,
                score=float(score),
                metadata=_build_metadata(
                    item_id,
                    catalog
                ),
            )
        )

    return recommendations

def _log_recommendation(
    user_id: str,
    item_id: str,
    score: float,
    model_used: str,
) -> None:
    """Call ``sp_log_recommendation`` for a single served item."""
    call_procedure(
        "log_recommendation",
        {
            "user_id": user_id,
            "item_id": item_id,
            "score": float(score),
            "model_used": model_used,
        },
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
)
def health_check() -> HealthResponse:
    """Return API status, model load flag, and current UTC timestamp."""
    from src.api.dependencies import is_model_loaded

    return HealthResponse(
        status="ok" if is_model_loaded() else "degraded",
        model_loaded=is_model_loaded(),
        timestamp=datetime.now(timezone.utc),
    )


@router.get(
    "/recommend",
    response_model=RecommendResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request parameters"},
        404: {"model": ErrorResponse, "description": "User not found"},
        503: {"model": ErrorResponse, "description": "Model or database unavailable"},
    },
    summary="Hybrid recommendations for a user",
)
def recommend(
    user_id: str = Query(..., min_length=1, description="Amazon reviewerID"),
    top_k: int | None = Query(None, ge=1, description="Number of recommendations"),
    model: HybridFusion = Depends(get_model),
) -> RecommendResponse:
    """
    Return hybrid recommendations for a user.

    Loads interaction history via ``sp_get_user_history``, scores with HybridFusion,
    logs each result via ``sp_log_recommendation``, and attaches product metadata.
    """
    settings = get_settings()
    api_cfg = settings.api
    default_k = int(api_cfg.get("default_top_k", 10))
    max_k = int(api_cfg.get("max_top_k", 50))
    k = int(top_k if top_k is not None else default_k)

    if k > max_k:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"top_k must be <= {max_k}.",
        )

    user_id = user_id.strip()
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="user_id must not be empty.",
        )

    model_label = _model_used_label(model)
    catalog = get_product_catalog()

    try:
        history = _fetch_user_history(user_id, top_n=max(50, k))
    except DatabaseQueryError as exc:
        logger.exception("Failed to fetch user history for %s", user_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database error while loading user history: {exc}",
        ) from exc

    if not history:

        logger.warning(
            "No history found for %s -> cold start",
            user_id
        )
    
        recommendations = _get_popular_products(
            catalog,
            top_k=k
        )
    
        return RecommendResponse(
            user_id=user_id,
            top_k=k,
            model_used="cold_start_popular",
            history_count=0,
            recommendations=recommendations,
        )

    try:
        ranked = model.recommend_with_scores(user_id, top_k=k)
    except Exception:

        logger.warning(
            "Unknown user %s -> using cold-start fallback",
            user_id
        )
    
        ranked = []

    if not ranked:
        
        logger.warning(
            "Cold-start fallback triggered for user %s",
            user_id
        )
    
        recommendations = _get_popular_products(
            catalog,
            top_k=k
        )
    
        return RecommendResponse(
            user_id=user_id,
            top_k=k,
            model_used="cold_start_popular",
            history_count=len(history),
            recommendations=recommendations,
        )

    recommendations: list[ProductRecommendation] = []
    log_errors: list[str] = []

    for rec in ranked:
        try:
            _log_recommendation(user_id, rec.item_id, rec.score, model_label)
        except DatabaseQueryError as exc:
            logger.warning(
                "Failed to log recommendation user=%s item=%s: %s",
                user_id,
                rec.item_id,
                exc,
            )
            log_errors.append(rec.item_id)

        recommendations.append(
            ProductRecommendation(
                item_id=rec.item_id,
                score=rec.score,
                metadata=_build_metadata(rec.item_id, catalog),
            )
        )

    if log_errors:
        logger.warning(
            "Partial logging failure for user %s (%s items)",
            user_id,
            len(log_errors),
        )

    return RecommendResponse(
        user_id=user_id,
        top_k=k,
        model_used=model_label,
        history_count=len(history),
        recommendations=recommendations,
    )


@router.get(
    "/explain",
    response_model=ExplainResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request parameters"},
        404: {"model": ErrorResponse, "description": "Item or explanation not found"},
        503: {"model": ErrorResponse, "description": "Model or LLM unavailable"},
    },
    summary="LLM explanation for a recommended item",
)
def explain(
    user_id: str = Query(..., min_length=1, description="Amazon reviewerID"),
    item_id: str = Query(..., min_length=1, description="Product ASIN"),
    model: HybridFusion = Depends(get_model),
) -> ExplainResponse:
    """
    Generate a natural-language explanation for one user–item pair via LLM reranker.
    """
    user_id = user_id.strip()
    item_id = item_id.strip()

    if not user_id or not item_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="user_id and item_id must not be empty.",
        )

    model_label = _model_used_label(model)

    try:
        scored = model.recommend_with_scores(user_id, top_k=50)
    except Exception as exc:
        logger.exception("Scoring failed for explain user=%s", user_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not score candidates for explanation: {exc}",
        ) from exc

    candidate_map = {r.item_id: r.score for r in scored}
    if item_id in candidate_map:
        candidate_score = candidate_map[item_id]
        candidates: list[tuple[str, float]] = [(item_id, candidate_score)]
    elif scored:
        candidates = [(item_id, 0.5)]
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{user_id}' has no scorable recommendations.",
        )

    try:
        reranker = _get_llm_reranker()
        results = reranker.rerank_and_explain(user_id, candidates, top_k=1)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("LLM explain failed user=%s item=%s", user_id, item_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Explanation service unavailable: {exc}",
        ) from exc

    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Could not generate explanation for item_id '{item_id}'.",
        )

    explained_id, score, explanation = results[0]
    return ExplainResponse(
        user_id=user_id,
        item_id=explained_id,
        score=float(score),
        explanation=explanation,
        model_used=model_label,
    )
