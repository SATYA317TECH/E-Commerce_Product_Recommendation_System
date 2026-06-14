"""
FastAPI application entry — hybrid recommendation API.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.dependencies import (
    is_model_loaded,
    set_hybrid_model,
    set_product_catalog,
)
from src.api.routers.recommend import router as recommend_router
from src.config.settings import get_settings
from src.database.queries import DatabaseQueryError
from src.models.hybrid.fusion import HybridFusion
from src.monitoring.logger import get_logger
from src.utils.logging_config import setup_logging

logger = get_logger(__name__)


def _load_product_catalog() -> dict[str, dict[str, Any]]:
    """Build item_id → metadata map from SQL catalog or CSV fallback."""
    try:
        from src.data.extraction import get_product_catalog_df

        df = get_product_catalog_df()
        if df.empty:
            raise ValueError("Product catalog query returned no rows")

        if "item_id" not in df.columns:
            raise ValueError("Product catalog missing item_id column")

        records = df.to_dict(orient="records")
        catalog = {str(row["item_id"]): row for row in records}
        logger.info("Loaded product catalog from SQL (%s items)", len(catalog))
        return catalog
    except Exception as exc:
        logger.warning("SQL catalog load failed (%s); trying items CSV", exc)

    try:
        import pandas as pd

        from src.utils.paths import ProjectPaths

        paths = ProjectPaths()
        if not paths.items_csv.is_file():
            logger.warning("Items CSV not found; catalog cache will be empty")
            return {}

        settings = get_settings()
        df = pd.read_csv(
            paths.items_csv,
            sep=settings.ingestion.get("csv_delimiter", "|"),
            encoding=settings.ingestion.get("csv_encoding", "utf-8-sig"),
        )
        catalog = df.set_index("item_id", drop=False).to_dict(orient="index")
        catalog = {str(k): v for k, v in catalog.items()}
        logger.info("Loaded product catalog from CSV (%s items)", len(catalog))
        return catalog
    except Exception as csv_exc:
        logger.exception("Failed to load product catalog from CSV")
        return {}


def _warmup_hybrid_model() -> HybridFusion:
    """Load HybridFusion artifacts into memory."""
    logger.info("Warming up HybridFusion model...")
    fusion = HybridFusion()
    fusion.load_models()
    logger.info("HybridFusion loaded (strategy=%s)", fusion.strategy)
    return fusion


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model and catalog; shutdown: release references."""
    setup_logging()
    settings = get_settings()
    api_cfg = settings.api

    if bool(api_cfg.get("model_warmup", True)):
        try:
            fusion = _warmup_hybrid_model()
            set_hybrid_model(fusion)
            app.state.hybrid_model = fusion
        except Exception as exc:
            logger.exception("Failed to load HybridFusion on startup")
            set_hybrid_model(None)
            app.state.hybrid_model = None
            app.state.model_load_error = str(exc)
    else:
        logger.info("model_warmup disabled — model will load on first request")
        set_hybrid_model(None)
        app.state.hybrid_model = None

    catalog = _load_product_catalog()
    set_product_catalog(catalog)
    app.state.product_catalog = catalog

    logger.info(
        "API startup completed successfully — model and catalog fully loaded"
    )
    
    print("=" * 60)
    print("HybridRecSys API READY")
    print("Model loaded successfully")
    print(f"Catalog size: {len(catalog):,} products")
    print("Swagger Docs: http://127.0.0.1:8000/docs")
    print("=" * 60)
    
    yield

    set_hybrid_model(None)
    set_product_catalog({})
    app.state.hybrid_model = None
    logger.info("API shutdown complete")


def create_app() -> FastAPI:
    """Factory for the FastAPI application."""
    settings = get_settings()
    api_cfg = settings.api

    application = FastAPI(
        title=str(api_cfg.get("title", "Hybrid Recommendation API")),
        version=str(api_cfg.get("version", "1.0.0")),
        description=(
            "Hybrid collaborative + content-based product recommendations "
            "with optional LLM explanations."
        ),
        lifespan=lifespan,
    )

    origins = api_cfg.get("cors_origins", ["http://localhost:8501"])
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(recommend_router)

    @application.exception_handler(DatabaseQueryError)
    async def database_error_handler(
        _request: Request,
        exc: DatabaseQueryError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": f"Database error: {exc}"},
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = exc.errors()
        message = "; ".join(
            f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg')}"
            for err in errors
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": message or "Validation error"},
        )

    @application.exception_handler(Exception)
    async def unhandled_error_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled API error")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": f"Internal server error: {exc}"},
        )

    return application


app = create_app()
