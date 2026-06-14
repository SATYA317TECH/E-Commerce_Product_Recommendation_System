"""Collaborative filtering models — ALS and NCF."""

from src.models.collaborative.als import ALSModel, ALSRecommendation

__all__ = [
    "ALSModel",
    "ALSRecommendation",
    "NCFModel",
    "NCFPrediction",
]


def __getattr__(name: str):
    """Lazy import NCF so ALS-only workflows do not require PyTorch at import time."""
    if name in ("NCFModel", "NCFPrediction"):
        from src.models.collaborative.ncf import NCFModel, NCFPrediction

        return {"NCFModel": NCFModel, "NCFPrediction": NCFPrediction}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
