"""Monitoring — logging, drift detection, performance tracking, and retrain triggers."""

from src.monitoring.logger import get_logger

__all__ = [
    "PerformanceSnapshot",
    "PerformanceTracker",
    "RetrainDecision",
    "evaluate_retrain",
    "get_logger",
    "run_drift_detection",
    "run_performance_tracking",
]


def __getattr__(name: str):
    """Lazy imports to avoid circular dependency with src.database."""
    if name == "run_drift_detection":
        from src.monitoring.drift import run_drift_detection

        return run_drift_detection
    if name in ("PerformanceSnapshot", "PerformanceTracker", "run_performance_tracking"):
        from src.monitoring.performance_tracker import (
            PerformanceSnapshot,
            PerformanceTracker,
            run_performance_tracking,
        )

        return {
            "PerformanceSnapshot": PerformanceSnapshot,
            "PerformanceTracker": PerformanceTracker,
            "run_performance_tracking": run_performance_tracking,
        }[name]
    if name in ("RetrainDecision", "evaluate_retrain"):
        from src.monitoring.retrain_trigger import RetrainDecision, evaluate_retrain

        return {"RetrainDecision": RetrainDecision, "evaluate_retrain": evaluate_retrain}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
