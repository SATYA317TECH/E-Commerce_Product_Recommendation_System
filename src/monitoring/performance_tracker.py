"""
Online recommendation performance KPIs — CTR, NDCG trend, catalog coverage.

Reads RecommendationLog via ``src.database.queries`` and persists aggregates to
ModelMetrics using the ``sp_log_model_metric`` procedure pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.config.settings import Settings, get_settings
from src.database.queries import (
    DatabaseQueryError,
    fetch_coverage_ratio,
    fetch_daily_ctr,
    fetch_recommendation_log,
    fetch_weekly_ndcg_trend,
    log_model_metric,
)
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

MONITORING_MODEL_NAME = "monitoring"


@dataclass(frozen=True)
class PerformanceSnapshot:
    """Computed monitoring KPIs for a single tracker run."""

    daily_ctr: float
    weekly_ndcg_trend: float
    coverage_ratio: float
    recommendation_rows: int
    computed_at: datetime


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _latest_daily_ctr(lookback_days: int) -> float:
    """
    Return the most recent daily proxy CTR (0–1).

    Uses post-recommendation interactions within 7 days of serve (Power BI definition).
    """
    rows = fetch_daily_ctr(lookback_days=lookback_days)
    if not rows:
        return 0.0

    latest = rows[0]
    ctr = latest.get("daily_ctr")
    if ctr is not None:
        return _as_float(ctr)

    recommendations = _as_float(latest.get("recommendations"))
    clicks = _as_float(latest.get("attributed_clicks"))
    if recommendations <= 0:
        return 0.0
    return clicks / recommendations


def _weekly_ndcg_trend(lookback_weeks: int) -> tuple[float, list[dict[str, Any]]]:
    """
    Estimate weekly NDCG trend as delta between the two most recent weekly averages.

    Returns
    -------
    tuple
        (trend_delta, raw_weekly_rows) where trend_delta is ``latest_avg - previous_avg``.
    """
    rows = fetch_weekly_ndcg_trend(lookback_weeks=lookback_weeks)
    if not rows:
        return 0.0, rows

    by_week: dict[tuple[int, int], list[float]] = {}
    for row in rows:
        year = int(row.get("metric_year", 0))
        week = int(row.get("metric_week", 0))
        by_week.setdefault((year, week), []).append(_as_float(row.get("avg_ndcg")))

    if not by_week:
        return 0.0, rows

    weekly_avgs = [
        (week_key, sum(values) / len(values))
        for week_key, values in by_week.items()
        if values
    ]
    weekly_avgs.sort(key=lambda item: item[0], reverse=True)

    if len(weekly_avgs) == 1:
        return 0.0, rows

    latest_avg = weekly_avgs[0][1]
    previous_avg = weekly_avgs[1][1]
    return latest_avg - previous_avg, rows


def _coverage_ratio(lookback_days: int) -> float:
    """Return distinct recommended items / catalog size for the lookback window."""
    rows = fetch_coverage_ratio(lookback_days=lookback_days)
    if not rows:
        return 0.0
    return _as_float(rows[0].get("coverage_ratio"))


class PerformanceTracker:
    """
    Compute and persist online recommendation performance metrics.
    """

    def __init__(
        self,
        *,
        paths: ProjectPaths | None = None,
        settings: Settings | None = None,
        model_name: str = MONITORING_MODEL_NAME,
    ) -> None:
        self.paths = paths or ProjectPaths()
        self.settings = settings or get_settings()
        self.model_name = model_name

        perf_cfg = self.settings.monitoring.get("performance", {})
        self.lookback_days = int(perf_cfg.get("lookback_days", 30))
        self.ndcg_lookback_weeks = int(perf_cfg.get("ndcg_lookback_weeks", 8))

    def compute_snapshot(self) -> PerformanceSnapshot:
        """Read RecommendationLog and derive CTR, NDCG trend, and coverage."""
        log_rows = fetch_recommendation_log(self.lookback_days)
        daily_ctr = _latest_daily_ctr(lookback_days=max(1, self.lookback_days))
        ndcg_trend, _ = _weekly_ndcg_trend(self.ndcg_lookback_weeks)
        coverage = _coverage_ratio(self.lookback_days)

        snapshot = PerformanceSnapshot(
            daily_ctr=float(max(0.0, min(1.0, daily_ctr))),
            weekly_ndcg_trend=float(ndcg_trend),
            coverage_ratio=float(max(0.0, min(1.0, coverage))),
            recommendation_rows=len(log_rows),
            computed_at=datetime.utcnow(),
        )

        logger.info(
            "Performance snapshot — daily_ctr=%.4f, ndcg_trend=%.4f, coverage=%.4f, rows=%s",
            snapshot.daily_ctr,
            snapshot.weekly_ndcg_trend,
            snapshot.coverage_ratio,
            snapshot.recommendation_rows,
        )
        return snapshot

    def persist_snapshot(self, snapshot: PerformanceSnapshot) -> None:
        """Write KPIs to ModelMetrics via ``log_model_metric`` / ``sp_log_model_metric``."""
        metrics = (
            ("daily_ctr", snapshot.daily_ctr, None),
            ("weekly_ndcg_trend", snapshot.weekly_ndcg_trend, None),
            ("coverage_ratio", snapshot.coverage_ratio, None),
        )

        for metric_name, metric_value, k_value in metrics:
            log_model_metric(
                self.model_name,
                metric_name,
                metric_value,
                k_value=k_value,
            )
            logger.debug(
                "Logged metric %s=%.6f (model=%s)",
                metric_name,
                metric_value,
                self.model_name,
            )

    def run(self) -> PerformanceSnapshot:
        """Compute KPIs and persist them to ModelMetrics."""
        try:
            snapshot = self.compute_snapshot()
            self.persist_snapshot(snapshot)
            return snapshot
        except DatabaseQueryError:
            logger.exception("Performance tracking failed during database access")
            raise


def run_performance_tracking(
    *,
    paths: ProjectPaths | None = None,
    settings: Settings | None = None,
) -> PerformanceSnapshot:
    """Convenience entry point for scripts and scheduled jobs."""
    tracker = PerformanceTracker(paths=paths, settings=settings)
    return tracker.run()
