"""
Load and execute SQL from .sql files — no inline SQL strings.

All database reads/writes go through this module using paths from ProjectPaths.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Connection, Result
from sqlalchemy.exc import SQLAlchemyError

from src.database.connection import get_connection
from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

_MARKER_QUERY = re.compile(r"^--\s*QUERY:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_MARKER_EXEC = re.compile(r"^--\s*EXEC:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_GO_SPLIT = re.compile(r"^\s*GO\s*$", re.IGNORECASE | re.MULTILINE)
_TOP_SELECT = re.compile(
    r"^(\s*SELECT)(\s+(?:DISTINCT\s+)?)(\*)",
    re.IGNORECASE,
)


class DatabaseQueryError(Exception):
    """Raised when SQL file loading or execution fails."""


def _load_sql_text(sql_file_path: Path) -> str:
    """Read SQL text from disk."""
    path = Path(sql_file_path).resolve()
    if not path.is_file():
        logger.error("SQL file not found: %s", path)
        raise DatabaseQueryError(f"SQL file not found: {path}")

    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.exception("Failed to read SQL file: %s", path)
        raise DatabaseQueryError(f"Failed to read SQL file: {path}") from exc


def _extract_marker(sql_text: str, pattern: re.Pattern[str]) -> str | None:
    """Return the first executable statement marked in a .sql file."""
    match = pattern.search(sql_text)
    if match:
        return match.group(1).strip().rstrip(";")
    return None


def _strip_go_batches(sql_text: str) -> str:
    """Return the last non-empty batch when the file uses SSMS GO separators."""
    batches = [b.strip() for b in _GO_SPLIT.split(sql_text) if b.strip()]
    if not batches:
        raise DatabaseQueryError("SQL file is empty")
    return batches[-1]


def _resolve_executable_sql(sql_file_path: Path, marker_pattern: re.Pattern[str]) -> str:
    """
    Resolve runnable SQL from a file.

    Prefers ``-- QUERY:`` or ``-- EXEC:`` markers (runtime execution).
    Falls back to the last GO-delimited batch for standalone query files.
    """
    sql_text = _load_sql_text(sql_file_path)
    marked = _extract_marker(sql_text, marker_pattern)
    if marked:
        return marked
    if marker_pattern is _MARKER_QUERY:
        raise DatabaseQueryError(
            f"No -- QUERY: marker in {sql_file_path}. "
            "Add a QUERY marker for view execution."
        )
    if marker_pattern is _MARKER_EXEC:
        raise DatabaseQueryError(
            f"No -- EXEC: marker in {sql_file_path}. "
            "Add an EXEC marker for procedure execution."
        )
    return _strip_go_batches(sql_text)


def _rows_to_dicts(result: Result[Any]) -> list[dict[str, Any]]:
    """Convert a SQLAlchemy result set to a list of row dictionaries."""
    return [dict(row) for row in result.mappings().all()]


def _apply_row_limit(sql: str, limit: int) -> str:
    """
    Inject ``TOP n`` into a view ``SELECT *`` query (SQL Server).

    Only positive integer limits are accepted — the value is interpolated as a
    literal (not a bind param) because ``TOP`` does not accept parameters in all
    SQL Server contexts. Callers must pass a validated ``int``.
    """
    if limit <= 0:
        raise DatabaseQueryError(f"limit must be a positive integer, got {limit}")

    stripped = sql.strip().rstrip(";")
    match = _TOP_SELECT.match(stripped)
    if not match:
        raise DatabaseQueryError(
            "Cannot apply row limit: expected a SELECT * query from the view "
            f"-- QUERY: marker. Got: {stripped[:120]!r}"
        )
    return (
        f"{match.group(1)} TOP {limit}{match.group(2)}{match.group(3)}"
        f"{stripped[match.end():]}"
    )


def _execute_sql(
    sql: str,
    params: dict[str, Any] | None,
    *,
    sql_file_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Execute SQL inside a connection context manager."""
    bind_params = params or {}
    source = str(sql_file_path) if sql_file_path else "inline marker"
    logger.debug("Executing SQL from %s with params %s", source, list(bind_params.keys()))

    try:
        with get_connection() as connection:
            result = connection.execute(text(sql), bind_params)
            if result.returns_rows:
                rows = _rows_to_dicts(result)
                logger.debug("Query returned %s rows", len(rows))
                return rows
            logger.debug("Statement executed (no result set)")
            return []
    except SQLAlchemyError as exc:
        logger.exception("SQL execution failed (source=%s)", source)
        raise DatabaseQueryError(f"SQL execution failed: {source}") from exc


def _view_path(view_name: str, paths: ProjectPaths) -> Path:
    """Map a logical view name to its .sql file via ProjectPaths."""
    settings = get_settings()
    views_cfg: dict[str, str] = settings.database["views"]

    if view_name in views_cfg:
        key = view_name
    else:
        key = next((k for k, v in views_cfg.items() if v == view_name), None)
        if key is None:
            logger.error("Unknown view name: %s", view_name)
            raise DatabaseQueryError(
                f"Unknown view '{view_name}'. Valid keys: {list(views_cfg.keys())}"
            )

    path_map: dict[str, Path] = {
        "user_item": paths.sql_view_user_item,
        "product_catalog": paths.sql_view_product_catalog,
        "user_interactions": paths.sql_view_user_interactions,
    }
    sql_path = path_map.get(key)
    if sql_path is None:
        raise DatabaseQueryError(f"No SQL path configured for view key '{key}'")
    return sql_path


def _procedure_path(proc_name: str, paths: ProjectPaths) -> Path:
    """Map a logical procedure name to its .sql file via ProjectPaths."""
    settings = get_settings()
    procs_cfg: dict[str, str] = settings.database["procedures"]

    if proc_name in procs_cfg:
        key = proc_name
    else:
        key = next((k for k, v in procs_cfg.items() if v == proc_name), None)
        if key is None:
            logger.error("Unknown procedure name: %s", proc_name)
            raise DatabaseQueryError(
                f"Unknown procedure '{proc_name}'. Valid keys: {list(procs_cfg.keys())}"
            )

    path_map: dict[str, Path] = {
        "get_user_history": paths.sql_proc_get_user_history,
        "log_recommendation": paths.sql_proc_log_recommendation,
        "log_model_metric": paths.sql_proc_log_model_metric,
    }
    sql_path = path_map.get(key)
    if sql_path is None:
        raise DatabaseQueryError(f"No SQL path configured for procedure key '{key}'")
    return sql_path


def execute_view(
    view_name: str,
    params: dict[str, Any] | None = None,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """
    Execute a SELECT against a deployed view.

    SQL is loaded from the matching file in ``sql/views/`` (``-- QUERY:`` marker).
    ``params`` are optional bind parameters appended as a WHERE clause is not
    applied automatically — use ``execute_query`` for filtered ad-hoc files.

    When ``limit`` is set, the marker query becomes ``SELECT TOP {limit} * ...``
    so large views can be sampled without loading the full result set into memory.
    Omit ``limit`` (default) to fetch all rows — use for training and batch jobs.
    """
    paths = ProjectPaths()
    sql_path = _view_path(view_name, paths)
    sql = _resolve_executable_sql(sql_path, _MARKER_QUERY)

    if limit is not None:
        sql = _apply_row_limit(sql, limit)
        logger.info(
            "execute_view(%s): row limit TOP %s applied",
            view_name,
            limit,
        )

    if params:
        logger.warning(
            "execute_view(%s) received params %s but view SQL has no bind placeholders",
            view_name,
            list(params.keys()),
        )

    return _execute_sql(sql, params, sql_file_path=sql_path)


def call_procedure(
    proc_name: str,
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Execute a stored procedure via its ``-- EXEC:`` marker in ``sql/procedures/``.

    Example::

        call_procedure(
            "get_user_history",
            {"user_id": "AAP7PPBU72QFM", "top_n": 50},
        )
    """
    paths = ProjectPaths()
    sql_path = _procedure_path(proc_name, paths)
    sql = _resolve_executable_sql(sql_path, _MARKER_EXEC)
    return _execute_sql(sql, params, sql_file_path=sql_path)


def execute_query(
    sql_file_path: Path | str,
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Execute SQL loaded from an arbitrary ``.sql`` file (e.g. Power BI / sample queries).

    For multi-batch SSMS scripts, uses the last ``GO`` batch unless a ``-- QUERY:``
    or ``-- EXEC:`` marker is present.
    """
    path = Path(sql_file_path)
    sql_text = _load_sql_text(path)
    sql = (
        _extract_marker(sql_text, _MARKER_QUERY)
        or _extract_marker(sql_text, _MARKER_EXEC)
        or _strip_go_batches(sql_text)
    )
    return _execute_sql(sql, params, sql_file_path=path)


def fetch_recommendation_log(lookback_days: int) -> list[dict[str, Any]]:
    """
    Return RecommendationLog rows from the last ``lookback_days`` (UTC).

    SQL: ``sql/queries/monitoring_recommendation_log.sql``.
    """
    paths = ProjectPaths()
    return execute_query(
        paths.sql_query_monitoring_recommendation_log,
        {"lookback_days": lookback_days},
    )


def fetch_daily_ctr(lookback_days: int = 1) -> list[dict[str, Any]]:
    """
    Return per-day proxy CTR aggregates for the lookback window.

    SQL: ``sql/queries/monitoring_daily_ctr.sql``.
    """
    paths = ProjectPaths()
    return execute_query(
        paths.sql_query_monitoring_daily_ctr,
        {"lookback_days": lookback_days},
    )


def fetch_weekly_ndcg_trend(lookback_weeks: int = 8) -> list[dict[str, Any]]:
    """
    Return weekly average NDCG rows from ModelMetrics.

    SQL: ``sql/queries/monitoring_weekly_ndcg.sql``.
    """
    paths = ProjectPaths()
    return execute_query(
        paths.sql_query_monitoring_weekly_ndcg,
        {"lookback_weeks": lookback_weeks},
    )


def fetch_coverage_ratio(lookback_days: int) -> list[dict[str, Any]]:
    """
    Return catalog coverage KPIs for recommendations in the lookback window.

    SQL: ``sql/queries/monitoring_coverage.sql``.
    """
    paths = ProjectPaths()
    return execute_query(
        paths.sql_query_monitoring_coverage,
        {"lookback_days": lookback_days},
    )


def fetch_interactions_window(window_days: int) -> list[dict[str, Any]]:
    """
    Return interaction rows for drift detection (current production window).

    SQL: ``sql/queries/monitoring_interactions_window.sql``.
    """
    paths = ProjectPaths()
    return execute_query(
        paths.sql_query_monitoring_interactions_window,
        {"window_days": window_days},
    )


def log_model_metric(
    model_name: str,
    metric_name: str,
    metric_value: float,
    k_value: int | None = None,
) -> list[dict[str, Any]]:
    """
    Insert a KPI row into ModelMetrics via ``sp_log_model_metric``.

    Mirrors the ``call_procedure('log_recommendation', ...)`` pattern used by the API.
    """
    params: dict[str, Any] = {
        "model_name": model_name,
        "metric_name": metric_name,
        "metric_value": float(metric_value),
        "k_value": k_value,
    }
    return call_procedure("log_model_metric", params)
