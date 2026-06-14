"""
Data drift detection with Evidently — compare current production data to training baseline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.settings import Settings, get_settings
from src.database.queries import DatabaseQueryError, fetch_interactions_window
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

try:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report
except ImportError:
    DataDriftPreset = None
    Report = None

logger = get_logger(__name__)

_DRIFT_COLUMNS = (
    "user_id",
    "item_id",
    "implicit_score",
    "avg_rating",
    "interaction_count",
    "verified_count",
    "last_event_timestamp",
    "first_event_timestamp",
    "main_category",
    "price",
    "item_avg_rating",
    "item_rating_count",
)


def _load_reference_dataset(reference_path: Path) -> pd.DataFrame:
    """Load the training baseline snapshot (parquet or CSV)."""
    if not reference_path.is_file():
        raise FileNotFoundError(
            f"Drift reference dataset not found: {reference_path}. "
            "Run feature preparation to create data/processed/training_interactions.parquet."
        )

    suffix = reference_path.suffix.lower()
    if suffix == ".parquet":
        reference_df = pd.read_parquet(reference_path)
    elif suffix in {".csv", ".txt"}:
        reference_df = pd.read_csv(reference_path)
    else:
        raise ValueError(f"Unsupported reference dataset format: {reference_path}")

    missing = [col for col in _DRIFT_COLUMNS if col not in reference_df.columns]
    if missing:
        raise ValueError(
            f"Reference dataset missing columns {missing}. "
            f"Expected columns: {list(_DRIFT_COLUMNS)}"
        )

    return reference_df.loc[:, list(_DRIFT_COLUMNS)].copy()


def _load_current_dataset(
    *,
    window_days: int,
    reference_df: pd.DataFrame,
    settings: Settings,
) -> pd.DataFrame:
    """
    Load the current production window.

  Prefers SQL Server interactions; falls back to tail of the reference file when
    the database is unavailable (e.g. local drift smoke tests).
    """
    try:
        rows = fetch_interactions_window(window_days)
        if rows:
            current_df = pd.DataFrame(rows)
            return current_df.loc[:, list(_DRIFT_COLUMNS)].copy()
        logger.warning(
            "No interactions returned for %s-day window; using reference tail",
            window_days,
        )
    except DatabaseQueryError as exc:
        logger.warning("Could not load current window from database: %s", exc)

    sample_size = int(settings.monitoring["drift"].get("current_sample_size", 50_000))
    if len(reference_df) <= sample_size:
        return reference_df.copy()
    return reference_df.tail(sample_size).copy()


def _find_metric_value(payload: Any, key: str) -> float | None:
    """Recursively locate a metric key in Evidently report JSON."""
    if isinstance(payload, dict):
        if key in payload and payload[key] is not None:
            return float(payload[key])
        for value in payload.values():
            found = _find_metric_value(value, key)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            found = _find_metric_value(item, key)
            if found is not None:
                return found
    return None


def _extract_drift_score(report_payload: dict[str, Any]) -> float:
    """
    Parse Evidently report JSON and return share of drifted columns in [0, 1].
    """
    share = _find_metric_value(report_payload, "share_of_drifted_columns")
    if share is not None:
        return float(max(0.0, min(1.0, share)))

    if report_payload.get("dataset_drift") is True:
        return 1.0
    return 0.0


def run_drift_detection(
    *,
    paths: ProjectPaths | None = None,
    settings: Settings | None = None,
    output_html: Path | None = None,
) -> float:
    """
    Compare current data to the training baseline with Evidently.

    Parameters
    ----------
    paths:
        Project paths (reference file, report output directory).
    settings:
        Application settings (drift window, thresholds).
    output_html:
        Optional override for the HTML report path.

    Returns
    -------
    float
        Drift score in ``[0, 1]`` (share of drifted feature columns).
    """
    settings = settings or get_settings()
    paths = paths or ProjectPaths(settings)
    monitor_cfg = settings.monitoring["drift"]

    window_days = int(monitor_cfg.get("current_window_days", 7))
    reference_path = paths.drift_reference_dataset
    report_path = output_html or paths.drift_report_html

    report_path.parent.mkdir(parents=True, exist_ok=True)

    reference_df = _load_reference_dataset(reference_path)
    # ------------------------------------------------
    # DEV / TEST MODE SAMPLING
    # ------------------------------------------------
    reference_df = reference_df.sample(
        n=min(20_000, len(reference_df)),
        random_state=42,
    )

    logger.info(
        "Sampled reference dataset: %s rows",
        len(reference_df),
    )
    current_df = _load_current_dataset(
        window_days=window_days,
        reference_df=reference_df,
        settings=settings,
    )
    # ------------------------------------------------
    # DEV / TEST MODE SAMPLING
    # ------------------------------------------------
    current_df = current_df.sample(
        n=min(5_000, len(current_df)),
        random_state=42,
    )

    logger.info(
        "Sampled current dataset: %s rows",
        len(current_df),
    )
    if current_df.empty:
        raise ValueError("Current dataset for drift detection is empty")

    for column in (
        "implicit_score",
        "avg_rating",
        "interaction_count",
        "verified_count",
        "price",
        "item_avg_rating",
        "item_rating_count",
    ):
        if column in current_df.columns:
            current_df[column] = pd.to_numeric(current_df[column], errors="coerce")
        if column in reference_df.columns:
            reference_df[column] = pd.to_numeric(reference_df[column], errors="coerce")

    if DataDriftPreset is None or Report is None:
        raise ImportError(
            "Evidently is required for drift detection. Install with: pip install evidently"
        )

    drift_share = float(monitor_cfg.get("drift_threshold", 0.25))
    preset = DataDriftPreset(drift_share=drift_share)
    report = Report(metrics=[preset])

    logger.info(
        "Running Evidently drift report (reference=%s rows, current=%s rows, window=%s days)",
        len(reference_df),
        len(current_df),
        window_days,
    )

    report.run(
        current_data=current_df,
        reference_data=reference_df
    )
    
    report.save_html(str(report_path))
    
    report_json_path = paths.artifacts_metrics / "drift_report.json"
    
    report_json = report.json()
    
    report_json_path.write_text(
        report_json,
        encoding="utf-8"
    )
    
    payload = json.loads(report_json)
    drift_score = _extract_drift_score(payload)

    logger.info(
        "Drift detection complete — score=%.4f, report=%s",
        drift_score,
        report_path,
    )
    return float(max(0.0, min(1.0, drift_score)))
