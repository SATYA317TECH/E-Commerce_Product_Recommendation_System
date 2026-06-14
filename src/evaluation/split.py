"""
Temporal train/test splitting for recommendation evaluation.

Splits strictly by ``event_timestamp`` — never uses random splitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

INTERACTION_COLUMNS = [
    "user_id",
    "item_id",
    "rating",
    "helpful_vote",
    "verified_purchase",
    "event_timestamp",
]


@dataclass
class TemporalSplit:
    """Time-based split result for offline evaluation."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    cutoff_timestamp: int
    test_ground_truth: dict[str, list[str]]
    test_users: list[str]
    train_items_by_user: dict[str, set[str]]


def load_interactions(
    paths: ProjectPaths | None = None,
    *,
    source: str = "csv",
) -> pd.DataFrame:
    """
    Load row-level interactions with ``event_timestamp``.

    Parameters
    ----------
    paths:
        Project paths (defaults to ``ProjectPaths()``).
    source:
        ``"csv"`` reads ``interactions.csv`` (default). ``"sql"`` uses the database
        layer when a query file is available; falls back to CSV on failure.
    """
    project_paths = paths or ProjectPaths()
    settings = get_settings()

    if source == "sql":
        try:
            from src.database.queries import execute_query

            sql_path = project_paths.sql_root / "queries" / "get_interactions.sql"
            if sql_path.is_file():
                rows = execute_query(sql_path)
                df = pd.DataFrame(rows)
                if not df.empty:
                    return _normalize_interactions_df(df)
        except Exception as exc:
            logger.warning("SQL interaction load failed, falling back to CSV: %s", exc)

    csv_path = project_paths.interactions_csv
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Interactions file not found: {csv_path}. Run scripts/01_prepare_csv.py."
        )

    delimiter = settings.ingestion.get("csv_delimiter", "|")
    encoding = settings.ingestion.get("csv_encoding", "utf-8-sig")

    df = pd.read_csv(
        csv_path,
        sep=delimiter,
        encoding=encoding,
        usecols=INTERACTION_COLUMNS,
        dtype={
            "user_id": str,
            "item_id": str,
            "helpful_vote": "Int64",
            "verified_purchase": "Int64",
        },
    )
    return _normalize_interactions_df(df)


def _normalize_interactions_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce interaction columns."""
    missing = set(INTERACTION_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Interactions data missing columns: {sorted(missing)}")

    out = df[INTERACTION_COLUMNS].copy()
    out["user_id"] = out["user_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    out["event_timestamp"] = pd.to_numeric(
        out["event_timestamp"], errors="coerce"
    ).astype("Int64")
    out = out.dropna(subset=["user_id", "item_id", "event_timestamp"])
    out["event_timestamp"] = _event_timestamps_to_unix_seconds(
        out["event_timestamp"]
    )
    out = out.sort_values("event_timestamp").reset_index(drop=True)

    logger.info(
        "Loaded %s interactions (%s users, %s items)",
        len(out),
        out["user_id"].nunique(),
        out["item_id"].nunique(),
    )
    return out


def load_interactions_aligned_to_training_matrix(
    paths: ProjectPaths | None = None,
) -> pd.DataFrame:
    """
    Load interactions limited to users/items present in ``user_item_matrix.npz``.

    Offline models (ALS/NCF) only rank items from this catalog. Evaluating on the
    full 6M-row CSV without alignment yields zero metric overlap.
    """
    import joblib

    project_paths = paths or ProjectPaths()
    matrix_path = project_paths.user_item_matrix
    user_encoder_path = project_paths.data_features / "user_encoder.pkl"
    item_encoder_path = project_paths.data_features / "item_encoder.pkl"

    artifact_paths = (matrix_path, user_encoder_path, item_encoder_path)
    if not all(path.is_file() for path in artifact_paths):
        logger.warning(
            "Training matrix or encoders missing (%s); using full interactions CSV",
            matrix_path,
        )
        return load_interactions(project_paths)

    user_encoder = joblib.load(user_encoder_path)
    item_encoder = joblib.load(item_encoder_path)
    trained_users = {str(uid) for uid in user_encoder.classes_}
    trained_items = {str(iid) for iid in item_encoder.classes_}

    df = load_interactions(project_paths)
    aligned = df[
        df["user_id"].isin(trained_users) & df["item_id"].isin(trained_items)
    ].copy()

    logger.info(
        "Aligned to training catalog: %s interactions (%s users, %s items) "
        "from %s CSV rows",
        len(aligned),
        aligned["user_id"].nunique(),
        aligned["item_id"].nunique(),
        len(df),
    )
    return aligned


def _event_timestamps_to_unix_seconds(series: pd.Series) -> pd.Series:
    """
    Coerce interaction timestamps to Unix **seconds** (Amazon 2018 uses seconds).

    Values above 1e12 are treated as milliseconds and scaled down.
    """
    ts = series.astype("int64")
    max_ts = int(ts.max())
    min_ts = int(ts.min())
    if max_ts > 10**12:
        logger.warning(
            "event_timestamp max=%s looks like milliseconds; converting to seconds",
            max_ts,
        )
        ts = ts // 1000
        max_ts = int(ts.max())
    if min_ts < 0 or max_ts > 2_000_000_000:
        raise ValueError(
            f"event_timestamp out of expected Unix seconds range: min={min_ts}, max={max_ts}"
        )
    return ts


def _format_cutoff_utc(cutoff: int) -> str:
    """Human-readable UTC label for logs."""
    return datetime.fromtimestamp(cutoff, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _resolve_cutoff_timestamp(
    interactions: pd.DataFrame,
    *,
    cutoff_date: int | None,
    test_days: int,
) -> int:
    """Compute cutoff as Unix seconds: train < cutoff, test >= cutoff."""
    if cutoff_date is not None:
        return int(cutoff_date)

    max_ts = int(interactions["event_timestamp"].max())
    seconds_per_day = 86_400
    cutoff = max_ts - int(test_days) * seconds_per_day
    min_ts = int(interactions["event_timestamp"].min())
    cutoff = max(cutoff, min_ts + 1)
    return cutoff


def temporal_train_test_split(
    interactions: pd.DataFrame,
    *,
    cutoff_date: int | None = None,
    test_days: int | None = None,
    min_test_interactions: int | None = None,
    min_train_interactions: int | None = None,
    split_config: dict[str, Any] | None = None,
) -> TemporalSplit:
    """
    Split interactions by time for recommendation evaluation.

    Train: ``event_timestamp < cutoff_date``
    Test:  ``event_timestamp >= cutoff_date``

    Test users are kept only if they have at least ``min_test_interactions`` rows
    in the test window and ``min_train_interactions`` rows in the train window.

    Random splitting is never used.
    """
    cfg = split_config or get_settings().evaluation.get("split", {})
    days = int(test_days if test_days is not None else cfg.get("test_days", 30))
    min_test = int(
        min_test_interactions
        if min_test_interactions is not None
        else cfg.get("min_test_interactions", 2)
    )
    min_train = int(
        min_train_interactions
        if min_train_interactions is not None
        else cfg.get("min_train_interactions", 5)
    )

    if str(cfg.get("method", "time_based")).lower() not in ("time_based", "temporal"):
        raise ValueError(
            "Only time_based splitting is supported for recommendation evaluation."
        )

    cutoff = _resolve_cutoff_timestamp(
        interactions,
        cutoff_date=cutoff_date,
        test_days=days,
    )

    train_raw = interactions[interactions["event_timestamp"] < cutoff]
    test_raw = interactions[interactions["event_timestamp"] >= cutoff]

    if train_raw.empty or test_raw.empty:
        raise ValueError(
            f"Temporal split produced empty train ({len(train_raw)}) or "
            f"test ({len(test_raw)}) set at cutoff={cutoff} ({_format_cutoff_utc(cutoff)})."
        )

    test_counts = test_raw.groupby("user_id").size()
    train_counts = train_raw.groupby("user_id").size()

    eligible_users = [
        str(user_id)
        for user_id in test_counts.index
        if test_counts[user_id] >= min_test and train_counts.get(user_id, 0) >= min_train
    ]

    if not eligible_users:
        raise ValueError(
            f"No users meet min_test_interactions={min_test} and "
            f"min_train_interactions={min_train}."
        )

    test_df = test_raw[test_raw["user_id"].isin(eligible_users)].copy()
    train_df = train_raw[train_raw["user_id"].isin(eligible_users)].copy()

    test_ground_truth: dict[str, list[str]] = (
        test_df.groupby("user_id")["item_id"]
        .apply(lambda items: sorted(set(items.astype(str))))
        .to_dict()
    )

    train_items_by_user: dict[str, set[str]] = (
        train_df.groupby("user_id")["item_id"]
        .apply(lambda items: set(items.astype(str)))
        .to_dict()
    )

    min_ts = int(interactions["event_timestamp"].min())
    max_ts = int(interactions["event_timestamp"].max())
    logger.info(
        "Temporal split: cutoff=%s (%s) | data range %s → %s",
        cutoff,
        _format_cutoff_utc(cutoff),
        _format_cutoff_utc(min_ts),
        _format_cutoff_utc(max_ts),
    )
    logger.info(
        "Temporal split (all interactions): train_rows=%s test_rows=%s (test_days=%s)",
        len(train_raw),
        len(test_raw),
        days,
    )
    logger.info(
        "Temporal split (eligible users=%s, min_train=%s, min_test=%s): "
        "train_rows=%s test_rows=%s",
        len(eligible_users),
        min_train,
        min_test,
        len(train_df),
        len(test_df),
    )
    if len(eligible_users) < 100:
        logger.warning(
            "Fewer than 100 eligible test users (%s). Offline metrics may be unstable; "
            "consider increasing evaluation.split.test_days in config.yaml.",
            len(eligible_users),
        )

    return TemporalSplit(
        train_df=train_df,
        test_df=test_df,
        cutoff_timestamp=cutoff,
        test_ground_truth=test_ground_truth,
        test_users=eligible_users,
        train_items_by_user=train_items_by_user,
    )
