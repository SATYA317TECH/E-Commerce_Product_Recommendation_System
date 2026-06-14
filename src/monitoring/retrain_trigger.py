"""
Automated retraining trigger based on data drift and configured thresholds.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.config.settings import Settings, get_settings
from src.monitoring.drift import run_drift_detection
from src.monitoring.logger import get_logger
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrainDecision:
    """Outcome of a drift check and optional pipeline execution."""

    drift_score: float
    threshold: float
    triggered: bool
    pipeline_exit_code: int | None
    message: str
    checked_at: datetime


def _log_trigger_event(message: str, *, paths: ProjectPaths) -> None:
    """Append a timestamped retrain event to logs/app.log."""
    paths.logs.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"{timestamp} | RETRAIN_TRIGGER | {message}\n"
    with paths.app_log.open("a", encoding="utf-8") as handle:
        handle.write(line)
    logger.info(message)


def evaluate_retrain(
    *,
    paths: ProjectPaths | None = None,
    settings: Settings | None = None,
    run_pipeline: bool = True,
) -> RetrainDecision:
    """
    Run drift detection and optionally launch the training pipeline.

    Parameters
    ----------
    paths:
        Project paths (pipeline script, logs).
    settings:
        Application settings (retrain thresholds, enable flag).
    run_pipeline:
        When False, only evaluate drift without subprocess execution (tests).

    Returns
    -------
    RetrainDecision
        Structured outcome including drift score and trigger status.
    """
    settings = settings or get_settings()
    paths = paths or ProjectPaths(settings)
    retrain_cfg = settings.monitoring.get("retrain", {})

    enabled = bool(retrain_cfg.get("enabled", True))
    threshold = float(retrain_cfg.get("drift_trigger_threshold", 0.30))

    drift_score = run_drift_detection(paths=paths, settings=settings)
    checked_at = datetime.now(timezone.utc)

    if not enabled:
        message = (
            f"Retrain disabled in config — drift_score={drift_score:.4f}, "
            f"threshold={threshold:.4f}"
        )
        _log_trigger_event(message, paths=paths)
        return RetrainDecision(
            drift_score=drift_score,
            threshold=threshold,
            triggered=False,
            pipeline_exit_code=None,
            message=message,
            checked_at=checked_at,
        )

    triggered = drift_score >= threshold
    pipeline_exit_code: int | None = None

    if not triggered:
        message = (
            f"No retrain — drift_score={drift_score:.4f} below threshold={threshold:.4f}"
        )
        _log_trigger_event(message, paths=paths)
        return RetrainDecision(
            drift_score=drift_score,
            threshold=threshold,
            triggered=False,
            pipeline_exit_code=None,
            message=message,
            checked_at=checked_at,
        )

    pipeline_script = paths.retrain_pipeline_script
    message = (
        f"Retrain triggered — drift_score={drift_score:.4f} >= threshold={threshold:.4f}; "
        f"pipeline={pipeline_script}"
    )
    _log_trigger_event(message, paths=paths)

    if run_pipeline:
        if not pipeline_script.is_file():
            fail_message = f"Pipeline script not found: {pipeline_script}"
            _log_trigger_event(fail_message, paths=paths)
            raise FileNotFoundError(fail_message)

        logger.info("Launching training pipeline: %s", pipeline_script)
        result = subprocess.run(
            [sys.executable, str(pipeline_script)],
            cwd=str(paths.root),
            check=False,
        )
        pipeline_exit_code = result.returncode

        completion = (
            f"Pipeline finished with exit_code={pipeline_exit_code} "
            f"(drift_score={drift_score:.4f})"
        )
        _log_trigger_event(completion, paths=paths)

        if pipeline_exit_code != 0:
            logger.error(completion)
        else:
            logger.info(completion)

        message = completion

    return RetrainDecision(
        drift_score=drift_score,
        threshold=threshold,
        triggered=True,
        pipeline_exit_code=pipeline_exit_code,
        message=message,
        checked_at=checked_at,
    )


def main() -> int:
    """CLI entry point for scheduled drift checks."""
    decision = evaluate_retrain()
    if decision.triggered and decision.pipeline_exit_code not in (None, 0):
        return int(decision.pipeline_exit_code or 1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
