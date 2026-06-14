#!/usr/bin/env python
"""
Entry point: run the full model training pipeline (features → hybrid).

Chains scripts 03 → 04 → 05 → 06 via subprocess and stops on first failure.

Run from project root::

    python scripts/run_training_pipeline.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.monitoring.logger import get_logger
from src.utils.logging_config import setup_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)

PIPELINE_SCRIPTS = (
    "03_clean_and_features.py",
    "04_train_collaborative.py",
    "05_train_content.py",
    "06_train_hybrid.py",
)


def run_pipeline() -> int:
    """Execute numbered training scripts in order; return first non-zero exit code."""
    setup_logging()
    paths = ProjectPaths()
    python = sys.executable

    print("=" * 60)
    print("HybridRecSys — Full Training Pipeline")
    print("=" * 60)

    for script_name in PIPELINE_SCRIPTS:
        script_path = paths.scripts / script_name
        if not script_path.is_file():
            logger.error("Pipeline script not found: %s", script_path)
            print(f"ERROR: Missing script {script_path}", file=sys.stderr)
            return 1

        print(f"\n>>> Running {script_name}")
        logger.info("Starting pipeline step: %s", script_name)

        result = subprocess.run(
            [python, str(script_path)],
            cwd=str(paths.root),
            check=False,
        )

        if result.returncode != 0:
            logger.error(
                "Pipeline stopped: %s exited with code %s",
                script_name,
                result.returncode,
            )
            print(
                f"\nERROR: {script_name} failed (exit code {result.returncode}). "
                "Pipeline aborted.",
                file=sys.stderr,
            )
            return result.returncode

        print(f"<<< Completed {script_name}")

    print("\n" + "=" * 60)
    print("Training pipeline completed successfully.")
    print("=" * 60)
    logger.info("Full training pipeline finished successfully")
    return 0


def main() -> int:
    return run_pipeline()


if __name__ == "__main__":
    raise SystemExit(main())
