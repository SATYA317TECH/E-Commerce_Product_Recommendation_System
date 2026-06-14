#!/usr/bin/env python
"""
Entry point: convert raw Amazon JSON.gz files to pipe-delimited CSVs.

Run from project root::

    python scripts/01_prepare_csv.py

No database contact. After this script, run sql/ingest_via_bulk.sql in SSMS.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when run as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.prepare_bulk_csv import run_prepare_bulk_csv
from src.data.validation import validate_prepared_csvs
from src.monitoring.logger import get_logger
from src.utils.logging_config import configure_logging
from src.utils.paths import ProjectPaths

logger = get_logger(__name__)


def main() -> int:
    """Prepare bulk CSVs and validate output."""
    configure_logging()
    paths = ProjectPaths()
    paths.make_all()

    logger.info("Starting CSV preparation pipeline")
    print("=" * 60)
    print("HybridRecSys — Prepare BULK INSERT CSVs")
    print("=" * 60)

    try:
        outputs = run_prepare_bulk_csv(paths)
    except FileNotFoundError as exc:
        logger.exception("Raw data file missing")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        logger.exception("CSV preparation failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("-" * 60)
    print("Validating prepared CSV files...")
    try:
        summary = validate_prepared_csvs(paths)
    except ValueError as exc:
        logger.exception("CSV validation failed")
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1

    print("-" * 60)
    print("Validation passed.")
    print(f"  interactions.csv : {outputs['interactions_csv']}")
    print(f"  items.csv        : {outputs['items_csv']}")
    print(f"  interaction rows : {summary['interaction_rows']:,}")
    print(f"  item rows        : {summary['item_rows']:,}")
    print(f"  distinct users   : {summary['distinct_users']:,}")
    print(f"  sparsity ratio   : {summary['sparsity_ratio']:.6f}")
    print("=" * 60)
    print("Next step: run sql/ingest_via_bulk.sql in SSMS")
    print("=" * 60)

    logger.info("CSV preparation pipeline completed successfully")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
