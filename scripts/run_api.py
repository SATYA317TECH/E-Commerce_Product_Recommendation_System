#!/usr/bin/env python
"""
Entry point: start the FastAPI recommendation service with uvicorn.

Run from project root (after models are trained)::

    python scripts/run_api.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import uvicorn

from src.config.settings import get_settings
from src.monitoring.logger import get_logger
from src.utils.logging_config import setup_logging

logger = get_logger(__name__)


def main() -> int:
    setup_logging()
    settings = get_settings()
    api_cfg = settings.api

    host = str(api_cfg.get("host", "0.0.0.0"))
    port = int(api_cfg.get("port", 8000))
    reload = bool(api_cfg.get("reload", False))
    workers = int(api_cfg.get("workers", 1))

    print("=" * 60)
    print("HybridRecSys — API Server")
    print("=" * 60)
    print(f"  Host:    {host}")
    print(f"  Port:    {port}")
    print(f"  Reload:  {reload}")
    print(f"  Workers: {workers}")
    print(f"  Docs:    http://{host if host != '0.0.0.0' else '127.0.0.1'}:{port}/docs")
    print("=" * 60)

    logger.info("Starting uvicorn on %s:%s", host, port)

    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers if not reload else 1,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
