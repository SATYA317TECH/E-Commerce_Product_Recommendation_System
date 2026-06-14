"""Apply config/logging.yaml once at application startup."""

from __future__ import annotations

import copy
import logging
import logging.config
from pathlib import Path
from typing import Any

import yaml

from src.config.settings import get_settings

_CONFIGURED = False


def _resolve_handler_paths(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Turn relative log file paths in logging.yaml into absolute paths."""
    resolved = copy.deepcopy(config)
    handlers = resolved.get("handlers", {})
    for handler in handlers.values():
        if not isinstance(handler, dict):
            continue
        filename = handler.get("filename")
        if filename is None:
            continue
        path = Path(filename)
        if not path.is_absolute():
            handler["filename"] = str((project_root / path).resolve())
    return resolved


def configure_logging(force: bool = False) -> None:
    """
    Load config/logging.yaml and configure the logging module.

    Safe to call multiple times; configuration is applied only once unless
    force=True (intended for tests).
    """
    global _CONFIGURED

    if _CONFIGURED and not force:
        return

    settings = get_settings()
    logging_path = settings.project_root / "config" / "logging.yaml"

    if not logging_path.is_file():
        raise FileNotFoundError(f"Logging config not found: {logging_path}")

    with logging_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not config:
        raise ValueError(f"Logging config is empty: {logging_path}")

    config = _resolve_handler_paths(config, settings.project_root)
    logging.config.dictConfig(config)
    _CONFIGURED = True


def is_logging_configured() -> bool:
    """Return whether configure_logging() has been applied."""
    return _CONFIGURED


def reset_logging_state() -> None:
    """Reset one-time guard (for tests only)."""
    global _CONFIGURED
    _CONFIGURED = False


# Alias used by numbered scripts (02_eda.py, etc.)
setup_logging = configure_logging
