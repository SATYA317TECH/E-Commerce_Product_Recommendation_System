"""Structured application logging — used by database layer and services."""

from __future__ import annotations

import logging

from src.utils.logging_config import configure_logging

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """
    Return a module-level logger with config/logging.yaml applied once.

    Parameters
    ----------
    name:
        Logger name, typically ``__name__`` of the calling module.
    """
    global _CONFIGURED
    if not _CONFIGURED:
        configure_logging()
        _CONFIGURED = True
    return logging.getLogger(name)
