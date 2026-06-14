"""Shared helper functions — seeding, timing, dates, chunking, safe math."""

from __future__ import annotations

import logging
import random
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator, Iterable, TypeVar

import numpy as np

T = TypeVar("T")

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across Python, NumPy, and PyTorch.

    PyTorch is imported lazily so scripts that do not use deep learning start faster.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


@contextmanager
def timer(label: str = "operation") -> Generator[None, None, None]:
    """Context manager that logs elapsed wall-clock time in seconds."""
    start = time.perf_counter()
    logger.info("Starting %s", label)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("Finished %s in %.3fs", label, elapsed)


def timestamp_to_datetime(
    unix_seconds: int | float,
    *,
    utc: bool = True,
) -> datetime:
    """
    Convert Amazon review unixReviewTime (seconds) to datetime.

    Parameters
    ----------
    unix_seconds:
        Unix timestamp in seconds (2018 schema).
    utc:
        If True, return timezone-aware UTC datetime; else naive local.
    """
    if utc:
        return datetime.fromtimestamp(unix_seconds, tz=timezone.utc)
    return datetime.fromtimestamp(unix_seconds)


def chunk_list(items: Iterable[T], chunk_size: int) -> list[list[T]]:
    """
    Split an iterable into fixed-size chunks.

    Raises ValueError if chunk_size < 1.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    sequence = list(items)
    return [sequence[i : i + chunk_size] for i in range(0, len(sequence), chunk_size)]


def safe_divide(
    numerator: float,
    denominator: float,
    default: float = 0.0,
) -> float:
    """Return numerator / denominator, or default when denominator is zero."""
    if denominator == 0:
        return default
    return numerator / denominator


def format_number(
    value: float | int,
    *,
    decimals: int = 2,
    suffix: str = "",
) -> str:
    """
    Format a number for display (metrics tables, logs, Streamlit).

    Examples: 1234567 → "1.23M", 0.00456 → "0.005"
    """
    if isinstance(value, int):
        value = float(value)

    abs_val = abs(value)
    sign = "-" if value < 0 else ""

    if abs_val >= 1_000_000_000:
        scaled = abs_val / 1_000_000_000
        unit = "B"
    elif abs_val >= 1_000_000:
        scaled = abs_val / 1_000_000
        unit = "M"
    elif abs_val >= 1_000:
        scaled = abs_val / 1_000
        unit = "K"
    else:
        if abs_val < 1 and abs_val > 0:
            return f"{sign}{abs_val:.{decimals}f}{suffix}"
        return f"{sign}{abs_val:,.{decimals}f}{suffix}"

    formatted = f"{scaled:.{decimals}f}".rstrip("0").rstrip(".")
    return f"{sign}{formatted}{unit}{suffix}"
