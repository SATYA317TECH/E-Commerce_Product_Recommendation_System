"""Hybrid E-Commerce Product Recommendation System — core library."""

from src.config.settings import Settings, get_settings
from src.utils.logging_config import configure_logging

__all__ = ["Settings", "configure_logging", "get_settings"]
