"""
utils/logger.py
───────────────
Structured logging setup using Loguru.
Provides a single `logger` object used across the whole project.
"""

import sys
from loguru import logger as _logger
from config.settings import get_settings


def setup_logger() -> None:
    """Configure Loguru with level from settings and pretty format."""
    settings = get_settings()
    _logger.remove()  # Remove default handler

    _logger.add(
        sys.stdout,
        level=settings.log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # Also write to rotating file
    _logger.add(
        "logs/app.log",
        level="DEBUG",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        format="{time} | {level} | {name}:{function}:{line} | {message}",
    )


setup_logger()
logger = _logger
