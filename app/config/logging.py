"""Loguru configuration: console + a UTF-8 rotating file in the project's log folder."""

import sys

from loguru import logger

from app.config.settings import get_settings

__all__ = ["configure_logging", "logger"]


def configure_logging() -> None:
    """Configure loguru sinks and format for the whole application."""
    settings = get_settings()
    logger.remove()
    logger.add(
        sys.stdout,
        level=settings.log_level.upper(),
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )
    logger.add(
        settings.log_path / "documind.log",
        level=settings.log_level.upper(),
        rotation="10 MB",
        retention="7 days",
        encoding="utf-8",  # French/Arabic text must survive on Windows (cp1252 console)
        enqueue=True,
    )
