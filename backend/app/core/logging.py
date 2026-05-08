"""
Verifiable RAG — Logging Configuration
Uses loguru for structured, leveled logging.
"""

import sys
import io
from loguru import logger
from app.core.config import settings


def setup_logging() -> None:
    """Configure application-wide logging with Windows-safe UTF-8 output."""
    logger.remove()

    log_level = "DEBUG" if settings.DEBUG else "INFO"

    # Wrap stdout with UTF-8 encoding for Windows compatibility
    utf8_stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

    logger.add(
        utf8_stdout,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=False,   # Disable color to avoid encoding issues on Windows
    )

    logger.add(
        "logs/verifiable_rag.log",
        level="INFO",
        rotation="10 MB",
        retention="7 days",
        compression="zip",
        encoding="utf-8",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    )
