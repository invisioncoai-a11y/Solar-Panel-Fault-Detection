"""Structured logging utilities for pipeline stages."""

import logging
from typing import Optional


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured stream logger without side-effect file writes."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_warnings_and_errors(
    logger: Optional[logging.Logger],
    warnings: list[str],
    errors: list[str],
) -> None:
    """Emit structured warnings and errors to the provided logger."""
    if logger is None:
        return
    for msg in warnings:
        logger.warning(msg)
    for msg in errors:
        logger.error(msg)
