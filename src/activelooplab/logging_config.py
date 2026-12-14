"""Configurable logging setup for ActiveLoopLab (local-only, zero telemetry)."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "activelooplab") -> logging.Logger:
    """Return a package logger with a default stream handler if unconfigured."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def configure_logging(level: int | str = logging.INFO) -> logging.Logger:
    """Configure root ActiveLoopLab logger verbosity."""
    logger = get_logger("activelooplab")
    logger.setLevel(level)
    for handler in logger.handlers:
        handler.setLevel(level)
    return logger
