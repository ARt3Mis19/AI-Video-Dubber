"""
modules/logger.py — Centralized logging setup
==============================================
All modules import setup_logger() from here so we get
consistent formatting, file logging, and level control.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


_LOG_DIR = Path("./logs")
_LOG_DIR.mkdir(exist_ok=True)

# One log file per run, named by timestamp
_LOG_FILE = _LOG_DIR / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

# Shared file handler so all loggers write to the same file
_file_handler = logging.FileHandler(_LOG_FILE, encoding="utf-8")
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
    datefmt="%H:%M:%S"
))

_console_handler = logging.StreamHandler(sys.stdout)
_console_handler.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S"
))


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """
    Get (or create) a named logger.
    All loggers share the same file and console handlers.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.addHandler(_file_handler)
        logger.addHandler(_console_handler)
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        logger.propagate = False
    return logger
