"""Centralized rotating file logging with secret masking for full application observability."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from jobscrapper.errors import mask

DEFAULT_LOG_FILE = "jobscrapper.log"
MAX_LOG_BYTES = 5_000_000
BACKUP_COUNT = 5
LOG_LEVEL_ENV = "AIHAWK_LOG_LEVEL"


class _MaskingFormatter(logging.Formatter):
    """Formatter that masks API keys and secrets in every log record."""

    def format(self, record: logging.LogRecord) -> str:
        return mask(super().format(record))


def _resolve_level(default: int = logging.DEBUG) -> int:
    raw = os.environ.get(LOG_LEVEL_ENV, "").strip().upper()
    if not raw:
        return default
    resolved = logging.getLevelName(raw)
    return resolved if isinstance(resolved, int) else default


def setup_logging(log_dir: Path | None = None, *, level: int | None = None) -> Path:
    """Configure rotating debug file logging under `log_dir` (defaults to `<cwd>/logs`)."""
    effective_level = _resolve_level() if level is None else level
    target_dir = (log_dir or (Path.cwd() / "logs")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / DEFAULT_LOG_FILE

    root_logger = logging.getLogger("jobscrapper")
    root_logger.setLevel(effective_level)
    root_logger.propagate = False

    for existing in list(root_logger.handlers):
        if isinstance(existing, RotatingFileHandler) and Path(existing.baseFilename).resolve() == log_path:
            existing.setLevel(effective_level)
            return log_path

    handler = RotatingFileHandler(log_path, maxBytes=MAX_LOG_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8")
    handler.setLevel(effective_level)
    handler.setFormatter(_MaskingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger.addHandler(handler)
    return log_path
