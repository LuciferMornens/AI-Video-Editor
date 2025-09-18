from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_run_logger(
    run_id: str,
    log_path: Path,
    level: str,
    to_stdout: bool,
) -> logging.Logger:
    logger_name = f"gling.run.{run_id}"
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Remove existing handlers to avoid duplicate logs when reusing the same logger name.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    file_handler.setLevel(numeric_level)
    logger.addHandler(file_handler)

    if to_stdout:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
        stream_handler.setLevel(numeric_level)
        logger.addHandler(stream_handler)

    return logger


def truncate(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def log_blob(logger: logging.Logger, label: str, content: Optional[str], limit: int) -> None:
    if content is None:
        logger.debug("%s: <empty>", label)
        return
    truncated = truncate(content, limit)
    logger.debug("%s (%d chars, showing %d):\n%s", label, len(content), len(truncated), truncated)


__all__ = ["configure_run_logger", "log_blob", "truncate"]
