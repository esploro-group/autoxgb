"""Logging utilities for AutoXGBoost."""

import json
import logging
import os
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def json_logging() -> bool:
    return os.environ.get("AUTOXGB_LOG_FORMAT", "").lower() == "json"


class _ServiceFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if rid := request_id.get():
            message += f" request_id={rid}"
        if job := getattr(record, "job_id", None):
            message += f" job_id={job}"
        return message


class JsonFormatter(logging.Formatter):
    """Only include the service's documented fields, never raw exception details."""

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage().strip(),
                "request_id": request_id.get(),
                "job_id": getattr(record, "job_id", None),
            }
        )


def setup_logger(
    name: str = "autoxgb",
    level: str = "INFO",
    log_file: str | Path | None = None,
    format_string: Optional[str] = None,
    *,
    stderr: bool = False,
) -> logging.Logger:
    """
    Set up logger with Rich handler for beautiful console output.

    Args:
        name: Logger name
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path for logging
        format_string: Custom format string for Rich output
        stderr: Keep server logs off stdout (required by MCP stdio)

    Returns:
        logger: Configured logger instance
    """
    levels = logging.getLevelNamesMapping()
    normalized_level = level.upper()

    if normalized_level not in levels:
        accepted = ", ".join(sorted(levels))
        raise ValueError(f"unknown log level {level!r}; expected one of {accepted}")

    logger = logging.getLogger(name)
    logger.setLevel(levels[normalized_level])
    # Remove and close existing handlers so earlier file handlers release their files
    for old_handler in list(logger.handlers):
        logger.removeHandler(old_handler)
        old_handler.close()

    console_handler: logging.Handler
    if json_logging():
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(JsonFormatter())
    else:
        console_handler = RichHandler(
            console=Console(stderr=True) if stderr else None,
            rich_tracebacks=True,
            markup=not stderr,
            show_time=True,
            show_path=False,
        )
        formatter = _ServiceFormatter if stderr else logging.Formatter
        console_handler.setFormatter(formatter(format_string or "%(message)s"))
    if stderr:
        logger.propagate = False
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        file_handler.setFormatter(
            JsonFormatter() if json_logging() else logging.Formatter(file_format)
        )
        logger.addHandler(file_handler)

    return logger
