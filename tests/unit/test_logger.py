"""Tests for setup_logger handler management."""

import logging
import pytest

from autoxgb.utils.logger import setup_logger


def test_setup_logger_closes_replaced_file_handler(tmp_path):
    logger = setup_logger("autoxgb.test_logger", log_file=tmp_path / "a.log")
    old_handler = next(h for h in logger.handlers if isinstance(h, logging.FileHandler))

    logger = setup_logger("autoxgb.test_logger", log_file=tmp_path / "b.log")

    try:
        assert old_handler not in logger.handlers
        assert old_handler.stream is None or old_handler.stream.closed
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def test_setup_logger_rejects_unknown_level():
    with pytest.raises(ValueError, match="unknown log level"):
        setup_logger(level="verbose")


@pytest.mark.parametrize("level", ["info", "INFO", "Info"])
def test_setup_logger_accepts_mixed_case_levels(level):
    logger = setup_logger(name="autoxgb.test_levels", level=level)
    try:
        assert logger.level == logging.INFO
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def test_setup_logger_writes_to_string_path(tmp_path):
    path = tmp_path / "logs" / "run.log"
    logger = setup_logger("autoxgb.string_path", log_file=str(path))
    try:
        logger.info("started training")
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
    assert "started training" in path.read_text()
