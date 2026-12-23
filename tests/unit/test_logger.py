"""Tests for setup_logger handler management."""

import logging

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
