"""Regression tests for storage configuration loaded from environment variables."""

import pytest

from autoxgb.storage.base import StorageType
from autoxgb.storage.factory import _config_from_env


def test_config_from_env_defaults_to_local_when_unset(monkeypatch):
    monkeypatch.delenv("AUTOXGB_STORAGE_TYPE", raising=False)

    config = _config_from_env()

    assert config.storage_type is StorageType.LOCAL


def test_config_from_env_strips_whitespace_and_ignores_case_for_s3(monkeypatch):
    monkeypatch.setenv("AUTOXGB_STORAGE_TYPE", " S3 ")

    config = _config_from_env()

    assert config.storage_type is StorageType.S3


def test_config_from_env_ignores_case_for_local(monkeypatch):
    monkeypatch.setenv("AUTOXGB_STORAGE_TYPE", "LOCAL")

    config = _config_from_env()

    assert config.storage_type is StorageType.LOCAL


def test_config_from_env_rejects_unsupported_storage_type(monkeypatch):
    monkeypatch.setenv("AUTOXGB_STORAGE_TYPE", "s4")

    with pytest.raises(ValueError) as exc_info:
        _config_from_env()

    message = str(exc_info.value)
    assert "AUTOXGB_STORAGE_TYPE" in message
    assert "s4" in message
    assert "local" in message
    assert "s3" in message
