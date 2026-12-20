"""Tests for NotificationService channel validation."""

import pytest

from autoxgb.mlops.notifications import NotificationService


def test_unknown_channel_is_rejected_at_construction():
    with pytest.raises(ValueError, match="'Slack'.*slack"):
        NotificationService(enabled_channels=["Slack"], use_narrative=False)


def test_all_supported_channels_construct_without_error():
    service = NotificationService(
        enabled_channels=["email", "slack", "webhook", "file"],
        use_narrative=False,
    )
    assert service.enabled_channels == ["email", "slack", "webhook", "file"]


def test_default_channel_is_file():
    service = NotificationService(use_narrative=False)
    assert service.enabled_channels == ["file"]
