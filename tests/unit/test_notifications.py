"""Tests for NotificationService."""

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


def _file_notifier(tmp_path):
    return NotificationService(
        enabled_channels=["file"],
        config={"file": {"log_dir": str(tmp_path)}},
        use_narrative=False,
    )


def test_performance_alert_with_zero_baseline_is_sent(tmp_path):
    notifier = _file_notifier(tmp_path)
    degraded = [
        {"metric": "r2", "baseline": 0.0, "current": -2.0, "change": None, "change_pct": None}
    ]

    assert notifier.send_performance_alert(degraded) == {"file": True}
    assert "n/a (zero baseline)" in notifier.notification_history[-1]["message"]


def test_performance_alert_with_error_only_entry_is_sent(tmp_path):
    notifier = _file_notifier(tmp_path)
    degraded = [{"metric": "error", "message": "Failed to calculate metrics: bad input"}]

    assert notifier.send_performance_alert(degraded) == {"file": True}
    assert "Failed to calculate metrics: bad input" in notifier.notification_history[-1]["message"]


def test_retraining_notification_with_none_metric_is_sent(tmp_path):
    notifier = _file_notifier(tmp_path)

    result = notifier.send_retraining_notification("failed", metrics={"auc": None, "logloss": 0.41})

    assert result == {"file": True}
    message = notifier.notification_history[-1]["message"]
    assert "auc: None" in message
    assert "logloss: 0.4100" in message


def test_retraining_notification_with_zero_duration_shows_duration(tmp_path):
    notifier = _file_notifier(tmp_path)

    result = notifier.send_retraining_notification("success", training_duration=0.0)

    assert result == {"file": True}
    assert "Duration: 0.0s" in notifier.notification_history[-1]["message"]
