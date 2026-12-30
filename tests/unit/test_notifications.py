"""Tests for NotificationService."""

import smtplib
from copy import deepcopy
from unittest.mock import MagicMock, patch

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


@pytest.mark.parametrize("status", ["succeeded", "Success", "", None])
def test_retraining_notification_rejects_unknown_status(tmp_path, status):
    notifier = _file_notifier(tmp_path)

    with pytest.raises(ValueError, match="'success' or 'failed'"):
        notifier.send_retraining_notification(status)

    assert notifier.notification_history == []


@pytest.mark.parametrize(("status", "severity"), [("success", "info"), ("failed", "error")])
def test_retraining_notification_severity_follows_status(tmp_path, status, severity):
    notifier = _file_notifier(tmp_path)

    assert notifier.send_retraining_notification(status) == {"file": True}
    assert notifier.notification_history[-1]["severity"] == severity


@pytest.mark.parametrize("failing_step", ["starttls", "login", "send_message", None])
def test_email_connection_is_closed(failing_step):
    notifier = NotificationService(
        enabled_channels=["email"],
        use_narrative=False,
        config={
            "email": {
                "smtp_host": "smtp.example.com",
                "smtp_port": 587,
                "from_addr": "a@example.com",
                "to_addrs": ["b@example.com"],
                "username": "u",
                "password": "p",
            }
        },
    )
    server = MagicMock(spec=smtplib.SMTP)
    # Exercise the real SMTP context-manager cleanup without opening a socket.
    server.__enter__.return_value = server
    smtp_exit = smtplib.SMTP.__exit__
    server.__exit__.side_effect = lambda *args: smtp_exit(server, *args)
    server.docmd.return_value = (221, b"Bye")
    server.quit.side_effect = server.close
    if failing_step:
        getattr(server, failing_step).side_effect = smtplib.SMTPException("SMTP failure")

    with patch("smtplib.SMTP", return_value=server) as smtp:
        assert notifier.send_custom_alert("Subject", "Message") == {"email": failing_step is None}

    server.close.assert_called_once_with()
    smtp.assert_called_once_with("smtp.example.com", 587, timeout=10)
    if failing_step is None:
        server.send_message.assert_called_once()


@pytest.mark.parametrize("severity", ["critical", "WARNING", ""])
def test_custom_alert_rejects_invalid_severity(tmp_path, severity):
    notifier = _file_notifier(tmp_path)

    with pytest.raises(ValueError):
        notifier.send_custom_alert("Subject", "Message", severity=severity)

    assert notifier.notification_history == []
    assert not list(tmp_path.glob("notifications_*.log"))


@pytest.mark.parametrize("severity", ["info", "warning", "error"])
def test_custom_alert_accepts_valid_severity(tmp_path, severity):
    notifier = _file_notifier(tmp_path)
    assert notifier.send_custom_alert("Subject", "Message", severity=severity) == {"file": True}
    assert notifier.notification_history[-1]["severity"] == severity


def test_custom_alert_defaults_to_info(tmp_path):
    notifier = _file_notifier(tmp_path)
    assert notifier.send_custom_alert("Subject", "Message") == {"file": True}
    assert notifier.notification_history[-1]["severity"] == "info"


def test_default_file_channel_does_not_change_callers_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {"slack": {"webhook_url": "https://example.com/hook"}}
    before = deepcopy(config)

    service = NotificationService(enabled_channels=["file"], config=config, use_narrative=False)

    assert service.send_custom_alert("subject", "message") == {"file": True}
    assert config == before
    (log,) = (tmp_path / "logs").iterdir()
    assert "subject" in log.read_text()
