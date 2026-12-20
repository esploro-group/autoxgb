"""NotificationService records an alert at the timestamp it was given."""

import json
from datetime import datetime

from autoxgb.mlops.notifications import NotificationService


def _service(tmp_path):
    return NotificationService(
        enabled_channels=["file"],
        config={"file": {"log_dir": str(tmp_path)}},
        use_narrative=False,
    )


def test_a_replayed_alert_is_recorded_at_its_own_time(tmp_path):
    service = _service(tmp_path)
    when = datetime(2024, 3, 1, 9, 30)

    service.send_custom_alert("replay", "x", timestamp=when)

    assert service.notification_history[-1]["timestamp"] == when
    log_file = tmp_path / "notifications_20240301.log"
    entry = json.loads(log_file.read_text().splitlines()[-1])
    assert entry["timestamp"].startswith("2024-03-01T09:30")


def test_an_alert_without_a_timestamp_is_recorded_now(tmp_path):
    service = _service(tmp_path)
    before = datetime.now()

    service.send_custom_alert("now", "x")

    recorded = service.notification_history[-1]["timestamp"]
    assert before <= recorded <= datetime.now()
    assert (tmp_path / f"notifications_{recorded.strftime('%Y%m%d')}.log").exists()


def test_each_send_method_passes_its_timestamp_on(tmp_path):
    service = _service(tmp_path)
    when = datetime(2024, 3, 1, 9, 30)

    service.send_drift_alert(0.5, ["a"], timestamp=when)
    service.send_performance_alert(
        [{"metric": "auc", "baseline": 0.8, "current": 0.6, "change_pct": -25.0}],
        timestamp=when,
    )
    service.send_retraining_notification("success", {"auc": 0.8}, timestamp=when)

    assert [record["timestamp"] for record in service.notification_history] == [when] * 3
