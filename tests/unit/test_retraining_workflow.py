"""Validate retraining settings before the workflow checks its triggers."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer
from autoxgb.mlops import PerformanceMonitor, RetrainingWorkflow


class _DegradedMonitor:
    def __init__(self, change_pcts):
        self.performance_history = [
            {
                "degraded_metrics": [
                    {"metric": "mae", "baseline": 0 if change is None else 1, "change_pct": change}
                    for change in change_pcts
                ]
            }
        ]

    def is_degraded(self) -> bool:
        return True


def test_default_retraining_workflow():
    workflow = RetrainingWorkflow("credit")
    assert workflow.retraining_strategy == "combined"
    assert workflow.drift_threshold == 0.3
    assert workflow.performance_threshold == 0.1
    assert workflow.schedule_days == 30
    assert workflow.min_retraining_interval_hours == 24


@pytest.mark.parametrize("strategy", ["drfit", "", None])
def test_unknown_strategy_lists_supported_options(strategy):
    with pytest.raises(ValueError, match="retraining_strategy") as exc:
        RetrainingWorkflow("credit", retraining_strategy=strategy)
    for option in ("drift", "performance", "schedule", "combined"):
        assert option in str(exc.value)


@pytest.mark.parametrize("name", ["drift_threshold", "performance_threshold"])
@pytest.mark.parametrize("value", [-0.1, np.nan, np.inf, -np.inf, True, "0.3", None])
def test_invalid_threshold(name, value):
    with pytest.raises(ValueError, match=name):
        RetrainingWorkflow("credit", **{name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("schedule_days", 0),
        ("schedule_days", -1),
        ("schedule_days", True),
        ("schedule_days", 1.5),
        ("min_retraining_interval_hours", -1),
        ("min_retraining_interval_hours", False),
        ("min_retraining_interval_hours", np.nan),
    ],
)
def test_invalid_interval(name, value):
    with pytest.raises(ValueError, match=name):
        RetrainingWorkflow("credit", **{name: value})


@pytest.mark.parametrize("strategy", ["drift", "performance", "schedule", "combined"])
def test_supported_strategies_accept_boundary_values(strategy):
    workflow = RetrainingWorkflow(
        "credit",
        retraining_strategy=strategy,
        drift_threshold=np.float32(0),
        performance_threshold=0,
        schedule_days=np.int64(1),
        min_retraining_interval_hours=0,
    )
    assert workflow.retraining_strategy == strategy


def test_zero_baseline_alerts_do_not_break_performance_trigger():
    workflow = RetrainingWorkflow("credit", retraining_strategy="performance")

    should_retrain, reason = workflow.should_retrain(
        performance_monitor=_DegradedMonitor([None, None])
    )

    assert should_retrain is True
    assert "zero baseline" in reason


def test_performance_trigger_averages_only_numeric_change_pcts():
    workflow = RetrainingWorkflow("credit", retraining_strategy="performance")

    should_retrain, reason = workflow.should_retrain(
        performance_monitor=_DegradedMonitor([None, 10.0, -20.0])
    )

    assert should_retrain is True
    assert "avg: 15.00%" in reason


@pytest.mark.parametrize(("threshold", "expected"), [(0.5, False), (0.05, True)])
def test_performance_trigger_respects_workflow_threshold(threshold, expected):
    monitor = PerformanceMonitor("classification", baseline_metrics={"accuracy": 1.0})
    y_true = np.array([0] * 50 + [1] * 50)
    y_pred = y_true.copy()
    y_pred[:6] = 1
    monitor.log_performance(y_true, y_pred)
    assert monitor.is_degraded()
    workflow = RetrainingWorkflow(
        "credit", retraining_strategy="performance", performance_threshold=threshold
    )

    should_retrain, reason = workflow.should_retrain(performance_monitor=monitor)

    assert should_retrain is expected
    if expected:
        assert "avg: 6.00%" in reason
    else:
        assert reason == "No retraining triggers met"


def test_performance_trigger_ignores_earlier_alerts():
    monitor = PerformanceMonitor("regression", baseline_metrics={"mae": 1.0})
    workflow = RetrainingWorkflow("m", retraining_strategy="performance", performance_threshold=0.1)
    y_true = np.array([1.0, 2.0])

    monitor.log_performance(y_true, y_true + 1.5)
    assert workflow.should_retrain(performance_monitor=monitor) == (
        True,
        "Performance degradation detected (avg: 50.00%)",
    )

    monitor.log_performance(y_true, y_true + 1.06)
    assert monitor.is_degraded()
    assert workflow.should_retrain(performance_monitor=monitor) == (
        False,
        "No retraining triggers met",
    )

    monitor.log_performance(y_true, y_true + 1.2)
    assert workflow.should_retrain(performance_monitor=monitor) == (
        True,
        "Performance degradation detected (avg: 20.00%)",
    )


def test_performance_trigger_reports_metric_error():
    monitor = PerformanceMonitor("regression", baseline_metrics={"mae": 1.0})
    workflow = RetrainingWorkflow("m", retraining_strategy="performance")

    metrics = monitor.log_performance(np.array([1.0, 2.0]), np.array([1.0]))
    assert "error" in metrics
    assert workflow.should_retrain(performance_monitor=monitor) == (
        True,
        f"Performance metrics could not be computed: {metrics['error']}",
    )


@pytest.mark.parametrize(
    ("changes", "expected"), [([10.0], False), ([2.0, 11.0], True), ([None, 2.0], True)]
)
def test_performance_trigger_checks_each_change_and_zero_baselines(changes, expected):
    workflow = RetrainingWorkflow(
        "credit", retraining_strategy="performance", performance_threshold=0.1
    )

    should_retrain, reason = workflow.should_retrain(performance_monitor=_DegradedMonitor(changes))

    assert should_retrain is expected
    if changes[0] is None:
        assert "zero baseline" in reason


def test_low_performance_change_does_not_hide_schedule_trigger():
    workflow = RetrainingWorkflow("credit", retraining_strategy="combined")

    should_retrain, reason = workflow.should_retrain(performance_monitor=_DegradedMonitor([6.0]))

    assert should_retrain is True
    assert reason == "Initial training required"


def _fake_fit(self, X, y, test_size=0.2):
    self.training_metrics = {"accuracy": 1.0}
    self.best_params = {}
    return self


def test_retrain_replay_uses_current_time(monkeypatch):
    monkeypatch.setattr(AutoXGBTrainer, "fit", _fake_fit)
    workflow = RetrainingWorkflow(
        "credit",
        retraining_strategy="schedule",
        schedule_days=1,
        min_retraining_interval_hours=2,
    )
    X = pd.DataFrame({"feature": [1.0, 2.0]})
    y = pd.Series([0, 1])

    first = datetime(2024, 1, 1, 9, 0)
    assert workflow.should_retrain(current_time=first)[0] is True
    workflow.retrain(X, y, n_trials=1, current_time=first)

    assert workflow.last_retraining_time == first
    assert workflow.retraining_history[-1]["timestamp"] == first

    assert workflow.should_retrain(current_time=first + timedelta(hours=1))[0] is False

    should_retrain, reason = workflow.should_retrain(current_time=first + timedelta(days=2))
    assert should_retrain is True
    assert "Scheduled retraining" in reason


def test_replay_rejects_invalid_times_before_training(monkeypatch):
    monkeypatch.setattr(AutoXGBTrainer, "fit", _fake_fit)
    workflow = RetrainingWorkflow("credit", retraining_strategy="schedule")
    X = pd.DataFrame({"feature": [1.0]})
    y = pd.Series([0])
    last = datetime.now(UTC) - timedelta(days=31)
    workflow.retrain(X, y, n_trials=1, current_time=last)

    for invalid in (last - timedelta(hours=1), last.replace(tzinfo=None)):
        with pytest.raises(ValueError, match="current_time"):
            workflow.should_retrain(current_time=invalid)
        with pytest.raises(ValueError, match="current_time"):
            workflow.retrain(X, y, n_trials=1, current_time=invalid)

    assert workflow.last_retraining_time == last
    assert len(workflow.retraining_history) == 1
    assert workflow.should_retrain()[0] is True
    assert str(last) in workflow.generate_report()
    workflow.retrain(X, y, n_trials=1)
    assert workflow.last_retraining_time.tzinfo == UTC


def test_retrain_cannot_reset_a_future_replay_to_wall_time(monkeypatch):
    monkeypatch.setattr(AutoXGBTrainer, "fit", _fake_fit)
    workflow = RetrainingWorkflow("credit")
    future = datetime.now(UTC) + timedelta(days=1)
    workflow.last_retraining_time = future

    with pytest.raises(ValueError, match="current_time"):
        workflow.retrain(pd.DataFrame({"feature": [1.0]}), pd.Series([0]), n_trials=1)

    assert workflow.last_retraining_time == future
    assert workflow.retraining_history == []
