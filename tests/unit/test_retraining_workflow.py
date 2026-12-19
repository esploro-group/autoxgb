"""Validate retraining settings before the workflow checks its triggers."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer
from autoxgb.mlops import RetrainingWorkflow


class _DegradedMonitor:
    def __init__(self, change_pcts):
        self.alerts = pd.DataFrame({"change_pct": change_pcts})

    def is_degraded(self) -> bool:
        return True

    def get_degradation_alerts(self):
        return self.alerts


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
    workflow.retrain(X, y, current_time=first)

    assert workflow.last_retraining_time == first
    assert workflow.retraining_history[-1]["timestamp"] == first

    assert workflow.should_retrain(current_time=first + timedelta(hours=1))[0] is False

    should_retrain, reason = workflow.should_retrain(current_time=first + timedelta(days=2))
    assert should_retrain is True
    assert "Scheduled retraining" in reason


def test_should_retrain_rejects_time_before_last_retraining(monkeypatch):
    monkeypatch.setattr(AutoXGBTrainer, "fit", _fake_fit)
    workflow = RetrainingWorkflow("credit", retraining_strategy="schedule")
    X = pd.DataFrame({"feature": [1.0]})
    y = pd.Series([0])

    last = datetime(2024, 6, 1, 12, 0)
    workflow.retrain(X, y, current_time=last)

    with pytest.raises(ValueError, match="current_time"):
        workflow.should_retrain(current_time=last - timedelta(hours=1))
