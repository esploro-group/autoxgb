"""Validate retraining settings before the workflow checks its triggers."""

import numpy as np
import pytest

from autoxgb.mlops import RetrainingWorkflow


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
