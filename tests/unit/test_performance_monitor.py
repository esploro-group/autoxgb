"""Unit tests for PerformanceMonitor."""

import numpy as np
import pytest

from autoxgb.mlops.performance_monitor import PerformanceMonitor


def _monitor(baseline_metrics):
    return PerformanceMonitor("regression", baseline_metrics=baseline_metrics)


def test_zero_baseline_does_not_divide_by_zero_and_flags_worse_values():
    monitor = _monitor({"mae": 0.0, "r2": 0.0})

    degraded = monitor._check_degradation({"mae": 1.0, "r2": -0.5})
    by_metric = {entry["metric"]: entry for entry in degraded}

    assert set(by_metric) == {"mae", "r2"}
    assert by_metric["mae"]["change"] is None
    assert by_metric["mae"]["change_pct"] is None
    assert by_metric["r2"]["change_pct"] is None


def test_zero_baseline_does_not_flag_equal_or_better_values():
    monitor = _monitor({"mae": 0.0, "r2": 0.0})

    assert monitor._check_degradation({"mae": 0.0, "r2": 0.5}) == []


def test_log_performance_with_zero_baseline_logs_the_batch():
    monitor = _monitor({"mae": 0.0})

    metrics = monitor.log_performance(
        np.array([1.0, 2.0, 3.0]),
        np.array([2.0, 3.0, 4.0]),
    )

    assert metrics["mae"] == 1.0
    assert monitor.performance_history[-1]["is_degraded"] is True
    assert "n/a (zero baseline)" in monitor.generate_report()


def test_negative_r2_baseline_that_gets_worse_is_degraded():
    monitor = _monitor({"r2": -0.2})

    degraded = monitor._check_degradation({"r2": -0.5})

    assert len(degraded) == 1
    assert degraded[0]["metric"] == "r2"
    assert degraded[0]["change"] == pytest.approx(1.5)
    assert degraded[0]["change_pct"] == pytest.approx(150.0)


def test_negative_r2_baseline_that_gets_better_is_not_degraded():
    monitor = _monitor({"r2": -0.5})

    assert monitor._check_degradation({"r2": -0.2}) == []


def test_lower_is_better_metric_rising_is_degraded():
    monitor = _monitor({"mae": 1.0})

    degraded = monitor._check_degradation({"mae": 1.1})

    assert len(degraded) == 1
    assert degraded[0]["change_pct"] == pytest.approx(10.0)


def test_higher_is_better_metric_falling_is_degraded():
    monitor = _monitor({"accuracy": 0.9})

    degraded = monitor._check_degradation({"accuracy": 0.8})

    assert len(degraded) == 1
    assert degraded[0]["change_pct"] == pytest.approx(100 * (0.1 / 0.9))


def test_metrics_moving_in_the_better_direction_are_not_degraded():
    monitor = _monitor({"mae": 1.0, "accuracy": 0.9})

    assert monitor._check_degradation({"mae": 0.9, "accuracy": 0.95}) == []


def test_non_numeric_and_missing_metrics_are_skipped():
    monitor = _monitor({"accuracy": 0.9, "mae": 1.0})

    degraded = monitor._check_degradation({"accuracy": "error", "mae": 1.2})

    assert [entry["metric"] for entry in degraded] == ["mae"]

    degraded_nan = monitor._check_degradation({"accuracy": np.nan, "mae": 1.2})
    assert len(degraded_nan) == 1
    assert degraded_nan[0]["metric"] == "mae"
    assert degraded_nan[0]["change"] == pytest.approx(0.2)
    assert degraded_nan[0]["change_pct"] == pytest.approx(20.0)


@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "mape"])
def test_error_trend_is_negative_for_rising_errors(metric):
    monitor = PerformanceMonitor(task_type="regression")
    monitor.performance_history = [{"metrics": {metric: value}} for value in (1, 3, 5)]

    assert monitor.calculate_trend(metric, window=3) == pytest.approx(-2)


def test_rising_accuracy_uses_only_the_requested_window():
    monitor = PerformanceMonitor(task_type="classification")
    monitor.performance_history = [{"metrics": {"accuracy": value}} for value in (None, 0.7, 0.8)]

    assert monitor.calculate_trend("accuracy", window=2) == pytest.approx(0.1)


@pytest.mark.parametrize("window", [-1, 0, 1, 2.5, "5", True])
def test_trend_rejects_short_window_even_without_history(window):
    monitor = PerformanceMonitor(task_type="regression")

    with pytest.raises(ValueError, match="window"):
        monitor.calculate_trend("rmse", window=window)


@pytest.mark.parametrize("value", [None, True, "invalid", "0.5", np.nan, np.inf, -np.inf])
def test_trend_requires_finite_numeric_values(value):
    monitor = PerformanceMonitor(task_type="regression")
    monitor.performance_history = [{"metrics": {"rmse": 2.0}}, {"metrics": {"rmse": value}}]

    assert monitor.calculate_trend("rmse", window=2) is None


def test_trend_with_missing_metric_or_insufficient_history():
    monitor = PerformanceMonitor(task_type="regression")
    monitor.performance_history = [{"metrics": {"rmse": 2.0}}, {"metrics": {}}]

    assert monitor.calculate_trend("rmse", window=2) is None
    assert monitor.calculate_trend("rmse", window=3) is None


def test_metric_failure_marks_the_batch_degraded_without_a_baseline():
    monitor = PerformanceMonitor("regression")

    metrics = monitor.log_performance(
        np.array([1.0, 2.0, 3.0]),
        np.array([1.0, 2.0]),
    )

    assert "error" in metrics
    assert monitor.is_degraded() is True
    alerts = monitor.get_degradation_alerts()
    assert alerts.iloc[0]["metric"] == "error"
    assert metrics["error"] in alerts.iloc[0]["message"]
    assert metrics["error"] in monitor.generate_report()


def test_good_batch_without_a_baseline_is_not_degraded():
    monitor = PerformanceMonitor("regression")

    monitor.log_performance(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))

    assert monitor.is_degraded() is False
    assert monitor.get_degradation_alerts().empty


def test_exact_list_predictions_are_not_degraded():
    monitor = PerformanceMonitor("regression")

    metrics = monitor.log_performance([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])

    assert "error" not in metrics
    assert metrics["mape"] == 0.0
    assert monitor.is_degraded() is False


def test_list_input_with_a_zero_actual_skips_mape():
    monitor = PerformanceMonitor("regression")

    metrics = monitor.log_performance([0.0, 2.0], [1.0, 2.0])

    assert "error" not in metrics
    assert "mape" not in metrics


@pytest.mark.parametrize("task_type", ["Classification", "classifier", "binary", ""])
def test_unknown_task_type_rejected_at_construction(task_type):
    with pytest.raises(ValueError, match="task_type") as excinfo:
        PerformanceMonitor(task_type)

    message = str(excinfo.value)
    assert repr(task_type) in message
    assert "classification" in message and "regression" in message


@pytest.mark.parametrize("threshold", [-0.1, np.nan, np.inf, -np.inf])
def test_invalid_degradation_threshold_rejected_at_construction(threshold):
    with pytest.raises(ValueError, match="degradation_threshold") as excinfo:
        PerformanceMonitor("regression", degradation_threshold=threshold)

    assert str(threshold) in str(excinfo.value)


def test_valid_task_types_construct_and_log_as_before():
    classifier = PerformanceMonitor("classification", baseline_metrics={"accuracy": 0.9})
    metrics = classifier.log_performance(np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0]))
    assert metrics["accuracy"] == 1.0
    assert classifier.performance_history[-1]["is_degraded"] is False

    regressor = PerformanceMonitor("regression", degradation_threshold=0.0)
    metrics = regressor.log_performance(
        np.array([1.0, 2.0, 3.0]),
        np.array([2.0, 3.0, 4.0]),
    )
    assert metrics["mae"] == 1.0
    assert regressor.degradation_threshold == 0.0


@pytest.mark.parametrize("two_columns", [False, True])
def test_binary_probabilities_record_roc_auc_and_log_loss(two_columns):
    monitor = PerformanceMonitor("classification")
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    positive = np.array([0.1, 0.2, 0.8, 0.9])
    proba = np.column_stack([1 - positive, positive]) if two_columns else positive

    metrics = monitor.log_performance(y_true, y_pred, y_pred_proba=proba)

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["log_loss"] == pytest.approx(-np.mean(np.log([0.9, 0.8, 0.8, 0.9])))


def test_classification_without_probabilities_skips_probability_metrics():
    monitor = PerformanceMonitor("classification")

    metrics = monitor.log_performance(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]))

    assert "roc_auc" not in metrics
    assert "log_loss" not in metrics


def test_worse_ranking_and_log_loss_are_degraded():
    monitor = PerformanceMonitor(
        "classification", baseline_metrics={"roc_auc": 0.9, "log_loss": 0.2}
    )

    monitor.log_performance(
        np.array([0, 0, 1, 1]),
        np.array([0, 0, 1, 1]),
        y_pred_proba=np.array([0.9, 0.8, 0.2, 0.1]),
    )

    alerts = monitor.get_degradation_alerts()
    assert set(alerts["metric"]) == {"roc_auc", "log_loss"}
    assert (alerts["change_pct"] > 0).all()


def test_single_class_batch_records_accuracy_without_probability_metrics():
    monitor = PerformanceMonitor("classification")

    metrics = monitor.log_performance(
        np.array([0, 0, 0]),
        np.array([0, 0, 0]),
        y_pred_proba=np.array([0.1, 0.2, 0.3]),
    )

    assert metrics["accuracy"] == 1.0
    assert "error" not in metrics
    assert "roc_auc" not in metrics


def test_multiclass_probabilities_use_weighted_ovr_auc():
    monitor = PerformanceMonitor("classification")
    proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.1, 0.7, 0.2],
        ]
    )

    metrics = monitor.log_performance(
        np.array([0, 1, 2, 2]),
        np.array([0, 1, 2, 1]),
        y_pred_proba=proba,
    )

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["log_loss"] == pytest.approx(-np.mean(np.log([0.8, 0.8, 0.8, 0.2])))


@pytest.mark.parametrize("lookback_periods", [0, -1, True, 1.5, "1"])
def test_is_degraded_rejects_invalid_lookback_periods(lookback_periods):
    monitor = _monitor({"rmse": 1.0})
    monitor.log_performance(np.array([0.0, 1, 2]), np.array([0.0, 1, 2]))

    with pytest.raises(ValueError, match="lookback_periods"):
        monitor.is_degraded(lookback_periods)


def test_is_degraded_lookback_counts_only_recent_periods():
    monitor = _monitor({"rmse": 1.0})
    monitor.log_performance(np.array([0.0, 0, 0]), np.array([5.0, 5, 5]))
    monitor.log_performance(np.array([0.0, 1, 2]), np.array([0.0, 1, 2]))

    assert monitor.is_degraded(1) is False
    assert monitor.is_degraded(2) is True


def test_report_formats_missing_and_numeric_baselines():
    monitor = _monitor({"mae": None, "rmse": 1.0})
    monitor.log_performance([1.0, 2.0], [1.0, 2.0])

    report = monitor.generate_report()

    assert "- **mae:** None" in report
    assert "- **rmse:** 1.0000" in report


def test_r2_score_baseline_is_checked_for_regression():
    # The trainer/CLI name the metric "r2_score"; a baseline keyed that way
    # must be compared, not silently skipped (issue #619).
    monitor = _monitor({"r2_score": 0.9})
    y_true = np.arange(20, dtype=float)
    y_pred = y_true + np.tile([3.0, -3.0], 10)  # R² well below 0.9

    metrics = monitor.log_performance(y_true, y_pred)

    assert metrics["r2_score"] == metrics["r2"] < 0.9
    assert monitor.is_degraded() is True
    degraded = monitor.performance_history[-1]["degraded_metrics"]
    assert [entry["metric"] for entry in degraded] == ["r2_score"]


def test_calculate_trend_is_zero_for_constant_metric():
    monitor = PerformanceMonitor("regression", baseline_metrics={"mae": 1.0})
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = y_true + 0.5
    for _ in range(5):
        monitor.log_performance(y_true, y_pred)

    assert monitor.calculate_trend("mae") == 0.0


def test_report_marks_flat_trend_as_stable():
    monitor = PerformanceMonitor("regression", baseline_metrics={"mae": 1.0})
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = y_true + 0.5
    for _ in range(5):
        monitor.log_performance(y_true, y_pred)

    report = monitor.generate_report()

    assert "- **mae:** ➡️ Stable (slope: 0.000000)" in report


def test_report_no_baseline_with_enough_periods_says_so():
    monitor = PerformanceMonitor("regression")
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    for _ in range(5):
        monitor.log_performance(y_true, y_true + 0.5)

    report = monitor.generate_report()

    assert "need at least 5 periods" not in report
    assert "No baseline metrics set, so no trends are shown" in report


def test_report_baseline_without_computable_trend_is_not_empty():
    monitor = PerformanceMonitor("classification", baseline_metrics={"roc_auc": 0.9})
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1])
    for _ in range(5):
        monitor.log_performance(y_true, y_pred)

    report = monitor.generate_report()

    trends = report.split("## Performance Trends")[1].strip()
    assert trends
    assert "No trend could be computed for the baseline metrics" in report


def test_report_few_periods_with_baseline_still_asks_for_more():
    monitor = PerformanceMonitor("regression", baseline_metrics={"mae": 1.0})
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    for _ in range(3):
        monitor.log_performance(y_true, y_true + 0.5)

    assert "need at least 5 periods" in monitor.generate_report()
