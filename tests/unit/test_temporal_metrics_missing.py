"""Tests for missing and infinite value validation in TemporalMetrics (#487)."""

import numpy as np
import pytest

from autoxgb.temporal.metrics import TemporalMetrics


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    ("metric", "arg_name", "kwargs_builder"),
    [
        (
            "mase",
            "y_true",
            lambda v: {"y_true": [1.0, v], "y_pred": [1.0, 2.0], "y_train": [1.0, 2.0, 3.0]},
        ),
        (
            "mase",
            "y_pred",
            lambda v: {"y_true": [1.0, 2.0], "y_pred": [1.0, v], "y_train": [1.0, 2.0, 3.0]},
        ),
        (
            "mase",
            "y_train",
            lambda v: {"y_true": [1.0, 2.0], "y_pred": [1.0, 2.0], "y_train": [1.0, v, 3.0]},
        ),
        (
            "rmsse",
            "y_true",
            lambda v: {"y_true": [1.0, v], "y_pred": [1.0, 2.0], "y_train": [1.0, 2.0, 3.0]},
        ),
        (
            "rmsse",
            "y_pred",
            lambda v: {"y_true": [1.0, 2.0], "y_pred": [1.0, v], "y_train": [1.0, 2.0, 3.0]},
        ),
        (
            "rmsse",
            "y_train",
            lambda v: {"y_true": [1.0, 2.0], "y_pred": [1.0, 2.0], "y_train": [1.0, v, 3.0]},
        ),
        ("smape", "y_true", lambda v: {"y_true": [1.0, v], "y_pred": [1.0, 2.0]}),
        ("smape", "y_pred", lambda v: {"y_true": [1.0, 2.0], "y_pred": [1.0, v]}),
        ("mape", "y_true", lambda v: {"y_true": [1.0, v], "y_pred": [1.0, 2.0]}),
        ("mape", "y_pred", lambda v: {"y_true": [1.0, 2.0], "y_pred": [1.0, v]}),
        ("forecast_bias", "y_true", lambda v: {"y_true": [1.0, v], "y_pred": [1.0, 2.0]}),
        ("forecast_bias", "y_pred", lambda v: {"y_true": [1.0, 2.0], "y_pred": [1.0, v]}),
        (
            "prediction_interval_coverage",
            "y_true",
            lambda v: {"y_true": [1.0, v], "lower_bound": [0.0, 0.0], "upper_bound": [2.0, 2.0]},
        ),
        (
            "prediction_interval_coverage",
            "lower_bound",
            lambda v: {"y_true": [1.0, 2.0], "lower_bound": [0.0, v], "upper_bound": [2.0, 2.0]},
        ),
        (
            "prediction_interval_coverage",
            "upper_bound",
            lambda v: {"y_true": [1.0, 2.0], "lower_bound": [0.0, 0.0], "upper_bound": [2.0, v]},
        ),
        (
            "calculate_all",
            "y_true",
            lambda v: {
                "y_true": [1.0, v],
                "y_pred": [1.0, 2.0],
                "y_train": [1.0, 2.0, 3.0],
                "lower_bound": [0.0, 0.0],
                "upper_bound": [2.0, 2.0],
            },
        ),
        (
            "calculate_all",
            "y_pred",
            lambda v: {
                "y_true": [1.0, 2.0],
                "y_pred": [1.0, v],
                "y_train": [1.0, 2.0, 3.0],
                "lower_bound": [0.0, 0.0],
                "upper_bound": [2.0, 2.0],
            },
        ),
        (
            "calculate_all",
            "y_train",
            lambda v: {
                "y_true": [1.0, 2.0],
                "y_pred": [1.0, 2.0],
                "y_train": [1.0, v, 3.0],
                "lower_bound": [0.0, 0.0],
                "upper_bound": [2.0, 2.0],
            },
        ),
        (
            "calculate_all",
            "lower_bound",
            lambda v: {
                "y_true": [1.0, 2.0],
                "y_pred": [1.0, 2.0],
                "y_train": [1.0, 2.0, 3.0],
                "lower_bound": [0.0, v],
                "upper_bound": [2.0, 2.0],
            },
        ),
        (
            "calculate_all",
            "upper_bound",
            lambda v: {
                "y_true": [1.0, 2.0],
                "y_pred": [1.0, 2.0],
                "y_train": [1.0, 2.0, 3.0],
                "lower_bound": [0.0, 0.0],
                "upper_bound": [2.0, v],
            },
        ),
    ],
)
def test_non_finite_inputs_raise_value_error(bad_value, metric, arg_name, kwargs_builder):
    metrics = TemporalMetrics()
    kwargs = kwargs_builder(bad_value)

    with pytest.raises(ValueError, match=arg_name):
        getattr(metrics, metric)(**kwargs)


def test_clean_data_scores_unchanged():
    metrics = TemporalMetrics()
    y_true = [10.0, 20.0, 30.0]
    y_pred = [12.0, 20.0, 27.0]
    y_train = [8.0, 10.0, 12.0, 14.0]

    scores = metrics.calculate_all(
        y_true,
        y_pred,
        y_train=y_train,
        lower_bound=[9.0, 18.0, 25.0],
        upper_bound=[15.0, 22.0, 29.0],
    )

    assert scores["mae"] == pytest.approx(5.0 / 3.0)
    assert scores["mase"] == pytest.approx((5.0 / 3.0) / 2.0)
    assert scores["rmsse"] == pytest.approx(np.sqrt(13.0 / 3.0) / 2.0)
    assert scores["mape"] == pytest.approx(10.0)
    assert scores["bias"] == pytest.approx(-1.0 / 3.0)
    assert scores["interval_coverage"] == pytest.approx(200.0 / 3.0)
