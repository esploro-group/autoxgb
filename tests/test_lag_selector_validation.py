import numpy as np
import pytest

from autoxgb.temporal.lags import AutoLagSelector


@pytest.mark.parametrize(
    "kwargs, argument",
    [
        ({"max_lags": 0}, "max_lags"),
        ({"min_lags": 0}, "min_lags"),
        ({"min_lags": 10, "max_lags": 3}, "min_lags"),
        ({"significance_level": 0}, "significance_level"),
        ({"significance_level": 1}, "significance_level"),
        ({"significance_level": 1.5}, "significance_level"),
        ({"seasonal_period": -7}, "seasonal_period"),
        ({"seasonal_period": 0}, "seasonal_period"),
        ({"seasonal_period": 1}, "seasonal_period"),
        ({"seasonal_period": 2.5}, "seasonal_period"),
        ({"seasonal_period": True}, "seasonal_period"),
    ],
)
def test_invalid_parameters(kwargs, argument):
    with pytest.raises(ValueError, match=argument):
        AutoLagSelector(**kwargs)


def test_short_series_min_lags():
    selector = AutoLagSelector(min_lags=5)
    selector.fit(np.arange(10.0))

    assert selector.selected_lags_ == [1, 2, 3, 4, 5]


def test_short_series_available_history():
    selector = AutoLagSelector(min_lags=5)
    selector.fit(np.arange(3.0))

    assert selector.selected_lags_ == [1, 2]


def test_positive_integer_lags():
    selector = AutoLagSelector(seasonal_period=7)
    selector.fit(np.sin(np.arange(60.0)))

    assert all(isinstance(lag, (int, np.integer)) and lag > 0 for lag in selector.selected_lags_)
