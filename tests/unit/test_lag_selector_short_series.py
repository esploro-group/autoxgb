import numpy as np
import pytest

from autoxgb.temporal.lags import AutoLagSelector


def test_short_series_min_lags():
    selector = AutoLagSelector(min_lags=5)
    selector.fit(np.arange(10.0))

    assert selector.selected_lags_ == [1, 2, 3, 4, 5]


def test_short_series_lags_stay_within_available_history():
    selector = AutoLagSelector(min_lags=5)
    selector.fit(np.arange(3.0))

    assert selector.selected_lags_ == [1, 2]


@pytest.mark.parametrize("n", [2, 3, 5, 8, 14])
def test_short_series_never_returns_lag_of_series_length_or_more(n):
    selector = AutoLagSelector(min_lags=10, seasonal_period=4).fit(np.arange(float(n)))

    assert selector.selected_lags_
    assert max(selector.selected_lags_) < n


def test_selected_lags_are_positive_integers():
    selector = AutoLagSelector(seasonal_period=7)
    selector.fit(np.sin(np.arange(60.0)))

    assert all(int(lag) == lag and lag > 0 for lag in selector.selected_lags_)


def test_backstop_rejects_non_positive_lags():
    selector = AutoLagSelector()
    selector.selected_lags_ = [-7, 1]

    with pytest.raises(RuntimeError, match="non-positive"):
        selector._check_lags()
