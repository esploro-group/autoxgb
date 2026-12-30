"""Regression tests for seasonal and trend strength on flat time series."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.decomposition import TimeSeriesDecomposer


@pytest.mark.parametrize("method", ["STL", "classical"])
@pytest.mark.parametrize("as_series", [False, True])
def test_flat_series_has_zero_strength(method, as_series):
    data = np.full(48, 100.0)
    if as_series:
        data = pd.Series(data)
    d = TimeSeriesDecomposer(method=method)
    assert d.get_seasonal_strength(data, period=12) == 0.0
    assert d.get_trend_strength(data, period=12) == 0.0


@pytest.mark.parametrize("method", ["STL", "classical"])
@pytest.mark.parametrize("amplitude", [1.0, 1e-7])
def test_real_signals_keep_high_strength(method, amplitude):
    t = np.arange(120)
    d = TimeSeriesDecomposer(method=method)
    seasonal = amplitude * np.sin(2 * np.pi * t / 12)
    trend = amplitude * (0.1 * t + np.random.default_rng(42).normal(0, 0.01, len(t)))
    assert d.get_seasonal_strength(seasonal, period=12) > 0.9
    assert d.get_trend_strength(trend, period=12) > 0.9
