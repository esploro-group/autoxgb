"""Tests for seasonal and trend strength edge cases in TimeSeriesDecomposer."""

import numpy as np
import pandas as pd
import pytest

from autoxgb.temporal.decomposition import TimeSeriesDecomposer


@pytest.mark.parametrize("method", ["STL", "classical"])
@pytest.mark.parametrize(
    "data",
    [
        np.full(48, 100.0),
        pd.Series(np.full(48, 100.0)),
    ],
)
def test_constant_series_has_zero_strength(method, data):
    decomposer = TimeSeriesDecomposer(method=method)

    assert decomposer.get_seasonal_strength(data, period=12) == 0.0
    assert decomposer.get_trend_strength(data, period=12) == 0.0


@pytest.mark.parametrize("method", ["STL", "classical"])
def test_strongly_seasonal_series_keeps_high_seasonal_strength(method):
    t = np.arange(48)
    values = 100 + 10 * np.sin(2 * np.pi * t / 12)
    decomposer = TimeSeriesDecomposer(method=method)

    assert decomposer.get_seasonal_strength(values, period=12) > 0.9


@pytest.mark.parametrize("method", ["STL", "classical"])
def test_trend_with_small_noise_keeps_high_trend_strength(method):
    rng = np.random.default_rng(0)
    t = np.arange(48)
    values = 100 + 2 * t + rng.normal(0, 0.05, size=len(t))
    decomposer = TimeSeriesDecomposer(method=method)

    assert decomposer.get_trend_strength(values, period=12) > 0.9
