"""Prediction interval validation should run before training."""

import pytest

from autoxgb.temporal.forecasting import TemporalForecaster


@pytest.mark.parametrize(
    "quantiles",
    [
        [],
        [0.5],
        [0.1, 0.5, 0.9],
        [0.1, 1.5],
        [-0.1, 0.9],
        [0, 0.9],
        [0.1, 1],
        [0.9, 0.1],
        [0.5, 0.5],
        [True, 0.9],
        ["0.1", 0.9],
        [0.1, float("nan")],
        {0.1, 0.9},
        0.5,
    ],
)
def test_invalid_quantiles_raise_at_construction(quantiles):
    with pytest.raises(ValueError, match="quantiles"):
        TemporalForecaster(quantiles=quantiles)


def test_valid_quantiles_and_default():
    assert TemporalForecaster().quantiles == [0.025, 0.975]
    assert TemporalForecaster(quantiles=[0.2, 0.8]).quantiles == [0.2, 0.8]
    assert list(TemporalForecaster(quantiles=(0.1, 0.9)).quantiles) == [0.1, 0.9]
