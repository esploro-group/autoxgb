"""Prediction interval validation should run before training."""

import numpy as np
import pytest
from scipy.stats import norm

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


def _stub_forecaster(monkeypatch, quantiles=None):
    forecaster = TemporalForecaster(quantiles=quantiles) if quantiles else TemporalForecaster()
    forecaster.is_fitted_ = True
    monkeypatch.setattr(
        forecaster,
        "predict",
        lambda **kwargs: {
            "point_forecast": np.zeros(2),
            "lower_bound": -np.ones(2),
            "upper_bound": np.ones(2),
        },
    )
    return forecaster


@pytest.mark.parametrize("quantiles", [None, [0.1, 0.9], [0.005, 0.995]])
def test_predict_proba_spread_follows_quantiles(monkeypatch, quantiles):
    forecaster = _stub_forecaster(monkeypatch, quantiles)
    np.random.seed(0)
    samples = forecaster.predict_proba(steps=2, n_samples=20000)
    q = forecaster.quantiles
    expected = 2 / (norm.ppf(q[1]) - norm.ppf(q[0]))
    np.testing.assert_allclose(samples.std(axis=0), expected, rtol=0.05)


@pytest.mark.parametrize("n_samples", [0, -1, True, 1.5])
def test_predict_proba_rejects_bad_n_samples(monkeypatch, n_samples):
    forecaster = _stub_forecaster(monkeypatch)
    with pytest.raises(ValueError, match="n_samples"):
        forecaster.predict_proba(steps=2, n_samples=n_samples)
