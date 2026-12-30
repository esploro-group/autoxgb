import numpy as np
import pytest

from autoxgb.validation.forecast_scoring import compare_forecasts, score_forecasts


def test_murphy_identity_and_intervals():
    scores = score_forecasts([0, 1, 0, 1, 1], [0, 0.25, 0.25, 0.75, 1])
    reconstructed = scores["reliability"] - scores["resolution"] + scores["uncertainty"]
    assert abs(scores["brier"] - reconstructed) < 1e-12
    assert [row["count"] for row in scores["bins"]] == [1, 2, 1, 1]
    assert scores["bins"][1]["mean_forecast"] == 0.25
    assert scores["bins"][1]["observed_rate"] == 0.5
    assert scores["bins"][1]["interval"] == pytest.approx([0.0945312, 0.9054688], abs=1e-6)


def test_clipping_only_changes_log_loss():
    scores = score_forecasts([1, 0, 1], [0, 1, 0.5], groups=["a", "a", "b"], epsilon=0.01)
    assert scores["n_clipped"] == 2
    assert scores["groups"]["a"]["log_loss"] == pytest.approx(-np.log(0.01))
    assert scores["groups"]["a"]["brier"] == 1
    assert scores["groups"]["b"]["n_clipped"] == 0
    assert np.isfinite(score_forecasts([1, 0], [0, 1])["log_loss"])


@pytest.mark.parametrize(
    "y,p",
    [
        ([], []),
        ([0], [0, 1]),
        ([1], [np.nan]),
        ([np.nan], [0]),
        ([0.5], [1]),
        ([0], [-0.1]),
        ([1], [1.1]),
        ([1], [[0.1]]),
    ],
)
def test_invalid_inputs(y, p):
    with pytest.raises(ValueError):
        score_forecasts(y, p)
    with pytest.raises(ValueError):
        compare_forecasts(y, y, p)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bins": 0},
        {"bins": 2.5},
        {"epsilon": 0},
        {"epsilon": 0.5},
        {"groups": ["a"]},
        {"groups": ["a", np.nan]},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        score_forecasts([0, 1], [0.1, 0.7], **kwargs)


def test_paired_comparison():
    rng = np.random.default_rng(42)
    a = rng.uniform(0.05, 0.95, 2000)
    y = rng.binomial(1, a)
    b = a**2 / (a**2 + (1 - a) ** 2)
    result = compare_forecasts(y, a, b)
    identical = compare_forecasts(y, a, a)
    for metric in ("brier", "log_loss"):
        lower, upper = result[metric + "_ci95"]
        assert 0 < lower < result[metric] < upper
        assert identical[metric + "_ci95"] == [0, 0]
