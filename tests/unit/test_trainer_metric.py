"""Metric selection in AutoXGBTrainer: r2_score works, unknown names fail."""

import math

import numpy as np
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer


def _regression_data():
    rng = np.random.default_rng(0)
    n = 120
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = 2 * X["a"] - X["b"] + rng.normal(scale=0.1, size=n)
    return X, y


def test_regression_r2_score_gives_finite_trial_scores():
    X, y = _regression_data()
    seen = []
    trainer = AutoXGBTrainer(task="regression", n_trials=2, metric="r2_score")
    trainer.fit(X, y, progress_callback=seen.append)

    assert seen and all(math.isfinite(p["best_value"]) for p in seen)
    assert trainer.training_metrics is not None
    assert "r2_score" in trainer.training_metrics
    assert trainer.training_metrics["r2_score"] == trainer.training_metrics["r2"]


def test_unknown_classification_metric_raises_before_training():
    rng = np.random.default_rng(1)
    n = 60
    X = pd.DataFrame({"a": rng.normal(size=n)})
    y = pd.Series((X["a"] > 0).astype(int))
    trainer = AutoXGBTrainer(task="classification", n_trials=1, metric="auc")

    with pytest.raises(ValueError, match="Valid metrics are:.*roc_auc"):
        trainer.fit(X, y)
    assert trainer.model is None


def test_unknown_regression_metric_raises_before_training():
    X, y = _regression_data()
    trainer = AutoXGBTrainer(task="regression", n_trials=1, metric="accuracy")

    with pytest.raises(ValueError, match="Valid metrics are:.*r2_score"):
        trainer.fit(X, y)
    assert trainer.model is None
