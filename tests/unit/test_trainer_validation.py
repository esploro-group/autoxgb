"""Reject invalid training arguments before preparing data or starting Optuna."""

import numpy as np
import optuna
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer


@pytest.mark.parametrize("task", ["binary", "", None, ["regression"]])
def test_invalid_task_rejected_at_construction(task):
    with pytest.raises(ValueError, match="task"):
        AutoXGBTrainer(task=task, n_trials=1)


@pytest.mark.parametrize("n_trials", [0, -1, True, False, 1.0, "2", None])
def test_invalid_trial_count_rejected_at_construction(n_trials):
    with pytest.raises(ValueError, match="n_trials"):
        AutoXGBTrainer(n_trials=n_trials)


@pytest.mark.parametrize("time_column", [None, "date"])
@pytest.mark.parametrize("test_size", [0.0, -0.5, 1.0, 1.5, 2, True, "0.2", None, np.nan, np.inf])
def test_invalid_holdout_rejected_before_training(monkeypatch, time_column, test_size):
    def unexpected_study(*args, **kwargs):
        pytest.fail("Invalid test_size reached Optuna")

    monkeypatch.setattr(optuna, "create_study", unexpected_study)
    X = pd.DataFrame({"x": np.arange(100)})
    if time_column:
        X[time_column] = pd.date_range("2020-01-01", periods=len(X))
    y = X["x"] % 2
    trainer = AutoXGBTrainer(task="classification", n_trials=1, time_column=time_column)

    with pytest.raises(ValueError, match="test_size"):
        trainer.fit(X, y, test_size=test_size)
    assert trainer.label_encoder is None
    assert trainer.preprocessor is None


def test_numpy_scalars_preserve_time_ordered_holdout():
    X = pd.DataFrame({"time": np.arange(100), "x": np.arange(100)})
    trainer = AutoXGBTrainer(time_column="time", n_trials=np.int64(1), n_splits=2)
    trainer.fit(X, X["x"] % 2, test_size=np.float32(0.25))

    info = trainer.validation_summary()
    assert info["holdout_period"] == [75, 99]
    assert info["train_period"][1] < info["holdout_period"][0]
    for fold in info["folds"]:
        assert fold["train_end"] < fold["test_start"]


def test_forecasting_requires_temporal_fit():
    trainer = AutoXGBTrainer(task="forecasting", n_trials=1)
    with pytest.raises(ValueError, match="fit_temporal"):
        trainer.fit(pd.DataFrame({"x": [1, 2]}), pd.Series([0, 1]))
