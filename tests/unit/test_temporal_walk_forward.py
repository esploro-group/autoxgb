"""fit_temporal walk-forward validation: folds run, no look-ahead."""

import numpy as np
import pandas as pd

from autoxgb import AutoXGBTrainer


def _series(n=120):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    values = 100 + 0.1 * np.arange(n) + 10 * np.sin(2 * np.pi * np.arange(n) / 7)
    return pd.DataFrame({"date": dates, "sales": values})


def test_fit_temporal_runs_walk_forward_folds():
    trainer = AutoXGBTrainer(task="forecasting", n_estimators=10)
    trainer.fit_temporal(
        data=_series(),
        timestamp_col="date",
        target_col="sales",
        horizon=7,
        frequency="D",
        initial_train_size=70,
    )

    wf = trainer.walk_forward_results
    assert wf is not None
    assert wf["n_splits"] == len(wf["folds"]) >= 1
    for fold in wf["folds"]:
        for key in ("mae", "rmse", "smape", "mase"):
            assert np.isfinite(fold[key])
        # No fold trains on rows at or after its test window.
        assert fold["train_end"] < fold["test_start"]
        assert fold["test_end"] - fold["test_start"] + 1 == fold["test_rows"] == 7
    assert set(wf["mean"]) == {"mae", "rmse", "smape", "mase"}
    assert set(wf["std"]) == {"mae", "rmse", "smape", "mase"}
    assert trainer.training_metrics == wf["mean"]


def test_fit_temporal_scores_most_recent_folds():
    trainer = AutoXGBTrainer(task="forecasting", n_estimators=10)
    trainer.fit_temporal(
        data=_series(),
        timestamp_col="date",
        target_col="sales",
        horizon=7,
        frequency="D",
        initial_train_size=70,
    )

    wf = trainer.walk_forward_results
    assert wf["n_splits"] == len(wf["folds"]) == 5
    assert wf["folds"][-1]["test_end"] == 119


def test_fit_temporal_without_walk_forward_skips_folds():
    trainer = AutoXGBTrainer(task="forecasting", n_estimators=10)
    trainer.fit_temporal(
        data=_series(),
        timestamp_col="date",
        target_col="sales",
        horizon=7,
        frequency="D",
        use_walk_forward=False,
    )

    assert trainer.walk_forward_results is None
    assert trainer.training_metrics == {}
    assert len(trainer.predict_temporal(steps=7)) == 7
