"""Early stopping uses only the history available inside each tuning fold."""

import numpy as np
import optuna
import pandas as pd
import pytest
from xgboost import XGBRegressor

from autoxgb import AutoXGBTrainer
from autoxgb.preprocessing.encoder import AutoEncoder
from autoxgb.reporting.model_card import ModelCardGenerator


def _data(n=200):
    rng = np.random.default_rng(96)
    x = rng.normal(size=n)
    X = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=n), "x": x})
    return X, pd.Series(x + rng.normal(size=n))


def _card(info):
    card = ModelCardGenerator(model_name="test")
    card.add_training_details(n_samples=200, validation_info=info)
    return card.generate()


def test_inner_periods_reuse_neither_future_rows_nor_the_outer_encoder(monkeypatch):
    # Unequal group sizes: 20% of timestamps differs from 20% of rows.
    days = np.repeat(np.arange(100), 1 + np.arange(100) % 4)
    X, y = _data(len(days))
    X["time"] = days
    X["account"] = np.arange(len(X))
    X.loc[0, "account"] = X.loc[days == 21, "account"].iloc[-1]
    fits, encoders = [], {}
    fit, encode = XGBRegressor.fit, AutoEncoder.fit

    def record_encoder(encoder, frame, target):
        encoders[tuple(frame.index)] = encoder
        return encode(encoder, frame, target)

    def record_model(model, frame, target, **kwargs):
        evaluation = kwargs.get("eval_set")
        fits.append((frame.index.to_numpy(), evaluation[0][0].index if evaluation else None))
        return fit(model, frame, target, **kwargs)

    monkeypatch.setattr(AutoEncoder, "fit", record_encoder)
    monkeypatch.setattr(XGBRegressor, "fit", record_model)
    trainer = AutoXGBTrainer(
        task="regression",
        time_column="time",
        split_by="period",
        gap=2,
        entity_column="account",
        n_trials=1,
        n_splits=3,
        early_stopping_rounds=3,
    ).fit(X, y)
    info = trainer.validation_summary()
    assert len(fits) == 10  # three selector/refit pairs, three reports and one final fit
    for index, fold in enumerate(info["folds"]):
        inner, valid = fits[2 * index]
        outer, evaluation = fits[2 * index + 1]
        assert evaluation is None
        assert encoders[tuple(inner)] is not encoders[tuple(outer)]
        assert set(inner) | set(valid) <= set(outer)
        assert not set(X.account.iloc[inner]) & set(X.account.iloc[valid])
        assert days[inner].max() + 2 < days[valid].min()
        assert days[valid].max() == days[outer].max() < fold["test_start"]
        assert days[outer].max() < info["holdout_period"][0]
        n = len(np.unique(days[outer]))
        assert len(np.unique(days[valid])) == round(n * 0.2)
        np.testing.assert_array_equal(valid, outer[days[outer] >= days[valid].min()])
        np.testing.assert_array_equal(fits[6 + index][0], outer)
        assert fold["n_estimators"] == fold["best_iteration"] + 1
    assert 0 not in fits[0][0] and 0 in fits[1][0]
    assert days[fits[-1][0]].max() == 77
    assert fits[-1][1] is None


def test_only_winning_folds_select_trees_with_pruning(monkeypatch, tmp_path):
    X, y = _data()
    counts = iter([8, 8, 10, 10, 12, 2, 2, 2])
    refits = []
    fit = XGBRegressor.fit

    def record(model, frame, target, **kwargs):
        result = fit(model, frame, target, **kwargs)
        if kwargs.get("eval_set"):
            assert model.early_stopping_rounds == 3
            # Fix the selector outcome independently of the XGBoost version.
            model.get_booster().set_attr(best_iteration=str(next(counts) - 1))
        else:
            assert model.early_stopping_rounds is None
            refits.append(model.n_estimators)
        return result

    decisions = []

    def prune_second(pruner, study, trial):
        decisions.append((trial.number, trial.last_step))
        return trial.number == 1

    monkeypatch.setattr(XGBRegressor, "fit", record)
    monkeypatch.setattr(optuna.pruners.MedianPruner, "prune", prune_second)
    trainer = AutoXGBTrainer(
        time_column="time", n_splits=5, n_trials=2, early_stopping_rounds=3, pruning=True
    ).fit(X, y)
    assert decisions == [(0, 3), (0, 4), (1, 3)]
    winning = [8, 8, 10, 10, 12]
    assert refits == winning + [2, 2, 2] + winning + [10]
    assert trainer.best_params["n_estimators"] == trainer.model.n_estimators == 10
    path = tmp_path / "model.pkl"
    trainer.save(path)
    loaded = AutoXGBTrainer.load(path)
    info = loaded.validation_summary()
    assert loaded.early_stopping_rounds == 3
    assert info["pruned_trials"] == 1
    assert [f["best_iteration"] for f in info["folds"]] == [7, 7, 9, 9, 11]
    assert "median of 8, 8, 10, 10, 12 = 10" in _card(info)


def test_inner_duration_gap_has_strict_cutoff(monkeypatch):
    X, y = _data()
    pairs = []
    fit = XGBRegressor.fit

    def record(model, frame, target, **kwargs):
        if kwargs.get("eval_set"):
            valid = kwargs["eval_set"][0][0]
            pairs.append((X.time.loc[frame.index].max(), X.time.loc[valid.index].min()))
        return fit(model, frame, target, **kwargs)

    monkeypatch.setattr(XGBRegressor, "fit", record)
    AutoXGBTrainer(
        time_column="time", n_trials=1, n_splits=3, gap="2D", early_stopping_rounds=2
    ).fit(X, y)
    assert len(pairs) == 3
    assert all(last + pd.Timedelta("2D") < first for last, first in pairs)


def test_single_class_validation_falls_back_without_affecting_median():
    X, _ = _data()
    y = pd.Series(np.arange(len(X)) % 2)
    y.iloc[32:40] = 0  # first fold's inner validation slice
    trainer = AutoXGBTrainer(
        time_column="time", n_trials=1, n_splits=3, early_stopping_rounds=2
    ).fit(X, y)
    info = trainer.validation_summary()
    first, *others = info["folds"]
    assert first["best_iteration"] is None
    assert "class" in first["early_stopping_fallback"]
    assert first["n_estimators"] == info["early_stopping"]["cap"]
    valid = [f["best_iteration"] + 1 for f in others]
    assert trainer.best_params["n_estimators"] == int(np.median(valid) + 0.5)
    assert first["early_stopping_fallback"] in _card(info)


def test_no_usable_inner_window_retains_cap():
    X, y = _data(8)
    trainer = AutoXGBTrainer(
        task="regression", time_column="time", n_trials=1, n_splits=2, early_stopping_rounds=2
    ).fit(X, y)
    info = trainer.validation_summary()
    assert all(f["early_stopping_fallback"] for f in info["folds"])
    assert trainer.best_params["n_estimators"] == info["early_stopping"]["cap"]
    assert "no valid inner splits" in _card(info)


@pytest.mark.parametrize(
    "options",
    [{}, {"time_column": "time", "cv": "purged_kfold"}, {"time_column": "time", "n_splits": 1}],
)
def test_requires_walk_forward_folds(options):
    X, y = _data()
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        AutoXGBTrainer(n_trials=1, early_stopping_rounds=3, **options).fit(X, y)


@pytest.mark.parametrize("patience", [0, -1, 0.5, True])
def test_patience_must_be_a_positive_integer(patience):
    X, y = _data()
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        AutoXGBTrainer(time_column="time", n_trials=1, early_stopping_rounds=patience).fit(X, y)
