"""scikit-learn estimator compatibility."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from autoxgb.sklearn import AutoXGBClassifier, AutoXGBRegressor


def _data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = (X["a"] + 0.3 * rng.normal(size=n) > 0).astype(int)
    return X, y


def test_clone_and_params():
    clf = AutoXGBClassifier(n_trials=3, metric="roc_auc")
    c2 = clone(clf)
    assert c2.get_params()["n_trials"] == 3
    assert c2.get_params()["metric"] == "roc_auc"


def test_classifier_in_pipeline_and_cv():
    X, y = _data()
    pipe = make_pipeline(
        FunctionTransformer(lambda d: d.assign(ab=d.a * d.b)), AutoXGBClassifier(n_trials=2)
    )
    scores = cross_val_score(pipe, X, y, cv=TimeSeriesSplit(n_splits=3), scoring="roc_auc")
    assert scores.shape == (3,)
    assert np.all((scores >= 0) & (scores <= 1))


def test_classifier_numpy_input():
    X, y = _data()
    clf = AutoXGBClassifier(n_trials=2).fit(X.values, y.values)
    proba = clf.predict_proba(X.values)
    assert proba.shape == (len(X), 2)
    assert list(clf.classes_) == [0, 1]
    assert 0.0 <= clf.score(X.values, y.values) <= 1.0


def test_regressor():
    X, _ = _data()
    y = 3 * X["a"] - X["b"]
    reg = AutoXGBRegressor(n_trials=2).fit(X, y)
    assert reg.score(X, y) > 0.5
    assert reg.booster_ is not None


def test_clone_keeps_period_splits():
    X, y = _data()
    X["time"] = np.repeat(np.arange(40), 6)
    estimator = AutoXGBRegressor(time_column="time", split_by="period", gap=2, n_trials=1)
    fitted = clone(estimator).fit(X, y)
    info = fitted.trainer_.validation_summary()
    assert info["split_by"] == "period"
    assert info["train_period"] == [0, 29]
    assert info["holdout_period"] == [32, 39]


def test_clone_keeps_purged_kfold():
    X, y = _data()
    X["time"] = np.arange(len(X))
    options = {"cv": "purged_kfold", "label_horizon": 2, "embargo": 1}
    clf = clone(AutoXGBClassifier(time_column="time", n_trials=1, **options))
    assert options.items() <= clf.get_params().items()
    info = clf.fit(X, y).trainer_.validation_summary()
    assert info["strategy"] == "purged_kfold"
    # The final two labels before the holdout would overlap it.
    assert info["train_period"] == [0, 189]
    assert info["holdout_period"] == [192, 239]
    assert info["folds"][0]["embargoed_rows"] == 1


def test_clone_keeps_entity_column():
    X, y = _data()
    X["time"] = np.arange(len(X))
    X["account"] = np.where(X.time % 3, X.time, -1)
    estimator = AutoXGBClassifier(time_column="time", entity_column="account", n_trials=1)
    fitted = clone(estimator).fit(X, y)
    assert fitted.trainer_.feature_names == ["a", "b"]
    assert fitted.trainer_.validation_info["holdout_exclusions"]["excluded_rows"] == 64
    np.testing.assert_array_equal(fitted.predict(X), fitted.predict(X[["a", "b"]]))


def test_clone_keeps_tuning_controls():
    X, y = _data()
    X["time"] = np.arange(len(X))
    estimator = AutoXGBRegressor(
        time_column="time",
        n_trials=1,
        n_splits=3,
        pruning=True,
        n_jobs=1,
        device="cpu",
        optuna_jobs=2,
        early_stopping_rounds=4,
    )
    fitted = clone(estimator).fit(X, y)
    assert fitted.trainer_.validation_summary()["pruned_trials"] == 0
    assert fitted.trainer_.optuna_jobs == 2
    assert fitted.trainer_.validation_summary()["early_stopping"]["rounds"] == 4
    assert fitted.booster_.n_jobs == 1
    assert fitted.booster_.device == "cpu"


def test_calibrated_classifier_clone():
    X, y = _data()
    X["date"] = np.arange(len(y))
    clf = clone(AutoXGBClassifier(time_column="date", calibration="sigmoid", n_trials=1))
    clf.fit(X, y)
    assert clf.trainer_.calibrator_ is not None
    np.testing.assert_array_equal(clf.predict_proba(X), clf.trainer_.predict_proba(X))
    np.testing.assert_array_equal(clf.predict(X), clf.classes_[clf.predict_proba(X).argmax(axis=1)])
