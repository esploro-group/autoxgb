"""Native model round trips must preserve predictions without invoking pickle."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from autoxgb import AutoXGBTrainer
from autoxgb.reporting.model_card import ModelCardGenerator


def _fit(task="classification", offset=0):
    x = np.arange(96)
    X = pd.DataFrame({"value": x + offset, "other": x % 31, "group": np.where(x % 2, "a", "b")})
    y = np.where(x < 48, "low", "high") if task == "classification" else x / 10
    return AutoXGBTrainer(task=task, n_trials=1, n_jobs=1).fit(X, y)


@pytest.fixture(scope="module")
def classifier():
    return _fit()


def _forbid_pickle(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected pickle call in native format")

    for name in ("dump", "dumps", "load", "loads", "Unpickler"):
        monkeypatch.setattr(pickle, name, unexpected)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_native_matches_default_pickle(tmp_path, classifier, task, monkeypatch):
    fitted = classifier if task == "classification" else _fit(task)
    probe = pd.DataFrame(
        {"other": [1, 2, 5, 9], "group": ["a", None, "unseen", "b"], "value": [1, np.nan, 77, 94]}
    )
    legacy = tmp_path / "model.pkl"
    fitted.save(legacy)
    assert pickle.loads(legacy.read_bytes())["task"] == task
    reference = AutoXGBTrainer.load(legacy)

    _forbid_pickle(monkeypatch)
    path = tmp_path / "model.ubj"
    fitted.save(path, format="native")
    restored = AutoXGBTrainer.load(path, format="native")
    assert reference.saved_format_ == "pickle"
    assert fitted.saved_format_ == restored.saved_format_ == "native"
    card = ModelCardGenerator("sample", model_format=restored.saved_format_)
    assert "**Saved format:** native" in card.generate()
    assert restored.model.n_jobs == reference.model.n_jobs
    assert restored.manifest == reference.manifest
    assert restored.feature_names == reference.feature_names
    np.testing.assert_array_equal(restored.predict(probe), reference.predict(probe))
    if task == "classification":
        np.testing.assert_array_equal(restored.classes_, reference.classes_)
        np.testing.assert_array_equal(restored.predict_proba(probe), reference.predict_proba(probe))


@pytest.mark.parametrize("change", ["edit", "swap", "missing"])
def test_native_rejects_unpaired_files(tmp_path, classifier, monkeypatch, change):
    path = tmp_path / "model.ubj"
    classifier.save(path, format="native")
    spec = tmp_path / "model.ubj.json"
    if change == "edit":
        spec.write_bytes(spec.read_bytes() + b"\n")
    elif change == "swap":
        # Substitute another valid booster and its checks, keeping the original JSON.
        original = spec.read_bytes()
        other = _fit(offset=100)
        assert other.feature_names == classifier.feature_names
        other.save(path, format="native")
        spec.write_bytes(original)
    else:
        spec.unlink()
    _forbid_pickle(monkeypatch)
    if change == "missing":
        with pytest.raises(FileNotFoundError, match="model.ubj.json"):
            AutoXGBTrainer.load(path, format="native")
    else:
        with pytest.raises(ValueError, match="do not match"):
            AutoXGBTrainer.load(path, format="native")


def test_native_checks_feature_order_even_when_companion_matches(tmp_path, classifier, monkeypatch):
    path = tmp_path / "model.ubj"
    # Simulate an exporter writing the wrong order before binding the companion.
    columns = classifier.preprocessor.numerical_cols_
    assert len(columns) == 2
    monkeypatch.setattr(classifier.preprocessor, "numerical_cols_", columns[::-1])
    classifier.save(path, format="native")
    _forbid_pickle(monkeypatch)
    with pytest.raises(ValueError, match="feature names or order"):
        AutoXGBTrainer.load(path, format="native")


@pytest.mark.parametrize("version", [2, True])
def test_native_requires_supported_integer_version(tmp_path, classifier, monkeypatch, version):
    path = tmp_path / "model.ubj"
    classifier.save(path, format="native")
    spec = tmp_path / "model.ubj.json"
    data = json.loads(spec.read_bytes())
    assert data["version"] == 1
    data["version"] = version
    spec.write_text(json.dumps(data))
    _forbid_pickle(monkeypatch)
    with pytest.raises(ValueError, match="version"):
        AutoXGBTrainer.load(path, format="native")


def test_native_checks_signing_key(tmp_path, classifier, monkeypatch):
    path = tmp_path / "model.ubj"
    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "test-only")
    classifier.save(path, format="native")
    _forbid_pickle(monkeypatch)
    AutoXGBTrainer.load(path, format="native")
    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "different-test-key")
    with pytest.raises(ValueError, match="signature"):
        AutoXGBTrainer.load(path, format="native")


def test_unknown_format_never_defaults_to_pickle(tmp_path, classifier, monkeypatch):
    path = tmp_path / "model.pkl"
    classifier.save(path)
    _forbid_pickle(monkeypatch)
    with pytest.raises(ValueError):
        AutoXGBTrainer.load(path, format="natve")
    with pytest.raises(ValueError):
        classifier.save(path, format="natve")


def test_native_refuses_unsupported_state_before_writing(tmp_path, classifier, monkeypatch):
    path = tmp_path / "model.ubj"
    temporal = AutoXGBTrainer(task="forecasting", n_trials=1)
    temporal.temporal_forecaster = object()
    monkeypatch.setattr(classifier, "calibration", "sigmoid")
    monkeypatch.setattr(classifier, "calibrator_", object())
    for trainer in (classifier, temporal):
        with pytest.raises(ValueError):
            trainer.save(path, format="native")
        assert not path.exists()


def test_native_keeps_undefined_metrics_as_json_null(tmp_path, classifier, monkeypatch):
    path = tmp_path / "model.ubj"
    monkeypatch.setitem(classifier.training_metrics, "roc_auc", np.nan)
    classifier.save(path, format="native")
    assert AutoXGBTrainer.load(path, format="native").training_metrics["roc_auc"] is None
