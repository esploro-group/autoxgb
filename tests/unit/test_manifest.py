"""Training provenance belongs to the fitted model, even after it is saved again."""

import json
import logging
import pickle
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

import autoxgb
from autoxgb import AutoXGBTrainer
from autoxgb.training.manifest import _fingerprint, training_manifest


@pytest.fixture
def fitted():
    X = pd.DataFrame({"signal": np.arange(80), "feature": np.arange(80) % 3})
    y = np.where(X["feature"] == 0, "no", "yes")
    return AutoXGBTrainer(n_trials=1, random_seed=17).fit(X, y)


def test_manifest_round_trip(fitted, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    fitted.save(path)
    manifest = fitted.manifest
    assert manifest["versions"]["autoxgb"] == autoxgb.__version__
    assert set(manifest["versions"]) == {
        "python",
        "autoxgb",
        "xgboost",
        "sklearn",
        "pandas",
        "numpy",
    }
    assert manifest["random_seed"] == 17
    assert datetime.fromisoformat(manifest["trained_at"]).utcoffset() == timedelta(0)
    assert manifest["platform"]
    assert len(bytes.fromhex(manifest["data_sha256"])) == 32
    assert json.loads(json.dumps(manifest)) == manifest
    monkeypatch.setattr(autoxgb, "__version__", "99.0.0")
    AutoXGBTrainer.load(path).save(path)
    assert AutoXGBTrainer.load(path).manifest == manifest


@pytest.mark.parametrize("package", ["autoxgb", "xgboost"])
def test_version_warning(fitted, tmp_path, caplog, package):
    path = tmp_path / "model.pkl"
    versions = fitted.manifest["versions"]
    major, minor, *_ = versions[package].split(".")
    versions[package] = f"{major}.{minor}.999"
    fitted.save(path)
    with caplog.at_level(logging.WARNING):
        AutoXGBTrainer.load(path)
        assert package not in caplog.text
        versions[package] = f"{major}.{int(minor) + 1}.0"
        fitted.save(path)
        AutoXGBTrainer.load(path)
        assert package in caplog.text and versions[package] in caplog.text


def test_legacy_model(fitted, tmp_path, caplog, monkeypatch):
    monkeypatch.delenv("AUTOXGB_MODEL_SIGNING_KEY", raising=False)
    current = tmp_path / "current.pkl"
    fitted.save(current)
    state = pickle.loads(current.read_bytes())
    path = tmp_path / "old.pkl"
    del state["manifest"]
    path.write_bytes(pickle.dumps(state))
    with pytest.warns(UserWarning, match="SHA-256"):
        loaded = AutoXGBTrainer.load(path)
    assert loaded.manifest is None
    X = pd.DataFrame({"signal": [2, 3], "feature": [2, 0]})
    np.testing.assert_array_equal(loaded.predict(X), fitted.predict(X))
    assert "Predictions may differ" not in caplog.text


def test_fingerprint_covers_ordered_schema_but_not_index():
    frame = pd.DataFrame({"one": [1, 2], "two": [3, 4]})
    digest = _fingerprint(frame)
    assert _fingerprint(frame.set_axis([5, 6])) == digest
    assert _fingerprint(frame.rename(columns={"one": "other"})) != digest
    assert _fingerprint(frame.astype("float64")) != digest
    assert _fingerprint(frame.iloc[::-1]) != digest


def test_git_is_optional(monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert training_manifest(pd.DataFrame({"x": [1]}), 0, None)["git_commit"] is None


def test_fingerprint_uses_training_rows_and_original_labels():
    X = pd.DataFrame({"time": np.arange(80)[::-1], "signal": np.arange(80) % 3})
    y = np.where(X["signal"] == 0, "no", "yes")

    def digest(frame, labels):
        trainer = AutoXGBTrainer(time_column="time", n_splits=2, n_trials=1)
        manifest = trainer.fit(frame, labels).manifest
        assert manifest["n_rows"] == 64
        assert manifest["time_range"] == [0, 63]
        return manifest["data_sha256"]

    original = digest(X, y)
    # The first input row sorts into the holdout.
    X.loc[0, "signal"] = 100
    assert digest(X, y) == original
    assert digest(X, np.where(y == "no", "a", "b")) != original
    X.loc[79, "signal"] = 100
    assert digest(X, y) != original
