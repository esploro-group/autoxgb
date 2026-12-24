"""Test metric comparisons and reporting in ModelRegistry."""

import numpy as np
import pytest

from autoxgb.mlops import ModelRegistry


@pytest.mark.parametrize(
    ("metric", "metrics1", "metrics2", "diff", "pct_change"),
    [
        ("rmse", {"rmse": 0.0}, {"rmse": 1.0}, 1.0, None),
        ("accuracy", {"accuracy": 0.5}, {"accuracy": 0.0}, -0.5, -100.0),
        ("both_zero", {"both_zero": 0}, {"both_zero": 0}, 0, None),
        ("auc", {"auc": 0.7}, {}, None, None),
        ("f1", {"f1": 0.8}, {"f1": 0.9}, pytest.approx(0.1), pytest.approx(12.5)),
        ("r2", {"r2": -0.5}, {"r2": 0.1}, pytest.approx(0.6), pytest.approx(120.0)),
        ("r2", {"r2": 0.5}, {"r2": -0.1}, pytest.approx(-0.6), pytest.approx(-120.0)),
        ("r2", {"r2": -0.5}, {"r2": -0.2}, pytest.approx(0.3), pytest.approx(60.0)),
        ("missing", {}, {"missing": 0}, None, None),
        ("label", {"label": "a"}, {"label": "b"}, None, None),
        ("passed", {"passed": True}, {"passed": False}, None, None),
        ("count", {"count": np.uint64(5)}, {"count": np.uint64(2)}, -3, -60.0),
        ("loss", {"loss": np.float32(0.5)}, {"loss": np.float32(0.25)}, -0.25, -50.0),
        ("score", {"score": np.int64(3)}, {"score": np.int64(5)}, 2, pytest.approx(200 / 3)),
    ],
)
def test_compare_models(tmp_path, metric, metrics1, metrics2, diff, pct_change):
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    registry = ModelRegistry(tmp_path / "registry", "credit")
    version1 = registry.register_model(model_file, metrics=metrics1)
    version2 = registry.register_model(model_file, metrics=metrics2)

    registry = ModelRegistry(tmp_path / "registry", "credit")
    comparison = registry.compare_models(version1, version2)["metrics_comparison"][metric]

    assert comparison["version1"] == metrics1.get(metric)
    assert comparison["version2"] == metrics2.get(metric)
    assert comparison["diff"] == diff
    assert comparison["pct_change"] == pct_change


def test_generate_report_with_mixed_metrics(tmp_path):
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    registry = ModelRegistry(tmp_path / "registry", "credit")
    registry.register_model(
        model_file, metrics={"accuracy": 0.9, "roc_auc": None, "note": "baseline"}
    )

    lines = registry.generate_report().splitlines()

    assert "- accuracy: 0.9000" in lines
    assert "- roc_auc: None" in lines
    assert "- note: baseline" in lines


def test_generate_report_distinguishes_booleans_from_integers(tmp_path):
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    registry = ModelRegistry(tmp_path / "registry", "credit")
    registry.register_model(model_file, metrics={"count": 1, "passed": True})

    lines = registry.generate_report().splitlines()

    assert "- count: 1.0000" in lines
    assert "- passed: True" in lines


@pytest.mark.parametrize(
    "model_name",
    ["", ".", "..", "../outside", "a/b", "a\\b"],
)
def test_invalid_model_name_raises_without_creating_directories(tmp_path, model_name):
    with pytest.raises(ValueError, match="model_name must be a single folder name"):
        ModelRegistry(tmp_path / "registry", model_name)

    assert list(tmp_path.iterdir()) == []


def test_valid_model_name_creates_metadata_on_register(tmp_path):
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    registry = ModelRegistry(tmp_path / "registry", "churn_model")
    registry.register_model(model_file, metrics={"accuracy": 0.92})

    assert (tmp_path / "registry" / "churn_model" / "metadata.json").exists()
