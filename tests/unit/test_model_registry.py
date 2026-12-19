"""ModelRegistry.compare_models handles zero, missing and non-numeric metrics."""

import numpy as np
import pytest

from autoxgb.mlops import ModelRegistry


@pytest.mark.parametrize(
    ("metric", "metrics1", "metrics2", "diff", "pct_change"),
    [
        # A zero is a real value: the difference is defined, the percentage change is not.
        ("rmse", {"rmse": 0.0}, {"rmse": 1.0}, 1.0, None),
        ("accuracy", {"accuracy": 0.5}, {"accuracy": 0.0}, -0.5, -100.0),
        # A metric missing on one side has no difference or percentage change.
        ("auc", {"auc": 0.7}, {}, None, None),
        # The normal case.
        ("f1", {"f1": 0.8}, {"f1": 0.9}, pytest.approx(0.1), pytest.approx(12.5)),
        # Non-numeric values are reported as they are, without crashing the comparison.
        ("label", {"label": "a"}, {"label": "b"}, None, None),
        # Booleans are not numbers for comparison purposes.
        ("passed", {"passed": True}, {"passed": False}, None, None),
        # Numpy scalars from pandas or sklearn metrics are numbers.
        ("score", {"score": np.int64(3)}, {"score": np.int64(5)}, 2, pytest.approx(200 / 3)),
    ],
)
def test_compare_models(tmp_path, metric, metrics1, metrics2, diff, pct_change):
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    registry = ModelRegistry(tmp_path / "registry", "credit")
    version1 = registry.register_model(model_file, metrics=metrics1)
    version2 = registry.register_model(model_file, metrics=metrics2)

    comparison = registry.compare_models(version1, version2)["metrics_comparison"][metric]

    assert comparison["version1"] == metrics1.get(metric)
    assert comparison["version2"] == metrics2.get(metric)
    assert comparison["diff"] == diff
    assert comparison["pct_change"] == pct_change
