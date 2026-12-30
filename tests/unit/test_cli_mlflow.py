"""Tests for CLI MLflow training logging."""

import sys
import traceback
from unittest.mock import MagicMock
import pandas as pd
from typer.testing import CliRunner

from autoxgb.cli.main import app

runner = CliRunner()


def test_train_mlflow_tracking_uri_requires_experiment(tmp_path):
    data = tmp_path / "data.csv"
    pd.DataFrame({"x": [1.0, 2.0], "target": [0, 1]}).to_csv(data, index=False)
    result = runner.invoke(
        app,
        [
            "train",
            str(data),
            "target",
            "--mlflow-tracking-uri",
            "http://localhost:5000",
            "--n-trials",
            "1",
        ],
    )
    assert result.exit_code != 0
    assert "--mlflow-tracking-uri requires --mlflow-experiment" in result.output


def test_train_mlflow_not_installed_error(tmp_path, monkeypatch):
    data = tmp_path / "data.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, 0, 1]}).to_csv(data, index=False)

    orig_import = __import__

    def mock_import(name, *args, **kwargs):
        if name == "mlflow":
            raise ImportError("No module named 'mlflow'")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", mock_import)
    result = runner.invoke(
        app,
        ["train", str(data), "target", "--mlflow-experiment", "exp", "--n-trials", "1"],
    )
    assert result.exit_code != 0
    assert "uv sync --extra mlflow" in result.output or "pip install mlflow-skinny" in result.output


def test_train_mlflow_not_touched_without_flag(tmp_path, monkeypatch):
    data = tmp_path / "data.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, 0, 1]}).to_csv(data, index=False)

    mock_mlflow = MagicMock()
    monkeypatch.setitem(sys.modules, "mlflow", mock_mlflow)

    result = runner.invoke(
        app,
        ["train", str(data), "target", "--n-trials", "1", "--output", str(tmp_path / "out")],
    )
    assert result.exit_code == 0
    mock_mlflow.start_run.assert_not_called()


def test_train_mlflow_logging_success(tmp_path, monkeypatch):
    data = tmp_path / "data.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, 0, 1]}).to_csv(data, index=False)

    mock_run = MagicMock()
    mock_run.__enter__.return_value = mock_run
    mock_run.__exit__.return_value = None
    mock_mlflow = MagicMock()
    mock_mlflow.start_run.return_value = mock_run
    monkeypatch.setitem(sys.modules, "mlflow", mock_mlflow)
    mock_log = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "autoxgb.integrations.mlflow",
        MagicMock(log_to_mlflow=mock_log),
    )

    result = runner.invoke(
        app,
        [
            "train",
            str(data),
            "target",
            "--mlflow-experiment",
            "my-exp",
            "--mlflow-tracking-uri",
            "http://localhost:5000",
            "--n-trials",
            "1",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    if result.exception:
        traceback.print_exception(*result.exc_info)
    assert result.exit_code == 0
    assert mock_log.called
    mock_mlflow.set_tracking_uri.assert_called_with("http://localhost:5000")
    mock_mlflow.set_experiment.assert_called_with("my-exp")
