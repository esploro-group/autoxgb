"""Regression coverage for the AutoXGBoost command-line entry point."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from autoxgb import __version__
from autoxgb.cli.main import app

SAMPLE = Path(__file__).resolve().parents[2] / "examples" / "sample_classification.csv"
runner = CliRunner()


@pytest.fixture(autouse=True)
def cli_env(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    monkeypatch.setenv("COLUMNS", "120")


def test_version():
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0, result.output
    assert result.output.strip() == f"AutoXGBoost version: {__version__}"


def test_train_reports_missing_input(tmp_path):
    result = runner.invoke(
        app,
        ["train", str(tmp_path / "missing.csv"), "target", "--output", str(tmp_path / "output")],
    )

    assert result.exit_code == 1, result.output
    assert "Data file not found" in result.output


def test_train_lists_columns_when_target_is_missing(tmp_path):
    result = runner.invoke(
        app, ["train", str(SAMPLE), "missing_target", "--output", str(tmp_path / "output")]
    )

    assert result.exit_code == 1, result.output
    assert "Target column 'missing_target' not found" in result.output
    message = next(line for line in result.output.splitlines() if "Available columns:" in line)
    with SAMPLE.open(encoding="utf-8") as sample:
        expected = sample.readline().strip().split(",")
    assert message.partition(":")[2].strip().split(", ") == expected


def test_train_saves_model_after_one_trial(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOXGB_MODEL_SIGNING_KEY", raising=False)
    result = runner.invoke(
        app, ["train", str(SAMPLE), "target", "--n-trials", "1", "--output", str(tmp_path)]
    )

    assert result.exit_code == 0, (result.output, result.exception)
    model = tmp_path / "model.pkl"
    assert model.is_file()
    assert model.stat().st_size > 0
    assert (tmp_path / "model.pkl.sha256").is_file()

    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "test-only")
    args = ["validate", str(SAMPLE), str(model), "target", "--output", str(tmp_path)]
    rejected = runner.invoke(app, args)
    assert rejected.exit_code == 1
    assert "Missing model signature" in rejected.output
    with pytest.warns(UserWarning, match="unsigned"):
        legacy = runner.invoke(app, [*args, "--allow-unsigned"])
    assert legacy.exit_code == 0, legacy.output
