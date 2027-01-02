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


def _strict_json(out):
    import json

    def reject_constant(constant):
        raise AssertionError(f"Not valid JSON: {constant}")

    result = json.loads(out, parse_constant=reject_constant)
    assert isinstance(result, dict)
    return result


@pytest.mark.parametrize(
    ("command", "extra", "error_code"),
    [
        ("train", ["target"], "input_not_found"),
        ("validate", ["model.pkl", "target"], "input_not_found"),
        ("forecast", ["date", "target"], "input_read_failed"),
    ],
)
def test_json_cli_error(command, extra, error_code, tmp_path):
    result = runner.invoke(app, [command, str(tmp_path / "missing.csv"), *extra, "--json"])
    assert result.exit_code == 1, result.output
    error = _strict_json(result.stdout)
    assert set(error) == {"error"}
    assert error["error"]["code"] == error_code
    assert "missing.csv" in error["error"]["message"]


def test_json_cli_usage_error_preserves_exit_code():
    result = runner.invoke(app, ["train", "--json"])
    assert result.exit_code == 2
    assert _strict_json(result.stdout)["error"]["code"] == "usage_error"
    assert "Missing argument" in result.stderr

    normal = runner.invoke(app, ["train", "--not-an-option"])
    assert normal.exit_code == 2
    assert not normal.stdout


def test_json_cli_train_validate_and_forecast(tmp_path, monkeypatch):
    import datetime

    monkeypatch.delenv("AUTOXGB_MODEL_SIGNING_KEY", raising=False)
    dataset = tmp_path / "synthetic.csv"
    dataset.write_text(
        "time,feature,aux,target,series\n"
        + "".join(
            f"{datetime.date(2025, 1, 1) + datetime.timedelta(days=i)},"
            f"{i % 11},{i % 19},{i % 2},{i // 7 + 3 * (i % 7)}\n"
            for i in range(180)
        )
    )
    train = runner.invoke(
        app,
        [
            "train",
            str(dataset),
            "target",
            "--time-column",
            "time",
            "--n-splits",
            "2",
            "--n-trials",
            "2",
            "--n-jobs",
            "1",
            "--output",
            str(tmp_path / "train"),
            "--json",
        ],
    )
    assert train.exit_code == 0, train.output
    model = _strict_json(train.stdout)
    assert "Training" in train.stderr
    assert model["task"] == "classification"
    assert model["validation"]["holdout_period"]
    assert len(model["validation"]["folds"]) == len(model["walk_forward"]["folds"]) == 2
    assert model["walk_forward_role"] == "tuning"
    assert "mean" in model["walk_forward"] and "std" in model["walk_forward"]
    assert "roc_auc" in model["metrics"]
    assert Path(model["report_path"]).is_file()

    validate = runner.invoke(
        app,
        [
            "validate",
            str(dataset),
            model["model_path"],
            "target",
            "--output",
            str(tmp_path / "validate"),
            "--json",
        ],
    )
    assert validate.exit_code == 0, validate.output
    scored = _strict_json(validate.stdout)
    assert "roc_auc" in scored["metrics"]
    for result in (model, scored):
        assert result["metrics"]["classification_threshold"] == 0.5
        assert "recall_at_2pct" in result["metrics"]
        report = Path(result["report_path"]).read_text()
        assert "Classification threshold: 0.5" in report
        assert "Top 2%: precision" in report
    assert Path(scored["report_path"]).is_file()
    assert Path(scored["predictions_path"]).is_file()

    forecast = runner.invoke(
        app,
        [
            "forecast",
            str(dataset),
            "time",
            "series",
            "--horizon",
            "3",
            "--output-dir",
            str(tmp_path / "forecast"),
            "--json",
        ],
    )
    assert forecast.exit_code == 0, forecast.output
    projected = _strict_json(forecast.stdout)
    assert projected["steps"] == 3
    assert set(projected["summary"]) == {"mean", "min", "max"}
    assert Path(projected["forecast_path"]).is_file()


def test_validate_refuses_output_that_would_overwrite_data(tmp_path, monkeypatch):
    import shutil

    monkeypatch.delenv("AUTOXGB_MODEL_SIGNING_KEY", raising=False)
    train = runner.invoke(
        app,
        ["train", str(SAMPLE), "target", "--n-trials", "1", "--output", str(tmp_path / "m")],
    )
    assert train.exit_code == 0, train.output
    model = tmp_path / "m" / "model.pkl"

    out = tmp_path / "out"
    out.mkdir()
    data = out / "predictions.csv"
    shutil.copyfile(SAMPLE, data)
    before = data.read_bytes()

    args = ["validate", str(data), str(model), "target", "--output", str(out)]
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 1, result.output
    assert _strict_json(result.stdout)["error"]["code"] == "output_is_input"
    assert data.read_bytes() == before
    assert not (out / "validation_report.txt").exists()

    plain = runner.invoke(app, args)
    assert plain.exit_code == 1, plain.output
    assert "Output would overwrite an input file" in plain.output
    assert data.read_bytes() == before


@pytest.mark.parametrize("input_name", ["validation_report.txt", "predictions.csv"])
def test_validate_refuses_output_that_would_overwrite_any_input(tmp_path, input_name):
    out = tmp_path / "out"
    out.mkdir()
    clashing = out / input_name
    clashing.write_text("keep me\n")
    # The check runs before either input is loaded, so dummy files are enough.
    if input_name == "validation_report.txt":
        data, model = clashing, tmp_path / "model.pkl"
        model.write_bytes(b"model")
    else:
        data, model = SAMPLE, clashing

    result = runner.invoke(
        app, ["validate", str(data), str(model), "target", "--output", str(out), "--json"]
    )

    assert result.exit_code == 1, result.output
    assert _strict_json(result.stdout)["error"]["code"] == "output_is_input"
    assert clashing.read_text() == "keep me\n"


def test_json_result_normalizes_nonfinite_metrics_and_keeps_warnings_off_stdout(capsys):
    import warnings

    from autoxgb.cli.main import _json_command

    @_json_command
    def emit(*, json_output: bool = False):
        assert json_output
        print("progress")
        warnings.warn("example diagnostic", RuntimeWarning, stacklevel=1)
        return {"metrics": {"not_defined": float("nan"), "unbounded": float("inf")}}

    with pytest.warns(RuntimeWarning, match="example diagnostic"):
        emit(json_output=True)
    capture = capsys.readouterr()
    assert _strict_json(capture.out) == {"metrics": {"not_defined": None, "unbounded": None}}
    assert capture.err == "progress\n"


@pytest.mark.parametrize("n_samples", [0, -1])
def test_explain_rejects_non_positive_n_samples(tmp_path, n_samples):
    model = tmp_path / "model.pkl"
    data = tmp_path / "data.csv"
    model.write_bytes(b"")
    data.write_text("x,y\n1,2\n")

    result = runner.invoke(app, ["explain", str(model), str(data), "--n-samples", str(n_samples)])
    assert result.exit_code == 2


def test_explain_rejects_unsupported_file_type(tmp_path):
    model = tmp_path / "model.pkl"
    data = tmp_path / "data.txt"
    model.write_bytes(b"")
    data.write_text("x,y\n1,2\n")

    result = runner.invoke(app, ["explain", str(model), str(data)])

    assert result.exit_code == 1, result.output
    assert "Unsupported file format: .txt" in result.output
    assert "Error loading data" not in result.output


def test_explain_reports_missing_model_columns(tmp_path, monkeypatch):
    import pandas as pd

    from autoxgb import AutoXGBTrainer

    monkeypatch.delenv("AUTOXGB_MODEL_SIGNING_KEY", raising=False)
    frame = pd.DataFrame({"income": range(60), "age": [i % 7 for i in range(60)]})
    trainer = AutoXGBTrainer(task="classification", n_trials=1, n_jobs=1)
    trainer.fit(frame, pd.Series([i % 2 for i in range(60)], name="target"))
    model = tmp_path / "model.pkl"
    trainer.save(model)
    data = tmp_path / "data.csv"
    frame.drop(columns=["age"]).to_csv(data, index=False)

    result = runner.invoke(
        app, ["explain", str(model), str(data), "--output", str(tmp_path / "explanations")]
    )

    assert result.exit_code == 1, result.output
    assert "Error preparing data: Missing model inputs: ['age']" in result.output
    assert isinstance(result.exception, SystemExit)
    assert not (tmp_path / "explanations").exists()


def test_validate_reports_missing_model_columns(tmp_path, monkeypatch):
    import pandas as pd

    from autoxgb import AutoXGBTrainer

    monkeypatch.delenv("AUTOXGB_MODEL_SIGNING_KEY", raising=False)
    frame = pd.DataFrame({"income": range(60), "age": [i % 7 for i in range(60)]})
    target = pd.Series([i % 2 for i in range(60)], name="target")
    trainer = AutoXGBTrainer(task="classification", n_trials=1, n_jobs=1)
    trainer.fit(frame, target)
    model = tmp_path / "model.pkl"
    trainer.save(model)
    data = tmp_path / "data.csv"
    frame.drop(columns=["age"]).assign(target=target).to_csv(data, index=False)
    output = tmp_path / "validation"
    args = ["validate", str(data), str(model), "target", "--output", str(output)]
    message = "Error generating predictions: Missing model inputs: ['age']"

    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert message in result.output
    assert isinstance(result.exception, SystemExit)
    assert not output.exists()

    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 1
    assert _strict_json(result.stdout) == {
        "error": {"code": "prediction_failed", "message": message}
    }
    assert not output.exists()


@pytest.mark.parametrize(
    "flag,value",
    [("--horizon", 0), ("--horizon", -1), ("--steps", 0), ("--steps", -3)],
)
def test_forecast_rejects_non_positive_horizon_and_steps(tmp_path, monkeypatch, flag, value):
    from autoxgb import AutoXGBTrainer

    def fail_if_called(*args, **kwargs):
        raise AssertionError("fit_temporal should not be called for invalid options")

    monkeypatch.setattr(AutoXGBTrainer, "fit_temporal", fail_if_called)

    data = tmp_path / "sales.csv"
    data.write_text("date,sales\n2026-01-01,10\n2026-01-02,12\n")

    result = runner.invoke(app, ["forecast", str(data), "date", "sales", flag, str(value)])
    assert result.exit_code == 2


def test_forecast_rejects_unknown_frequency(tmp_path):
    data = tmp_path / "sales.csv"
    data.write_text("date,sales\n2026-01-01,10\n2026-01-02,12\n")

    result = runner.invoke(app, ["forecast", str(data), "date", "sales", "--frequency", "monthly"])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    assert "frequency must be a pandas frequency alias" in result.output
    assert "monthly" in result.output


def test_train_accepts_uppercase_csv_suffix(tmp_path):
    dataset = tmp_path / "DATA.CSV"
    dataset.write_text("feature,target\n1,0\n2,1\n", encoding="utf-8")
    result = runner.invoke(
        app,
        ["train", str(dataset), "missing_target", "--output", str(tmp_path / "output")],
    )
    assert result.exit_code == 1, result.output
    assert "Target column 'missing_target' not found" in result.output
    assert "Unsupported file format" not in result.output


def test_forecast_accepts_uppercase_csv_suffix(tmp_path, monkeypatch):
    import datetime

    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "SALES.CSV"
    rows = "".join(
        f"{datetime.date(2025, 1, 1) + datetime.timedelta(days=i)},{i % 10}\n" for i in range(60)
    )
    dataset.write_text("date,target\n" + rows, encoding="utf-8")
    result = runner.invoke(
        app,
        ["forecast", str(dataset), "date", "target", "--horizon", "3", "--json"],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    payload = _strict_json(result.stdout)
    assert payload["steps"] == 3


def test_forecast_accepts_pq_parquet_suffix(tmp_path, monkeypatch):
    import pandas as pd

    dataset = tmp_path / "sales.pq"
    dataset.write_bytes(b"read_parquet is monkeypatched so the bytes are not parsed")
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=60, freq="D"),
            "target": [float(i % 10) for i in range(60)],
        }
    )

    def fake_read_parquet(path, *args, **kwargs):
        assert Path(path) == dataset
        return frame

    monkeypatch.setattr(pd, "read_parquet", fake_read_parquet)
    result = runner.invoke(
        app,
        [
            "forecast",
            str(dataset),
            "date",
            "target",
            "--horizon",
            "3",
            "--output-dir",
            str(tmp_path / "forecast"),
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    projected = _strict_json(result.stdout)
    assert projected["steps"] == 3
    assert Path(projected["forecast_path"]).is_file()


def test_cli_reference_lists_every_train_option():
    import typer

    reference = Path(__file__).resolve().parents[2] / "docs" / "cli-reference.md"
    text = reference.read_text(encoding="utf-8")
    start = text.index("## `autoxgb train DATA_PATH TARGET`")
    end = text.index("\n## ", start + 1)
    section = text[start:end]

    command = typer.main.get_command(app).commands["train"]
    for param in command.params:
        for opt in param.opts:
            if opt.startswith("--") and opt != "--help":
                assert (
                    opt in section
                ), f"{opt} is missing from the train section of docs/cli-reference.md"
