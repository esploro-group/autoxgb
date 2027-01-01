"""Distribution monitoring depends only on the final fit and its saved scores."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from autoxgb import AutoXGBTrainer
from autoxgb.cli.main import app


def test_held_out_rows_cannot_change_the_reference(tmp_path):
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=200),
            "amount": np.arange(200.0),
            "flag": np.arange(200) % 2,
            "channel": np.tile(["online", "branch"], 100),
        }
    )
    y = rng.integers(0, 2, len(frame))

    def train(X):
        return AutoXGBTrainer(
            time_column="date", n_trials=1, n_splits=2, calibration="sigmoid", random_seed=2
        ).fit(X, y)

    original = train(frame)
    changed = frame.copy()
    changed.loc[160:, "amount"] += 10000
    changed.loc[160:, "channel"] = "unseen"
    retrained = train(changed)
    ref = original.stability_reference
    assert ref == retrained.stability_reference
    assert ref["rows"] == 160
    assert set(ref["features"]) == {"amount", "flag"}
    assert ref["features"]["amount"]["cuts"] == pytest.approx(np.arange(1, 10) * 15.9)
    assert ref["features"]["flag"]["values"] == [0, 1]
    assert json.loads(json.dumps(ref, allow_nan=False)) == ref

    path = tmp_path / "saved.pkl"
    original.save(path)
    reloaded = AutoXGBTrainer.load(path)
    assert reloaded.stability_reference == ref
    report = reloaded.monitor(frame.iloc[:160])
    assert all(v == 0 for v in report["features"].values())
    assert list(report["scores"].values()) == [0.0]
    assert "calibrated" in report["markdown"]
    assert reloaded.validation_summary()["stability_scores"] == ["calibrated P(1)"]
    assert "outcomes" in report["markdown"]
    assert reloaded.monitor(changed.iloc[160:])["features"]["amount"] > 0
    assert reloaded.stability_reference == ref
    incomplete = frame.drop(columns="channel")
    for score in (reloaded.predict, reloaded.predict_proba, reloaded.monitor):
        with pytest.raises(ValueError, match="Missing model inputs.*channel"):
            score(incomplete)
    with pytest.raises(ValueError, match="empty"):
        reloaded.monitor(frame.iloc[:0])


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_score_reference_matches_predictions(task):
    from autoxgb.mlops.drift_detector import numeric_reference

    values = np.arange(120)
    X = pd.DataFrame({"feature": values})
    y = values % 3 if task == "classification" else np.sin(values)
    trainer = AutoXGBTrainer(task=task, n_trials=1).fit(X, y, validation_data=(X.iloc[:20], y[:20]))
    scores = trainer.stability_reference["scores"]
    expected = trainer.predict_proba(X).T if task == "classification" else [trainer.predict(X)]
    assert list(scores.values()) == [numeric_reference(s) for s in expected]
    assert all(psi == 0.0 for psi in trainer.monitor(X)["scores"].values())
    trainer.stability_reference = None
    with pytest.raises(ValueError, match="retrain"):
        trainer.monitor(X)


@pytest.fixture(scope="module")
def monitor_files(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("monitor")
    X = pd.DataFrame({"signal": np.arange(100.0)})
    trainer = AutoXGBTrainer(n_trials=1).fit(X, np.arange(100) % 2)
    model, data = tmp_path / "model.pkl", tmp_path / "new.csv"
    trainer.save(model)
    X.to_csv(data, index=False)
    return model, data, trainer.monitor(X)


def test_monitor_command_uses_saved_reference(monitor_files):
    model, data, report = monitor_files
    result = CliRunner().invoke(app, ["monitor", str(model), str(data)])
    assert result.exit_code == 0, result.output
    assert result.stdout == report["markdown"]
    assert "0.10" in result.stdout and "0.25" in result.stdout
    assert "10.21314/JRMV.2020.227" in result.stdout
    assert "raw P(1)" in result.stdout


def test_monitor_command_allows_unsigned_legacy_model(monitor_files, monkeypatch):
    model, data, report = monitor_files
    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "test-only")
    args = ["monitor", str(model), str(data)]
    rejected = CliRunner().invoke(app, args)
    assert rejected.exit_code == 1
    assert "Missing model signature" in rejected.output
    with pytest.warns(UserWarning, match="unsigned"):
        legacy = CliRunner().invoke(app, [*args, "--allow-unsigned"])
    assert legacy.exit_code == 0, legacy.output
    assert legacy.stdout == report["markdown"]


def test_monitor_command_rejects_wrong_signature(monitor_files, monkeypatch):
    model, data, _ = monitor_files
    monkeypatch.setenv("AUTOXGB_MODEL_SIGNING_KEY", "test-only")
    signature = model.with_name(model.name + ".sig")
    signature.write_text("wrong")
    try:
        result = CliRunner().invoke(app, ["monitor", str(model), str(data), "--allow-unsigned"])
    finally:
        signature.unlink()
    assert result.exit_code == 1
    assert "Model signature mismatch" in result.output


def test_monitor_command_json(monitor_files):
    model, data, report = monitor_files
    result = CliRunner().invoke(app, ["monitor", str(model), str(data), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["current_rows"] == 100
    assert payload == report


def test_monitor_command_json_bad_suffix(monitor_files):
    model, data, _ = monitor_files
    bad = data.with_suffix(".txt")
    bad.touch()
    result = CliRunner().invoke(app, ["monitor", str(model), str(bad), "--json"])
    assert result.exit_code == 1, result.output
    error = json.loads(result.stdout)["error"]
    assert error["code"] == "unsupported_input_format"
    assert "CSV or Parquet" in error["message"]
