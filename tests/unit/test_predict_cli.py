"""Batch scoring with ``autoxgb predict`` and keyed workspace predictions (#376)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from autoxgb import AutoXGBTrainer
from autoxgb.cli.main import app
from autoxgb.workspace import Workspace, WorkspaceError

runner = CliRunner()
IDS = ["timestamp", "symbol"]


def _frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
            # Parsed as a number and as missing when read back from a CSV.
            "symbol": [f"{i:05d}" if i % 2 else "NA" for i in range(n)],
            "a": a,
            "b": b,
            "label": np.where(a + b > 0, "up", "down"),
            "value": 2 * a - b,
        }
    )


@pytest.fixture(scope="module")
def models(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("predict-models")
    data = _frame()
    paths = {}
    for task, target in (("classification", "label"), ("regression", "value")):
        trainer = AutoXGBTrainer(task=task, n_trials=1, n_jobs=1)
        trainer.fit(data[["a", "b"]], data[target])
        paths[task] = folder / f"{task}.pkl"
        trainer.save(paths[task])
    return paths


def _new_rows(path: Path) -> pd.DataFrame:
    rows = _frame().drop(columns=["label", "value"]).tail(30).reset_index(drop=True)
    if path.suffix == ".csv":
        rows.to_csv(path, index=False)
    else:
        rows.to_parquet(path, index=False)
    return rows


def _predict(*args: object):
    return runner.invoke(app, ["predict", *map(str, args), "--json"])


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize(
    ("source", "output"),
    [("new.csv", "p.csv"), ("new.csv", "p.parquet"), ("new.parquet", "p.csv")],
)
def test_predict_writes_one_keyed_row_per_input_row(models, tmp_path, task, source, output):
    if "parquet" in source + output:
        pytest.importorskip("pyarrow")
    data, out = tmp_path / source, tmp_path / "out" / output
    rows = _new_rows(data)

    result = _predict(models[task], data, "--id-cols", "timestamp,symbol", "-o", out)

    assert result.exit_code == 0, result.output
    digest = hashlib.sha256(models[task].read_bytes()).hexdigest()
    assert json.loads(result.stdout) == {
        "rows": 30,
        "model_sha256": digest,
        "predictions_path": str(out),
    }
    if out.suffix == ".csv":
        scored = pd.read_csv(out, dtype={"symbol": str}, keep_default_na=False)
    else:
        scored = pd.read_parquet(out)
    trainer = AutoXGBTrainer.load(models[task])
    probabilities = ["probability_down", "probability_up"] if task == "classification" else []
    assert list(scored) == [*IDS, "prediction", *probabilities, "model_sha256"]
    assert scored[IDS].to_numpy().tolist() == rows[IDS].to_numpy().tolist()
    assert set(scored["model_sha256"]) == {digest}
    if task == "classification":
        assert scored["prediction"].tolist() == trainer.predict(rows).tolist()
        np.testing.assert_allclose(scored[probabilities], trainer.predict_proba(rows), rtol=1e-5)
    else:
        np.testing.assert_allclose(scored["prediction"], trainer.predict(rows), rtol=1e-5)


def test_predict_uses_the_operating_point_of_the_model(models, tmp_path):
    trainer = AutoXGBTrainer.load(models["classification"])
    trainer.validation_info["operating_point"] = {"threshold": 0.0}
    trainer.save(tmp_path / "model.pkl")
    _new_rows(tmp_path / "new.csv")

    result = _predict(tmp_path / "model.pkl", tmp_path / "new.csv", "-o", tmp_path / "p.csv")

    assert result.exit_code == 0, result.output
    assert set(pd.read_csv(tmp_path / "p.csv")["prediction"]) == {"up"}


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (["--id-cols", "timestamp,nope"], "prediction_failed"),
        (["--id-cols", "symbol,symbol"], "prediction_failed"),
        (["--id-cols", "prediction"], "prediction_failed"),
        (["-o", "p.json"], "unsupported_output_format"),
        (["-o", "new.csv"], "output_is_input"),
    ],
)
def test_predict_rejects_bad_options_without_writing(models, tmp_path, monkeypatch, args, code):
    monkeypatch.chdir(tmp_path)
    _new_rows(tmp_path / "new.csv")
    frame = pd.read_csv("new.csv").assign(prediction=1)
    frame.to_csv("new.csv", index=False)
    before = Path("new.csv").read_bytes()

    result = _predict(models["classification"], "new.csv", *args)

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["error"]["code"] == code
    assert [p.name for p in tmp_path.iterdir()] == ["new.csv"]
    assert Path("new.csv").read_bytes() == before


def test_predict_names_missing_model_inputs(models, tmp_path):
    pd.DataFrame({"a": [1.0]}).to_csv(tmp_path / "new.csv", index=False)

    result = _predict(models["regression"], tmp_path / "new.csv", "-o", tmp_path / "p.csv")

    assert result.exit_code == 1
    assert "Missing model inputs: ['b']" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.parametrize(("task", "target"), [("classification", "label"), ("regression", "value")])
def test_workspace_predict_returns_keyed_records(tmp_path, task, target):
    train = tmp_path / "train.csv"
    _frame()[["a", "b", target]].to_csv(train, index=False)
    ws = Workspace(tmp_path / "ws")
    model = ws.train(train, target, task=task, n_trials=1, n_jobs=1)["model_id"]
    new = tmp_path / "new.csv"
    rows = _new_rows(new)

    result = ws.predict(model, data_path=new, max_rows=4, id_columns=IDS)

    json.dumps(result, allow_nan=False)
    assert [[r[c] for c in IDS] for r in result["records"]] == rows[IDS].head(4).to_numpy().tolist()
    assert [r["prediction"] for r in result["records"]] == result["predictions"]
    if task == "classification":
        scores = [[r["probability_down"], r["probability_up"]] for r in result["records"]]
        assert scores == result["probabilities"]

    inline = [{"a": 0.1, "b": 0.2, "symbol": "007"}, {"a": 0.1, "b": 0.2, "symbol": None}]
    keyed = ws.predict(model, records=inline, id_columns=["symbol"])["records"]
    assert [r["symbol"] for r in keyed] == ["007", None]
    assert "records" not in ws.predict(model, data_path=new)
    with pytest.raises(WorkspaceError, match="Id columns not found"):
        ws.predict(model, data_path=new, id_columns=["nope"])
