"""The holdout seal follows a governed model when it is scored outside its experiment (#129)."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from autoxgb.cli.main import app
from autoxgb.governance import GovernedExperiment, HoldoutSealedError
from autoxgb.workspace import Workspace

HOLDOUT_START, HOLDOUT_END = "2019-11-01", "2019-12-15"
SEALED_ROWS = 45  # 1 November to 15 December; 51 later rows belong to neither side


def _frame(n: int = 400, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    util = rng.uniform(0, 1, n)
    late = rng.poisson(0.6, n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-2 + 3 * util + 0.8 * late)))).astype(int)
    return pd.DataFrame(
        {
            "application_date": pd.date_range("2019-01-01", periods=n).strftime("%Y-%m-%d"),
            "utilization_rate": util.round(3),
            "late_payments": late,
            "region": rng.choice(["north", "south", "west"], n),
            "default": y,
        }
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> dict:
    """One governed model and one ordinary model in a template workspace."""
    folder = tmp_path_factory.mktemp("governed-scoring")
    data = _frame()
    full = folder / "credit.csv"
    data.to_csv(full, index=False)
    development = folder / "development.csv"
    data[data.application_date < HOLDOUT_START].to_csv(development, index=False)
    # Comparisons must follow the training window, so they use these two files.
    tail = folder / "from-holdout-start.csv"
    data[data.application_date >= HOLDOUT_START].to_csv(tail, index=False)
    later = folder / "after-holdout-end.csv"
    data[data.application_date > HOLDOUT_END].to_csv(later, index=False)
    tail_sealed = folder / "sealed-only.csv"
    data[data.application_date.between(HOLDOUT_START, HOLDOUT_END)].to_csv(tail_sealed, index=False)
    ws = Workspace(folder / "ws")
    exp = GovernedExperiment.start(
        full,
        "default",
        time_column="application_date",
        holdout_start=HOLDOUT_START,
        holdout_end=HOLDOUT_END,
        workspace=ws,
    )
    governed = exp.fit(n_trials=1, n_splits=2, n_jobs=1)["model_id"]
    plain = ws.train(full, "default", n_trials=1, n_splits=2, n_jobs=1)["model_id"]
    return {
        "root": ws.root,
        "experiment_id": exp.experiment_id,
        "governed": governed,
        "plain": plain,
        "full": full,
        "development": development,
        "tail": tail,
        "tail_sealed": tail_sealed,
        "later": later,
    }


@pytest.fixture
def setup(trained, tmp_path, monkeypatch):
    """A fresh copy of the workspace, so each test starts with a sealed holdout."""
    root = tmp_path / "ws"
    shutil.copytree(trained["root"], root)
    monkeypatch.setenv("AUTOXGB_HOME", str(root))
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    monkeypatch.delenv("AUTOXGB_MODEL_SIGNING_KEY", raising=False)
    ws = Workspace(root)
    exp = GovernedExperiment(trained["experiment_id"], ws)
    return {**trained, "ws": ws, "exp": exp}


def _events(exp: GovernedExperiment) -> list[str]:
    return [e["event"] for e in exp.ledger.entries()]


def test_workspace_finds_the_experiment_of_a_governed_model(setup):
    ws = setup["ws"]
    assert ws.governed_experiment(setup["governed"]).experiment_id == setup["experiment_id"]
    assert ws.governed_experiment(setup["plain"]) is None
    assert ws.governed_experiment("not-a-model") is None


def test_compare_refuses_sealed_rows_then_records_after_unseal(setup):
    ws, exp, model = setup["ws"], setup["exp"], setup["governed"]
    before = _events(exp)

    for path in (setup["tail"], setup["full"]):
        with pytest.raises(HoldoutSealedError) as refused:
            ws.compare(model, model, path, target="default")
        assert refused.value.code == "HOLDOUT_SEALED"
        assert refused.value.details["rows_in_window"] == SEALED_ROWS
        assert refused.value.details["experiment_id"] == setup["experiment_id"]
    assert _events(exp) == before
    assert not list(ws._model_dir(model).glob("comparison-*.json"))

    # Rows after the window are compared exactly as before, with nothing recorded.
    outside = ws.compare(model, model, setup["later"], target="default")
    assert outside["rows"] == 51
    assert _events(exp) == before

    exp.unseal(model, "only candidate")
    result = ws.compare(model, model, setup["tail"], target="default")
    assert result["rows"] == 96
    evaluated = exp.ledger.entries("holdout_evaluated")
    assert len(evaluated) == 1
    assert evaluated[0]["model_id"] == model
    assert evaluated[0]["source"] == "compare_models"
    assert evaluated[0]["rows"] == SEALED_ROWS and evaluated[0]["scored_rows"] == 96
    assert exp.report()["counts"]["holdout_evaluations"] == 2
    assert exp.ledger.verify() == []


def test_unlabelled_scoring_of_sealed_rows_is_allowed_and_recorded(setup):
    ws, exp, model = setup["ws"], setup["exp"], setup["governed"]
    before = len(exp.ledger.entries())

    ws.predict(model, data_path=setup["development"])
    ws.predict(model, data_path=setup["later"])
    assert len(exp.ledger.entries()) == before

    predicted = ws.predict(model, data_path=setup["full"])
    assert predicted["n_rows"] == 400
    ws.monitor(model, setup["full"])
    scored = exp.ledger.entries("holdout_scored")
    assert [e["source"] for e in scored] == ["predict", "check_stability"]
    assert all(e["sealed"] and e["rows"] == SEALED_ROWS for e in scored)
    assert scored[0]["labels_present"] is True
    assert exp.holdout.is_sealed
    assert exp.report()["holdout"]["unlabelled_scorings"] == 2
    assert exp.ledger.verify() == []


def test_models_outside_an_experiment_are_unchanged(setup):
    ws, exp, model = setup["ws"], setup["exp"], setup["plain"]
    before = _events(exp)
    assert ws.compare(model, model, setup["full"], target="default")["rows"] == 400
    assert ws.predict(model, data_path=setup["full"])["n_rows"] == 400
    ws.monitor(model, setup["full"])
    assert _events(exp) == before


def test_cli_applies_the_seal_to_workspace_models(setup, tmp_path):
    runner = CliRunner()
    exp, model = setup["exp"], setup["governed"]
    pkl = str(setup["ws"].models_dir / model / "model.pkl")
    full, development = str(setup["full"]), str(setup["development"])

    def validate(path: str, model_path: str):
        out = str(tmp_path / "validate")
        return runner.invoke(
            app, ["validate", path, model_path, "default", "--output", out, "--json"]
        )

    refused = validate(full, pkl)
    assert refused.exit_code == 1
    assert json.loads(refused.stdout)["error"]["code"] == "HOLDOUT_SEALED"
    tail = str(setup["tail"])
    compared = runner.invoke(app, ["compare", model, model, tail, "--target", "default", "--json"])
    assert compared.exit_code == 1
    assert json.loads(compared.stdout)["error"]["code"] == "HOLDOUT_SEALED"
    by_file = runner.invoke(app, ["compare", pkl, pkl, tail, "--target", "default", "--json"])
    assert json.loads(by_file.stdout)["error"]["code"] == "HOLDOUT_SEALED"
    assert not exp.ledger.entries("holdout_evaluated")

    assert validate(development, pkl).exit_code == 0
    plain = str(setup["ws"].models_dir / setup["plain"] / "model.pkl")
    assert validate(full, plain).exit_code == 0
    assert not exp.ledger.entries("holdout_evaluated")

    monitored = runner.invoke(app, ["monitor", pkl, full])
    assert monitored.exit_code == 0, monitored.output
    assert [e["source"] for e in exp.ledger.entries("holdout_scored")] == ["monitor"]

    exp.unseal(model, "only candidate")
    allowed = validate(full, pkl)
    assert allowed.exit_code == 0, allowed.output
    evaluated = exp.ledger.entries("holdout_evaluated")
    assert [e["source"] for e in evaluated] == ["validate"]
    assert exp.ledger.verify() == []


def test_benchmark_refuses_sealed_training_rows(setup):
    ws, exp, model = setup["ws"], setup["exp"], setup["governed"]
    before = _events(exp)

    # The evaluation rows follow the sealed window, and the benchmark rows
    # precede them, so the ordinary comparison time checks alone would pass.
    with pytest.raises(HoldoutSealedError) as refused:
        ws.compare(
            model, model, setup["later"], target="default", benchmark_train=setup["tail_sealed"]
        )
    assert refused.value.details["rows_in_window"] == SEALED_ROWS
    assert _events(exp) == before
    assert not list(ws._model_dir(model).glob("comparison-*.json"))


@pytest.mark.parametrize("by_file", [False, True])
def test_cli_benchmark_refuses_sealed_training_rows(setup, by_file):
    ws, exp, model = setup["ws"], setup["exp"], setup["governed"]
    name = str(ws.models_dir / model / "model.pkl") if by_file else model
    before = _events(exp)
    result = CliRunner().invoke(
        app,
        [
            "compare",
            name,
            name,
            str(setup["later"]),
            "--target",
            "default",
            "--benchmark-train",
            str(setup["tail_sealed"]),
            "--json",
        ],
    )
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["error"]["code"] == "HOLDOUT_SEALED"
    assert _events(exp) == before


def test_benchmark_allows_development_rows_and_records_unsealed_access(setup):
    ws, exp, model = setup["ws"], setup["exp"], setup["governed"]
    before = _events(exp)
    result = ws.compare(
        model, model, setup["later"], target="default", benchmark_train=setup["development"]
    )
    assert "Logistic" in result["models"]
    assert _events(exp) == before

    exp.unseal(model, "only candidate")
    result = ws.compare(
        model, model, setup["later"], target="default", benchmark_train=setup["tail_sealed"]
    )
    assert "Logistic" in result["models"]
    [entry] = exp.ledger.entries("holdout_evaluated")
    assert entry["source"] == "compare_models_benchmark_train"
    assert entry["rows"] == entry["scored_rows"] == SEALED_ROWS
    assert exp.ledger.verify() == []
