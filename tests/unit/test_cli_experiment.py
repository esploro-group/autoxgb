"""The ``autoxgb experiment`` commands: JSON on stdout, exit codes and the full flow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from autoxgb.cli import experiment as cli
from autoxgb.cli.main import app
from autoxgb.governance import GovernedExperiment, HoldoutSealedError
from tests.unit.test_governance import credit_frame

LEAKAGE, HOLDOUT, FIT_FAILED = 3, 4, 5


@pytest.fixture
def data(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("AUTOXGB_HOME", str(tmp_path / "ws"))
    monkeypatch.setenv("AUTOXGB_PROGRESS_BAR", "0")
    path = tmp_path / "credit.csv"
    credit_frame().drop(columns=["loan_id", "closed_date"]).to_csv(path, index=False)
    return path


def _run(*args: object, code: int = 0) -> dict:
    """Invoke with ``--json`` and require exactly one strict JSON object on stdout."""
    result = CliRunner().invoke(app, ["experiment", *map(str, args), "--json"])
    assert result.exit_code == code, result.output
    assert len(result.stdout.splitlines()) == 1

    def reject(value: str) -> None:
        raise AssertionError(f"not strict JSON: {value}")

    payload = json.loads(result.stdout, parse_constant=reject)
    assert payload["ok"] is (code == 0)
    return payload


def _start(data: Path, *extra: str) -> str:
    window = ["--time-column", "application_date", "--holdout-start", "2019-12-01"]
    return _run("start", data, "default", *window, *extra)["experiment_id"]


def test_experiment_flow_end_to_end(data: Path):
    exp = _start(data, "--availability", "income=P1M", "--name", "loans")

    leaks = {"chargeoff_amount", "income"}
    report = _run("check-leakage", exp, code=LEAKAGE)
    assert set(report["columns_to_drop"]) == leaks
    assert _run("check-leakage", exp, "--drop", "chargeoff_amount", "--drop", "income")["ok"]

    blocked = _run("fit", exp, "--n-trials", 1, code=LEAKAGE)["error"]
    assert blocked["code"] == "LEAKAGE_DETECTED"
    assert set(blocked["details"]["columns_to_drop"]) == leaks

    options = ["--n-trials", 1, "--n-splits", 2, "--gap", "2D", "--metric", "roc_auc"]
    fit = _run(
        "fit", exp, *options, "--drop", "chargeoff_amount", "--acknowledge", "income=past = known"
    )
    model = fit["model_id"]
    assert "income" in fit["features"] and "chargeoff_amount" not in fit["features"]
    (entry,) = GovernedExperiment(exp).ledger.entries("fit")
    assert entry["acknowledged"] == {"income": "past = known"}
    assert (entry["params"]["gap"], entry["params"]["metric"]) == ("2D", "roc_auc")

    unsealed = _run("unseal", exp, model, "--reason", "only candidate")
    assert 0 <= unsealed["metrics"]["roc_auc"] <= 1
    again = _run("unseal", exp, model, "--reason", "second look", code=HOLDOUT)
    assert again["error"]["code"] == "HOLDOUT_ALREADY_UNSEALED"

    card = _run("card", exp, model, "--intended-use", "Review", "--limitation", "Synthetic data")
    assert Path(card["path"]).read_text(encoding="utf-8") == card["markdown"]
    assert "Synthetic data" in card["markdown"] and "## Governance" in card["markdown"]

    summary = _run("report", exp)
    assert summary["counts"]["fits"] == 1 and summary["counts"]["fit_attempts"] == 2
    assert summary["holdout"]["unseal_reason"] == "only candidate"
    (listed,) = _run("list")["experiments"]
    assert (listed["experiment_id"], listed["name"]) == (exp, "loans")
    assert listed["holdout_state"] == "unsealed"


def test_json_matches_the_python_api(data: Path):
    exp = _start(data)
    assert _run("report", exp) == GovernedExperiment(exp).report()


def test_group_metrics_reach_the_card_only_after_the_unseal(data: Path):
    exp = _start(data)
    options = ["--n-trials", 1, "--n-splits", 2, "--drop", "chargeoff_amount"]
    groups = ["--evaluation-only", "region", "--min-group-size", 5]
    model = _run("fit", exp, *options, *groups)["model_id"]
    assert "## Bias Analysis" not in _run("card", exp, model)["markdown"]
    _run("unseal", exp, model, "--reason", "only candidate")
    assert "## Bias Analysis" in _run("card", exp, model)["markdown"]


def test_a_failed_fit_has_its_own_exit_code_and_is_counted(data: Path):
    exp = _start(data)
    error = _run("fit", exp, "--drop", "chargeoff_amount", "--metric", "nope", code=FIT_FAILED)[
        "error"
    ]
    assert error["code"] == "FIT_FAILED" and "nope" in error["message"]
    assert _run("report", exp)["counts"]["fit_attempts"] == 1


def test_a_sealed_holdout_has_the_holdout_exit_code(data: Path, monkeypatch):
    exp = _start(data)

    def refuse(self):
        raise HoldoutSealedError("still sealed", next_actions=["Unseal it once"])

    monkeypatch.setattr(GovernedExperiment, "report", refuse)
    error = _run("report", exp, code=HOLDOUT)["error"]
    assert error == {
        "code": "HOLDOUT_SEALED",
        "message": "still sealed",
        "details": {},
        "next_actions": ["Unseal it once"],
    }


@pytest.mark.parametrize(
    "args, error_code",
    [
        (["report", "exp-missing"], "UNKNOWN_EXPERIMENT"),
        (["start", "DATA", "nope"], "COLUMN_NOT_FOUND"),
        (["start", "missing.csv", "default"], "DATA_NOT_FOUND"),
        (["start", "DATA", "default", "--time-column", "application_date"], "HOLDOUT_REQUIRED"),
        (["start", "DATA", "default", "--availability", "income"], "INVALID_ARGUMENT"),
        (["start", "DATA", "default", "--availability", "=P1M"], "INVALID_ARGUMENT"),
        (["fit", "EXP", "--acknowledge", "a=x", "--acknowledge", "a=y"], "INVALID_ARGUMENT"),
    ],
)
def test_other_refusals_exit_1(data: Path, args: list[str], error_code: str):
    names = {"DATA": str(data)}
    if "EXP" in args:
        names["EXP"] = _start(data)
    assert _run(*[names.get(a, a) for a in args], code=1)["error"]["code"] == error_code


def test_unexpected_errors_are_json_too(data: Path, monkeypatch):
    def broken(self):
        print("noise on stdout")
        raise RuntimeError("disk full")

    exp = _start(data)
    monkeypatch.setattr(GovernedExperiment, "report", broken)
    error = _run("report", exp, code=1)["error"]
    assert (error["code"], error["message"]) == ("COMMAND_FAILED", "RuntimeError: disk full")


@pytest.mark.parametrize("args", [["fit"], ["unseal", "exp", "model"], ["report", "x", "--nope"]])
def test_usage_errors_exit_2(args: list[str]):
    assert _run(*args, code=2)["error"]["code"] == "usage_error"


def test_text_output_without_json(data: Path):
    def text(*args: object, code: int = 0):
        result = CliRunner().invoke(app, ["experiment", *map(str, args)])
        assert result.exit_code == code, result.output
        return result

    assert text("list").stdout == "No experiments\n"
    started = text(
        "start", data, "default", "--time-column", "application_date",
        "--holdout-start", "2019-12-01",
    ).stdout  # fmt: skip
    assert "334 development rows, 66 sealed" in started
    exp = started.partition(":")[0]
    assert "[target_proxy]" in text("check-leakage", exp, code=LEAKAGE).stdout

    refused = text("fit", exp, code=LEAKAGE)
    assert refused.stdout == ""
    assert "LEAKAGE_DETECTED" in refused.stderr and "drop_columns" in refused.stderr

    fitted = text("fit", exp, "--n-trials", 1, "--n-splits", 2, "--drop", "chargeoff_amount")
    model = next(iter(GovernedExperiment(exp).ledger.entries("fit")))["model_id"]
    assert f"fit 1: {model}, development roc_auc" in fitted.stdout
    assert "still sealed" in text("report", exp).stdout
    assert "out-of-time roc_auc" in text("unseal", exp, model, "--reason", "only one").stdout
    assert f"holdout: unsealed for {model}" in text("report", exp).stdout
    assert f"{model}.md" in text("card", exp, model).stdout
    assert "1 fits, holdout unsealed" in text("list").stdout


def test_exit_codes_are_documented():
    reference = Path(__file__).resolve().parents[2] / "docs" / "cli-reference.md"
    text = reference.read_text(encoding="utf-8")
    for error_code, exit_code in cli._EXIT_CODES.items():
        row = next(line for line in text.splitlines() if f"`{error_code}`" in line)
        assert row.startswith(f"| {exit_code} |")
