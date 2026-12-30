"""Inventory exports use only the saved fit and aggregate workspace reports."""

import json
from pathlib import Path

import jsonschema
import pytest
from typer.testing import CliRunner

from autoxgb.cli.main import app
from autoxgb.reporting.inventory import INVENTORY_SCHEMA, build_inventory
from autoxgb.workspace import Workspace
from tests.unit import test_compare

comparison = test_compare.comparison
SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "inventory.schema.json"


def test_inventory_trained_model_and_cli(comparison, monkeypatch):
    ws, model, _, _ = comparison
    meta = ws.get_model(model)
    monkeypatch.setenv("AUTOXGB_HOME", str(ws.root))
    record = ws.inventory(model)
    assert json.loads(SCHEMA.read_text()) == INVENTORY_SCHEMA
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["model_id"] == model
    assert record["training_window"] == meta["manifest"]["time_range"]
    assert record["source_sha256"] == meta["manifest"]["data_sha256"]
    assert record["training_rows"] == meta["manifest"]["n_rows"]
    assert record["features"] == ["value"]
    assert record["validation"]["metrics"] == meta["metrics"]
    assert record["validation"]["tuning"]["mean"] == meta["walk_forward"]["mean"]
    # the inventory keeps the Brier score and bands; ece and mce stay in the report
    raw = meta["validation"]["calibration"]["raw"]
    assert record["calibration"]["raw"] == {key: raw[key] for key in ("brier_score", "bands")}
    assert record["version_history"][0]["xgboost"] == meta["manifest"]["versions"]["xgboost"]
    assert record["monitoring"] is record["challenger_comparisons"] is None
    assert set(record["unavailable"]) == {
        "monitoring",
        "challenger_comparisons",
        "validation.intervals",
    }
    assert record["missing"] == record["requires_institution_input"]
    assert set(record["missing"]) == {
        "intended_use",
        "accountable_owner",
        "approver",
        "risk_tier",
        "autonomy",
        "human_involvement",
    }
    assert all(record[k] is None for k in record["missing"])
    cli = CliRunner().invoke(app, ["inventory", model, "--json"])
    assert cli.exit_code == 0, cli.output
    assert json.loads(cli.stdout) == record
    assert str(ws.root) not in cli.stdout


def test_inventory_monitoring_and_comparison(comparison):
    ws, challenger, champion, holdout = comparison
    psi = ws.monitor(champion, holdout)
    result = ws.compare(champion, challenger, holdout, target="outcome")
    path = ws.models_dir / champion / f"comparison-{challenger}.json"
    saved = json.loads(path.read_text())
    saved["credentials"] = "secret"
    saved["difference"]["notes"] = "secret"
    path.write_text(json.dumps(saved))
    record = Workspace(ws.root).inventory(champion)
    assert "secret" not in json.dumps(record)
    jsonschema.validate(record, INVENTORY_SCHEMA)
    monitoring = record["monitoring"]
    assert monitoring["feature_psi"] == psi["features"]
    assert monitoring["score_psi"] == list(psi["scores"].values())
    peak = max(*psi["features"].values(), *psi["scores"].values())
    band = sum(peak >= t for t in psi["thresholds"])
    assert monitoring["drift_status"] == ("low", "moderate", "high")[band]
    (paired,) = record["challenger_comparisons"]
    assert paired["challenger"] == challenger
    assert paired["difference"] == result["difference"]
    assert paired["models"]["Champion"]["auc"] == result["models"]["Champion"]["auc"]
    assert record["unavailable"] == ["validation.intervals"]
    assert "markdown" not in json.dumps(record)


def test_inventory_legacy_metadata_excludes_private_values(tmp_path):
    ws = Workspace(tmp_path)
    folder = ws.models_dir / "old"
    folder.mkdir()
    meta = {
        "model_id": "old",
        "created_at": "2026-01-01",
        "task": "regression",
        "input_columns": ["amount", "/private/path", "postgres://user:secret@host"],
        "name": "secret",
        "data_path": "/private/training.csv",
        "shap_importance": [{"error": "secret"}],
        "validation": {
            "strategy": "random_holdout",
            "description": "secret",
            "train_period": ["/private/start", "/private/end"],
        },
        "metrics": {"mae": 0.5},
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    record = ws.inventory("old")
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["features"] == ["amount", None, None]
    assert "private" not in json.dumps(record)
    assert "secret" not in json.dumps(record)
    for key in ("training_window", "source_sha256", "training_rows", "calibration"):
        assert record[key] is None and key in record["unavailable"]


def _metadata():
    return {
        "model_id": "example",
        "created_at": "2026-01-01",
        "task": "classification",
        "input_columns": ["amount"],
    }


def test_inventory_filters_metrics_and_tuning():
    clean = {"roc_auc": 0.75, "true_positives": 0, "r2": None}
    stored = {
        **clean,
        "not plain": 1,
        "file/path": 2,
        "1invalid": 3,
        "clientSecret": 4,
        "access_TOKEN": None,
        "Password": 5,
        "credentials": 6,
        "API_Key": 7,
        "api-key": 8,
        "text": "private",
        "nested": {"note": "private"},
        "items": ["private"],
        "flag": True,
        "invalid": float("nan"),
    }
    meta = _metadata()
    meta["metrics"] = stored
    meta["walk_forward"] = {"n_splits": 3, "mean": stored, "std": stored}
    record = build_inventory(meta, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["validation"]["metrics"] == clean
    assert record["validation"]["tuning"] == {"n_splits": 3, "mean": clean, "std": clean}
    meta["walk_forward"]["n_splits"] = "private"
    record = build_inventory(meta, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["validation"]["tuning"] is None


def test_inventory_filters_feature_names_and_psi():
    safe = ["amount", "Rate (%)", "loan-to-value", "average_balance_last_12_months"]
    safe.extend(["author_id", "session_count"])
    unsafe = [
        "access_key",
        "ACCESS-KEY",
        "passwd",
        "db_pwd",
        "auth",
        "bearer",
        "session",
        "session_id",
        "sessionId",
        "sessionid",
        "dbPasswd",
        "dbpasswd",
        "authKey",
        "authkey",
        "clientAuthHeader",
        "sk_live_" + "a1" * 10,
        "sk_test_" + "b2" * 10,
        "pk_live_" + "c3" * 10,
        "Cookie",
        "AKIA" + "A1" * 8,
        "ASIA" + "B2" * 8,
        "clientSecret",
        "auth_TOKEN",
        "password",
        "Credentials",
        "ApiKey",
        "api_KEY",
        "api-key",
        "PRIVATE_key",
        "0123456789abcdef" * 2,
        "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4",
        "abcxyz123" * 4,
    ]
    meta = _metadata()
    meta["input_columns"] = safe + unsafe
    monitoring = {
        "development_rows": 10,
        "current_rows": 8,
        "scores": [0.01],
        "features": dict.fromkeys(safe + unsafe, 0.05),
        "thresholds": [0.1, 0.2],
    }
    record = build_inventory(meta, monitoring, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["features"] == safe + [None] * len(unsafe)
    assert record["monitoring"]["feature_psi"] == dict.fromkeys(safe, 0.05)


@pytest.mark.parametrize("bad", ["/private/path", {"private": 1}, True, -1, 1.5, "auth_token"])
def test_inventory_rejects_invalid_metadata(bad):
    meta = {
        **_metadata(),
        "task": bad,
        "autoxgb_version": bad,
        "validation": {"strategy": bad},
        "manifest": {
            "data_sha256": bad,
            "n_rows": bad,
            "versions": {"xgboost": bad},
            "git_commit": bad,
        },
    }
    record = build_inventory(meta, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["task"] is record["validation"]["strategy"] is None
    assert record["source_sha256"] is record["training_rows"] is None
    history = record["version_history"][0]
    assert history["autoxgb"] is history["xgboost"] is history["git_commit"] is None


def test_inventory_validates_history_and_digest():
    meta = _metadata()
    meta["autoxgb_version"] = "1.2.3rc1"
    meta["manifest"] = {
        "versions": {"xgboost": "3.1.0"},
        "git_commit": "abcdef1",
        "data_sha256": "A" * 64,
        "n_rows": 0,
    }
    record = build_inventory(meta, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["source_sha256"] is None
    assert record["training_rows"] == 0
    assert record["version_history"] == [
        {
            "model_id": "example",
            "created_at": "2026-01-01",
            "autoxgb": "1.2.3rc1",
            "xgboost": "3.1.0",
            "git_commit": "abcdef1",
        }
    ]
    meta.update(model_id="/private/model", created_at={"private": 1}, manifest=["private"])
    record = build_inventory(meta, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["model_id"] is None
    assert "private" not in json.dumps(record)


def test_inventory_sanitises_calibration():
    meta = _metadata()
    meta["validation"] = {
        "calibration": {
            "method": "auth_token",
            "rows": float("inf"),
            "raw": {
                "brier_score": {"private": 1},
                "bands": [
                    {"count": True, "expected": float("nan"), "observed": "/private/path"},
                    {"count": 2, "expected": 0.3, "observed": 0.5, "extra": "private"},
                ],
            },
            "calibrated": {"bands": [["private"]]},
        }
    }
    record = build_inventory(meta, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["calibration"] == {
        "method": None,
        "rows": None,
        "raw": {
            "brier_score": None,
            "bands": [
                {"count": None, "expected": None, "observed": None},
                {"count": 2, "expected": 0.3, "observed": 0.5},
            ],
        },
        "calibrated": None,
    }
    assert "private" not in json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("count", [-1, 1.5, True])
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_inventory_checks_calibration_ranges(count, value):
    report = {
        "brier_score": value,
        "bands": [
            {"count": count, "expected": value, "observed": value},
            {"count": 0, "expected": 0, "observed": 1},
        ],
    }
    calibration = {"rows": count, "raw": report, "calibrated": report}
    record = build_inventory({"validation": {"calibration": calibration}}, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["calibration"]["rows"] is None
    for key in ("raw", "calibrated"):
        assert record["calibration"][key] == {
            "brier_score": None,
            "bands": [
                {"count": None, "expected": None, "observed": None},
                {"count": 0, "expected": 0, "observed": 1},
            ],
        }


def test_inventory_accepts_up_to_100_score_psi_values():
    report = {
        "development_rows": 500,
        "current_rows": 400,
        "scores": [0.01] * 100,
        "features": {},
        "thresholds": [0.1, 0.25],
    }
    record = build_inventory(_metadata(), report, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["monitoring"]["score_psi"] == report["scores"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"development_rows": -1},
        {"current_rows": True},
        {"current_rows": 1.5},
        {"scores": [float("inf")]},
        {"scores": [0.01] * 101},
        {"scores": [{"private": 1}]},
        {"features": {"amount": float("nan")}},
        {"features": {"amount": "/private/path"}},
        {"thresholds": [0.1]},
        {"thresholds": [0.1, 0.2, 0.3]},
        {"thresholds": [False, 0.2]},
        {"thresholds": [0.1, float("inf")]},
        {"scores": [], "features": {}},
    ],
)
def test_inventory_rejects_invalid_monitoring(invalid):
    report = {
        "development_rows": 10,
        "current_rows": 8,
        "scores": [0.01],
        "features": {"amount": 0.05},
        "thresholds": [0.1, 0.2],
        **invalid,
    }
    record = build_inventory(_metadata(), report, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["monitoring"] is None
    assert "monitoring" in record["unavailable"]


@pytest.mark.parametrize(
    "bounds",
    [
        [1],
        [1, 2, 3],
        "12",
        [False, 1],
        [1, float("inf")],
        [float("nan"), 1],
        [2, 1],
        [1, "2026-01-01"],
        ["2026-01-01", 2],
        ["2026-01-02", "2026-01-01"],
        ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00+02:00"],
        ["2026-01-01T00:00:00Z", "2026-01-02"],
        ["2026-01-01T00:00:00.123456789Z", "2026-01-01T00:00:00.123456788Z"],
        ["2026-02-30", "2026-03-01"],
        ["2026-01-01", "1" * 32],
        ["2026-01-01T25:00:00", "2026-01-02"],
    ],
)
def test_inventory_rejects_invalid_periods(bounds):
    meta = _metadata()
    meta["manifest"] = {"time_range": bounds}
    meta["validation"] = {"holdout_period": bounds}
    record = build_inventory(meta, None, [])
    assert record["training_window"] is record["validation"]["holdout_period"] is None
    jsonschema.validate(record, INVENTORY_SCHEMA)


def test_inventory_preserves_valid_periods():
    meta = _metadata()
    dates = ["2026-01-01T00:00:00.123456789Z", "2026-01-02 01:00:00+01:00"]
    meta["validation"] = {"train_period": [-1, 2.5], "holdout_period": dates}
    record = build_inventory(meta, None, [])
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["training_window"] == [-1, 2.5]
    assert record["validation"]["holdout_period"] == dates


def test_inventory_allows_equal_endpoints_and_nulls_reversed_intervals():
    dates = ["2026-01-01T01:00:00+01:00", "2026-01-01T00:00:00Z"]
    meta = {"validation": {"train_period": [0, 0], "holdout_period": dates}}
    reversed_bounds = {"auc_ci95": [0.2, 0.1], "brier_ci95": [0, -0.1]}
    equal_bounds = {"auc_ci95": [0, 0], "brier_ci95": [-0.1, -0.1]}
    reports = [{"difference": bounds} for bounds in (reversed_bounds, equal_bounds)]
    record = build_inventory(meta, None, reports)
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["training_window"] == [0, 0]
    assert record["validation"]["holdout_period"] == dates
    invalid, valid = record["challenger_comparisons"]
    for key, bounds in equal_bounds.items():
        assert invalid["difference"][key] is None
        assert valid["difference"][key] == bounds


def test_inventory_sanitises_challenger_and_comparison_values():
    report = {
        "rows": "private",
        "models": {
            "Champion": {"auc": "private", "brier": 0.2},
            "Challenger": {"auc": 0.8, "brier": {"note": "private"}},
            "Logistic": {"auc": False, "brier": float("inf")},
        },
        "difference": {
            "method": "private",
            "auc": ["private"],
            "brier": -0.1,
            "auc_ci95": [0, "private"],
            "brier_ci95": [-0.2, 0],
            "draws": 1000,
            "block_periods": True,
            "valid_auc_draws": "private",
        },
    }
    ids = ["api_KEY", "/private/path", "deadbeef" * 4, "AbCdEfGhIjKlMnOpQrStUvWx"]
    comparisons = [{**report, "challenger": name} for name in ids]
    record = build_inventory(_metadata(), None, comparisons)
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert "private" not in json.dumps(record, allow_nan=False)
    assert len(record["challenger_comparisons"]) == len(ids)
    for paired in record["challenger_comparisons"]:
        assert paired["challenger"] is paired["rows"] is None
        assert paired["models"] == {
            "Champion": {"auc": None, "brier": 0.2},
            "Challenger": {"auc": 0.8, "brier": None},
            "Logistic": {"auc": None, "brier": None},
        }
        assert paired["difference"] == {
            "method": None,
            "auc": None,
            "brier": -0.1,
            "auc_ci95": None,
            "brier_ci95": [-0.2, 0],
            "draws": 1000,
        }


def test_inventory_unknown_model(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOXGB_HOME", str(tmp_path))
    runner = CliRunner()
    plain = runner.invoke(app, ["inventory", "unknown"])
    assert plain.exit_code == 1
    assert "Unknown model id" in plain.stderr
    assert "Traceback" not in plain.stderr
    cli = runner.invoke(app, ["inventory", "unknown", "--json"])
    assert cli.exit_code == 1
    assert json.loads(cli.stdout)["error"]["code"] == "inventory_failed"
