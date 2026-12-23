"""Machine-readable model cards share the stored evidence of Markdown cards."""

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from autoxgb.workspace import Workspace


@pytest.fixture
def saved_model(tmp_path):
    ws = Workspace(tmp_path)
    folder = ws.models_dir / "example"
    folder.mkdir()
    model = b"synthetic model bytes (never unpickled)"
    (folder / "model.pkl").write_bytes(model)
    meta = {
        "name": "Example",
        "model_id": "example",
        "task": "classification",
        "target": "target",
        "template": None,
        "n_rows": 100,
        "n_features": 1,
        "input_columns": ["signal"],
        "time_column": "date",
        "manifest": {
            "trained_at": "2026-01-01",
            "n_rows": 80,
            "data_sha256": "a" * 64,
            "platform": "test",
            "versions": {},
        },
        "validation": {
            "strategy": "walk_forward",
            "description": "Time-ordered out-of-time holdout",
            "holdout_label": "out-of-time holdout",
            "holdout_period": ["2026-01-01", "2026-01-02"],
            "n_splits": 1,
            "split_by": "row",
            "gap": 0,
        },
        "metrics": {"roc_auc": 0.875},
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return ws, folder, hashlib.sha256(model).hexdigest()


def _read_card(path):
    schema_path = Path(__file__).resolve().parents[2] / "docs/schemas/model_card.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    record = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(record)
    return record


def test_workspace_card_json_matches_markdown(saved_model):
    ws, folder, digest = saved_model
    result = ws.model_card("example")
    record = _read_card(folder / "model_card.json")
    markdown = result["markdown"]
    assert result["path"] == str(folder / "model_card.md")
    assert record["training_rows"] == 80
    assert record["input_rows"] == 100
    assert record["task"] == "classification"
    assert record["target"] == "target"
    assert record["features"] == ["signal"]
    assert record["out_of_time_metrics"] == {"roc_auc": 0.875}
    assert record["holdout_window"] == ["2026-01-01", "2026-01-02"]
    assert record["model_sha256"] == digest
    assert record["data_sha256"] == "a" * 64
    assert digest in markdown
    assert record["data_sha256"] in markdown
    assert "0.8750" in markdown
    assert f"**Input columns:** {len(record['features'])}" in markdown


@pytest.mark.parametrize(
    "state, selected, expected_state, expected_metrics",
    [
        ("sealed", None, "sealed", None),
        ("unsealed", "another", "unsealed_for_other_model", None),
        ("unsealed", "example", "evaluated", {"roc_auc": 0.75}),
    ],
)
def test_governed_card_keeps_development_separate(
    saved_model, state, selected, expected_state, expected_metrics
):
    ws, folder, _ = saved_model
    path = folder / "governed.json"
    markdown = ws._render_model_card(
        "example",
        None,
        None,
        development_note="Development results only.",
        json_path=path,
        governance={
            "holdout": {
                "state": state,
                "unsealed_for": selected,
                "window": {"start": "2026-02-01", "end": "2026-02-02"},
                "metrics": {"roc_auc": 0.75} if selected else None,
            },
        },
    )
    record = _read_card(path)
    assert record["validation"]["scope"] == "development"
    assert record["holdout_state"] == expected_state
    assert record["out_of_time_metrics"] == expected_metrics
    assert record["performance_metrics"]["development validation slice"]["roc_auc"] == 0.875
    assert "Development validation slice" in markdown
    standalone = _read_card(folder / "model_card.json")
    assert standalone["out_of_time_metrics"] is None


def test_random_holdout_has_no_out_of_time_claim(saved_model):
    ws, folder, _ = saved_model
    path = folder / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["validation"] = {"strategy": "random_holdout", "holdout_label": "holdout"}
    meta["time_column"] = None
    meta["manifest"] = None
    meta["metrics"] = {"roc_auc": None}
    path.write_text(json.dumps(meta), encoding="utf-8")

    ws.model_card("example")
    record = _read_card(folder / "model_card.json")
    assert record["data_sha256"] is None
    assert record["training_rows"] is None
    assert record["holdout_window"] is None
    assert record["out_of_time_metrics"] is None
    assert record["performance_metrics"] == {"holdout": {"roc_auc": None}}


def test_standalone_governed_card_preserves_markdown(saved_model, monkeypatch):
    ws, folder, _ = saved_model
    monkeypatch.setattr(ws, "governed_experiment", lambda model_id: object())

    result = ws.model_card("example")
    assert "### Out-of-time holdout" in result["markdown"]
    record = _read_card(folder / "model_card.json")
    assert record["validation"]["scope"] == "development"
    assert record["out_of_time_metrics"] is None
    assert record["performance_metrics"]["development validation slice"]["roc_auc"] == 0.875
