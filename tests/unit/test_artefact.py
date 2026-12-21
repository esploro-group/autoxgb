"""Verify canonical artefacts without loading a pickle."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from jsonschema import Draft202012Validator
from typer.testing import CliRunner

from autoxgb._model_files import write_model
from autoxgb.artefact import create_artefact, refresh_artefact, verify_artefact
from autoxgb.cli.main import app
from autoxgb.governance.ledger import ExperimentLedger
from autoxgb.workspace import Workspace


@pytest.fixture
def model(tmp_path):
    folder = tmp_path / "models" / "example"
    folder.mkdir(parents=True)
    path = folder / "model.pkl"
    write_model(path, b"not a pickle")
    provenance = {"data_sha256": "a" * 64}
    create_artefact(path, provenance)
    (folder / "meta.json").write_text(json.dumps({"manifest": provenance}))
    (folder / "model_card.json").write_text('{"task":"classification"}')
    (folder / "inventory.json").write_text('{"model_id":"example"}')
    refresh_artefact(path)
    return path


def test_manifest_schema_and_canonical_digest(model):
    path = model.parent / "artefact.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    schema = Path(__file__).resolve().parents[2] / "docs/schemas/artefact.schema.json"
    Draft202012Validator(json.loads(schema.read_text())).validate(record)
    assert raw == json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    digest = record.pop("artefact_sha256")
    payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    assert digest == hashlib.sha256(payload).hexdigest()
    assert verify_artefact(model.parent) == []


@pytest.mark.parametrize(
    "filename",
    [
        "model.pkl",
        "model.pkl.sha256",
        "model.pkl.provenance.json",
        "meta.json",
        "model_card.json",
        "inventory.json",
        "artefact.json",
    ],
)
def test_verify_names_changed_file(model, filename):
    path = model.parent / filename
    path.write_bytes(path.read_bytes() + b"x")
    problems = verify_artefact(model.parent)
    assert any(filename in problem for problem in problems)


def test_cli_is_read_only_and_reports_failure(model):
    runner = CliRunner()
    folder = model.parent
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    result = runner.invoke(app, ["verify-artefact", str(folder), "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == {"ok": True, "mismatches": []}
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}
    model.write_bytes(b"changed")
    result = runner.invoke(app, ["verify-artefact", str(folder), "--json"])
    assert result.exit_code == 1
    assert not json.loads(result.stdout)["ok"]


def test_governed_ledger_head_and_reports(model):
    experiment = model.parent.parent.parent / "experiments" / "exp"
    ledger = ExperimentLedger(experiment / "ledger.jsonl")
    ledger.append("fit", model_id="example")
    for folder in ("cards", "inventory"):
        (experiment / folder).mkdir()
        (experiment / folder / "example.json").write_text("{}")
    refresh_artefact(model, experiment_id="exp")
    assert verify_artefact(model.parent) == []
    ledger.append("model_card", model_id="example")
    assert any("ledger.jsonl" in problem for problem in verify_artefact(model.parent))
    refresh_artefact(model, experiment_id="exp")
    (experiment / "cards" / "example.json").write_text('{"changed":true}')
    assert any("example.json" in problem for problem in verify_artefact(model.parent))


def test_nonstandard_model_filename(tmp_path):
    path = tmp_path / "model-a.pkl"
    write_model(path, b"model")
    create_artefact(path, None)
    assert (tmp_path / "model-a.pkl.artefact.json").exists()
    assert verify_artefact(path) == []


def test_workspace_save_and_card_refresh_manifest(tmp_path, monkeypatch):
    data = tmp_path / "data.csv"
    pd.DataFrame({"signal": list(range(80)), "target": [0, 1] * 40}).to_csv(data, index=False)
    ws = Workspace(tmp_path / "workspace")
    monkeypatch.setattr(ws, "_shap_importance", lambda *args, **kwargs: [])
    meta = ws.train(data, "target", n_trials=1, n_jobs=1)
    model_dir = ws.models_dir / meta["model_id"]
    manifest = model_dir / "artefact.json"
    initial = json.loads(manifest.read_text())
    assert initial["data_sha256"] == meta["manifest"]["data_sha256"]
    assert initial["model_card_sha256"] is None
    assert initial["inventory_sha256"] is not None
    assert verify_artefact(model_dir) == []

    ws.model_card(meta["model_id"])
    updated = json.loads(manifest.read_text())
    assert updated["model_sha256"] == initial["model_sha256"]
    assert updated["data_sha256"] == initial["data_sha256"]
    card_bytes = (model_dir / "model_card.json").read_bytes()
    assert updated["model_card_sha256"] == hashlib.sha256(card_bytes).hexdigest()
    assert verify_artefact(model_dir) == []


def test_native_companion_is_verified(tmp_path):
    path = tmp_path / "model.ubj"
    write_model(path, b"native model")
    companion = Path(str(path) + ".json")
    companion.write_text('{"version":1}')
    create_artefact(path, None, native=True)
    assert verify_artefact(path) == []
    companion.write_text('{"version":2}')
    assert any(companion.name in problem for problem in verify_artefact(path))
