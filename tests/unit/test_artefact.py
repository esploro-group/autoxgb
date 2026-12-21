"""Verify canonical artefacts without loading a pickle."""

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from typer.testing import CliRunner

from autoxgb._model_files import write_model
from autoxgb.artefact import create_artefact, refresh_artefact, verify_artefact
from autoxgb.cli.main import app
from autoxgb.governance.ledger import ExperimentLedger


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
    assert digest == hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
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
