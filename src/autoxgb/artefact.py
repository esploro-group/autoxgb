"""Canonical artefact manifests over saved model evidence.

A data fingerprint identifies the final training rows, not the original input
file. Verification checks its saved provenance without unpickling the model or
reconstructing training data. Optional reports are pinned when they are written.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from autoxgb import __version__

_HASH = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9_-]+")
_FIELDS = {
    "schema_version",
    "model_file",
    "model_sha256",
    "native_spec_sha256",
    "data_sha256",
    "provenance_sha256",
    "metadata_sha256",
    "model_card_sha256",
    "inventory_sha256",
    "ledger_head_sha256",
    "experiment_id",
    "governed_reports",
    "autoxgb_version",
    "created_at",
    "artefact_sha256",
}


def _canonical(record: dict[str, Any]) -> bytes:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return payload.encode("utf-8")


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _optional_sha(path: Path) -> str | None:
    return _sha(path) if path.is_file() else None


def _manifest_path(model: Path) -> Path:
    name = "artefact.json" if model.name == "model.pkl" else model.name + ".artefact.json"
    return model.with_name(name)


def _provenance_path(model: Path) -> Path:
    return model.with_name(model.name + ".provenance.json")


def _read(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    return record


def _write(model: Path, record: dict[str, Any]) -> None:
    record.pop("artefact_sha256", None)
    record["artefact_sha256"] = hashlib.sha256(_canonical(record)).hexdigest()
    _manifest_path(model).write_bytes(_canonical(record))


def create_artefact(
    model: Path, provenance: dict[str, Any] | None, *, native: bool = False
) -> None:
    """Pin the exact model bytes and the training fingerprint at save time."""
    provenance = provenance or {}
    source = _provenance_path(model)
    source.write_bytes(_canonical(provenance))
    _write(
        model,
        {
            "schema_version": 1,
            "model_file": model.name,
            "model_sha256": _sha(model),
            "native_spec_sha256": _sha(Path(str(model) + ".json")) if native else None,
            "data_sha256": provenance.get("data_sha256"),
            "provenance_sha256": _sha(source),
            "metadata_sha256": None,
            "model_card_sha256": None,
            "inventory_sha256": None,
            "ledger_head_sha256": None,
            "experiment_id": None,
            "governed_reports": False,
            "autoxgb_version": __version__,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def _experiment(model: Path, experiment_id: str) -> Path:
    if not _ID.fullmatch(experiment_id) or model.parent.parent.name != "models":
        raise ValueError("Invalid experiment reference")
    return model.parent.parent.parent / "experiments" / experiment_id


def _reports(model: Path, record: dict[str, Any]) -> tuple[Path, Path]:
    if record["governed_reports"]:
        folder = _experiment(model, record["experiment_id"])
        return (
            folder / "cards" / (model.parent.name + ".json"),
            folder / "inventory" / (model.parent.name + ".json"),
        )
    return model.parent / "model_card.json", model.parent / "inventory.json"


def _ledger_head(path: Path) -> str:
    from autoxgb.governance.ledger import ExperimentLedger

    ledger = ExperimentLedger(path)
    entries = ledger.entries()
    problems = ledger.verify(entries)
    if not entries or problems:
        raise ValueError("Missing or invalid ledger hash chain: " + "; ".join(problems))
    return str(entries[-1]["entry_sha256"])


def refresh_artefact(model: Path, *, experiment_id: str | None = None) -> None:
    """Pin reports after a normal save, without re-baselining the model or data."""
    record = _read(_manifest_path(model))
    record["metadata_sha256"] = _optional_sha(model.parent / "meta.json")
    record["experiment_id"] = experiment_id
    record["ledger_head_sha256"] = None
    record["governed_reports"] = False
    if experiment_id is not None:
        folder = _experiment(model, experiment_id)
        record["ledger_head_sha256"] = _ledger_head(folder / "ledger.jsonl")
        record["governed_reports"] = (
            folder / "cards" / (model.parent.name + ".json")
        ).is_file() and (folder / "inventory" / (model.parent.name + ".json")).is_file()
    card, inventory = _reports(model, record)
    record["model_card_sha256"] = _optional_sha(card)
    record["inventory_sha256"] = _optional_sha(inventory)
    _write(model, record)


def verify_artefact(directory: str | Path) -> list[str]:
    """Return named mismatches; never write files or execute pickled objects."""
    path = Path(directory).absolute()
    model = path / "model.pkl" if path.is_dir() else path
    manifest = _manifest_path(model)
    try:
        record = _read(manifest)
        if set(record) != _FIELDS or type(record["schema_version"]) is not int:
            raise ValueError("Unexpected artefact fields or schema version")
        if record["schema_version"] != 1:
            raise ValueError("Unexpected artefact fields or schema version")
        if record["model_file"] != model.name:
            raise ValueError("Model filename mismatch")
        for field in _FIELDS:
            if field.endswith("_sha256"):
                value = record[field]
                required = field in {"artefact_sha256", "model_sha256", "provenance_sha256"}
                if value is None and not required:
                    continue
                if not isinstance(value, str) or not _HASH.fullmatch(value):
                    raise ValueError(f"Invalid {field}")
        if type(record["governed_reports"]) is not bool:
            raise ValueError("Invalid governed_reports")
        experiment_id = record["experiment_id"]
        valid_id = isinstance(experiment_id, str) and _ID.fullmatch(experiment_id)
        if experiment_id is not None and not valid_id:
            raise ValueError("Invalid experiment_id")
        if (experiment_id is None) != (record["ledger_head_sha256"] is None):
            raise ValueError("Missing experiment or ledger reference")
        if record["governed_reports"] and experiment_id is None:
            raise ValueError("Governed reports require an experiment")
        if manifest.read_bytes() != _canonical(record):
            raise ValueError("Non-canonical JSON")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [f"{manifest.name}: {exc}"]

    problems = []
    body = {key: value for key, value in record.items() if key != "artefact_sha256"}
    if hashlib.sha256(_canonical(body)).hexdigest() != record["artefact_sha256"]:
        problems.append(f"{manifest.name}: artefact_sha256 mismatch")

    def check_file(file: Path, field: str) -> None:
        expected = record[field]
        if expected is not None:
            try:
                if _sha(file) != expected:
                    problems.append(f"{file.name}: {field} mismatch")
            except OSError as exc:
                problems.append(f"{file.name}: {exc}")

    source = _provenance_path(model)
    check_file(model, "model_sha256")
    check_file(Path(str(model) + ".json"), "native_spec_sha256")
    check_file(source, "provenance_sha256")
    metadata = model.parent / "meta.json"
    check_file(metadata, "metadata_sha256")
    try:
        if _read(source).get("data_sha256") != record["data_sha256"]:
            problems.append(f"{source.name}: data_sha256 mismatch")
        if record["metadata_sha256"] is not None:
            if (_read(metadata).get("manifest") or {}).get("data_sha256") != record["data_sha256"]:
                problems.append("meta.json: data_sha256 mismatch")
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        problems.append(f"Training provenance: {exc}")
    sidecar = model.with_name(model.name + ".sha256")
    try:
        if sidecar.read_text(encoding="ascii").strip() != record["model_sha256"]:
            problems.append(f"{sidecar.name}: model_sha256 mismatch")
    except (OSError, UnicodeError) as exc:
        problems.append(f"{sidecar.name}: {exc}")
    try:
        card, inventory = _reports(model, record)
        check_file(card, "model_card_sha256")
        check_file(inventory, "inventory_sha256")
        if experiment_id is not None:
            ledger = _experiment(model, experiment_id) / "ledger.jsonl"
            if _ledger_head(ledger) != record["ledger_head_sha256"]:
                problems.append("ledger.jsonl: ledger_head_sha256 mismatch")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        problems.append(f"ledger.jsonl: {exc}")
    return problems
