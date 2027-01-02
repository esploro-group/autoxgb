"""Real ledger lines and governed inventory records against the published schemas."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import jsonschema
import pytest

from autoxgb.governance import GovernedExperiment, LeakageError
from autoxgb.governance.schemas import LEDGER_SCHEMA
from autoxgb.reporting.inventory import INVENTORY_SCHEMA
from autoxgb.workspace import Workspace
from tests.unit.test_governance import LEAKS, credit_frame

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS = ROOT / "docs" / "schemas"
EVENTS = {entry["properties"]["event"]["const"] for entry in LEDGER_SCHEMA["oneOf"]}


@pytest.fixture(scope="module")
def governed(tmp_path_factory):
    """One small experiment that writes every kind of ledger entry."""
    tmp_path = tmp_path_factory.mktemp("governed")
    df = credit_frame().drop(columns=LEAKS)
    df["account"] = [f"a{i % 390}" for i in range(len(df))]
    data = tmp_path / "credit.csv"
    df.to_csv(data, index=False)
    exp = GovernedExperiment.start(
        data,
        "default",
        time_column="application_date",
        holdout_start="2019-11-01",
        entity_column="account",
        availability={"income": "P1M"},
        workspace=Workspace(tmp_path / "ws"),
    )
    with pytest.raises(LeakageError):
        exp.fit(n_trials=1)
    with pytest.raises(ValueError, match="Unknown metric"):
        exp.fit(n_trials=1, drop_columns=["income"], metric="nope")
    chosen = exp.fit(
        n_trials=1, n_splits=2, drop_columns=["income"], evaluation_only_columns=["region"]
    )["model_id"]
    other = exp.fit(n_trials=1, n_splits=2, acknowledged={"income": "only scores past rows"})
    sealed_card = exp.model_card(chosen)
    exp.unseal(chosen, "simplest model")
    exp.evaluate_holdout(other["model_id"])
    holdout = df[df["application_date"] >= "2019-11-01"]
    exp.check_scoring(chosen, holdout, labelled=True, source="compare_models")()
    unlabelled = holdout.drop(columns="default")
    exp.check_scoring(chosen, unlabelled, labelled=False, source="predict")()
    return exp, [sealed_card, exp.model_card(chosen), exp.model_card(other["model_id"])]


def _first(governed, event: str) -> dict:
    return copy.deepcopy(governed[0].ledger.entries(event)[0])


@pytest.mark.parametrize(
    "name, schema", [("ledger", LEDGER_SCHEMA), ("inventory", INVENTORY_SCHEMA)]
)
def test_published_schemas_match_the_code(name, schema):
    jsonschema.Draft202012Validator.check_schema(schema)
    published = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    assert published == schema


def test_every_ledger_line_matches_the_schema(governed):
    lines = governed[0].ledger.path.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines]
    for entry in entries:
        jsonschema.validate(entry, LEDGER_SCHEMA)
    assert {e["event"] for e in entries} == EVENTS


def test_every_event_the_code_writes_has_a_schema():
    """Read the source, so a new event fails here even if no test writes it."""
    written = set()
    for path in (ROOT / "src" / "autoxgb").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"append", "append_terminal_once"}
                and ast.unparse(node.func.value).endswith("ledger")
            ):
                where = f"{path.name}:{node.lineno}"
                event = node.args[0] if node.args else None
                assert isinstance(event, ast.Constant), f"{where}: event is not a literal"
                written.add(event.value)
    assert written == EVENTS


def test_ledger_lines_without_a_time_column_match_the_schema(tmp_path: Path):
    data = tmp_path / "credit.csv"
    credit_frame().drop(columns=[*LEAKS, "application_date"]).to_csv(data, index=False)
    exp = GovernedExperiment.start(data, "default", workspace=Workspace(tmp_path / "ws"))
    fit = exp.fit(n_trials=1)
    record = json.loads(
        Path(exp.model_card(fit["model_id"])["inventory_path"]).read_text(encoding="utf-8")
    )
    for entry in exp.ledger.entries():
        jsonschema.validate(entry, LEDGER_SCHEMA)
    jsonschema.validate(record, INVENTORY_SCHEMA)
    assert record["governance"]["holdout"] is None


@pytest.mark.parametrize(
    "event, fields",
    [
        ("experiment_started", ["availability"]),
        ("trial", ["job_id", "value", "state", "params"]),
        ("fit_failed", ["job_id"]),
        ("fit", ["job_id", "model_sha256"]),
    ],
)
def test_ledger_lines_from_before_a_field_existed_stay_valid(governed, event, fields):
    entry = _first(governed, event)
    for name in fields:
        del entry[name]
    jsonschema.validate(entry, LEDGER_SCHEMA)


@pytest.mark.parametrize("event", ["trial", "fit", "fit_failed"])
def test_job_id_is_optional_and_validates_for_fit_events(governed, event):
    entry = _first(governed, event)
    assert isinstance(entry["job_id"], str)
    jsonschema.validate(entry, LEDGER_SCHEMA)

    legacy_entry = {key: value for key, value in entry.items() if key != "job_id"}
    jsonschema.validate(legacy_entry, LEDGER_SCHEMA)

    entry["job_id"] = "a" * 32
    jsonschema.validate(entry, LEDGER_SCHEMA)


@pytest.mark.parametrize("event", ["trial", "fit", "fit_failed"])
def test_job_id_must_be_a_string(governed, event):
    entry = _first(governed, event)
    entry["job_id"] = 123
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(entry, LEDGER_SCHEMA)


@pytest.mark.parametrize(
    "event, change",
    [
        ("fit", {"event": "refit"}),
        ("fit", {"format": 2}),
        ("fit", {"seq": 0}),
        ("fit", {"entry_sha256": "abc"}),
        ("fit", {"comment": "added by hand"}),
        ("fit", {"after_unseal": "no"}),
        ("fit_blocked", {"blocking": []}),
        ("holdout_unsealed", {"metrics": {}}),
        ("holdout_evaluated", {"source": "predict"}),
    ],
)
def test_ledger_schema_rejects_malformed_lines(governed, event, change):
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**_first(governed, event), **change}, LEDGER_SCHEMA)


@pytest.mark.parametrize("event", sorted(EVENTS))
def test_ledger_schema_requires_the_fields_of_each_event(governed, event):
    entry = _first(governed, event)
    added_later = {"availability", "job_id", "value", "state", "model_sha256"} | (
        {"params"} if event == "trial" else set()
    )
    for name in set(entry) - added_later:
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({k: v for k, v in entry.items() if k != name}, LEDGER_SCHEMA)


def test_governed_inventory_records_match_the_schema(governed):
    exp, cards = governed
    states = []
    for card in cards:
        record = json.loads(Path(card["inventory_path"]).read_text(encoding="utf-8"))
        jsonschema.validate(record, INVENTORY_SCHEMA)
        jsonschema.validate(card["inventory"], INVENTORY_SCHEMA)
        states.append(card["inventory"]["governance"]["holdout"]["state"])
    assert states == ["sealed", "unsealed", "unsealed"]

    plain = exp.workspace.inventory(cards[0]["model_id"])
    assert "governance" not in plain
    jsonschema.validate(plain, INVENTORY_SCHEMA)
    jsonschema.validate({**plain, "governance": None}, INVENTORY_SCHEMA)


@pytest.mark.parametrize(
    "change", [{"ledger_intact": "yes"}, {"training_data_sha256": None}, {"approved": True}]
)
def test_inventory_schema_rejects_a_malformed_governance_block(governed, change):
    record = governed[1][0]["inventory"]
    record = {**record, "governance": {**record["governance"], **change}}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(record, INVENTORY_SCHEMA)
