"""JSON Schema for the lines of an experiment's ``ledger.jsonl``.

``docs/schemas/ledger.schema.json`` is the published copy. The governance block of
an inventory record is part of ``INVENTORY_SCHEMA`` in
:mod:`autoxgb.reporting.inventory`.
"""

from __future__ import annotations

from typing import Any

from autoxgb.governance.ledger import LEDGER_FORMAT
from autoxgb.reporting.inventory import (
    _AVAILABILITY,
    _COUNT,
    _DATE,
    _DIGEST,
    _ENTITY_OVERLAP,
    _FINDING,
    _HOLDOUT_METRICS,
    _METRICS,
    _OPTIONAL_NUMBER,
    _OPTIONAL_STRING,
    _REASONS,
    _STRING,
    _STRINGS,
    _WINDOW,
    _object,
)

_POSITION = {"type": "integer", "minimum": 1}
_BOOL = {"type": "boolean"}
_DATA = _object(
    {"sha256": _DIGEST, "n_rows": _COUNT, "n_columns": _COUNT, "columns": _STRINGS},
)
# Arguments passed on to the trainer, which has its own checks.
_PARAMS = {"type": "object", "properties": {"n_trials": _COUNT}, "required": ["n_trials"]}
_OPTIONAL_METRICS = {**_METRICS, "type": ["object", "null"]}
_HOLDOUT = _object(
    {"window": _WINDOW, "rows": _COUNT, "sha256": _DIGEST, "entity_overlap": _ENTITY_OVERLAP},
    nullable=True,
    optional=("entity_overlap",),
)
_SCORED = {
    "model_id": _STRING,
    "source": _STRING,
    "rows": _COUNT,
    "scored_rows": _COUNT,
    "holdout_sha256": _DIGEST,
}


def _entry(event: str, fields: dict[str, Any], optional: tuple[str, ...] = ()) -> dict[str, Any]:
    return _object(
        {
            "format": {"const": LEDGER_FORMAT},
            "seq": _POSITION,
            "event": {"const": event},
            "recorded_at": {**_STRING, "pattern": _DATE},
            "prev_sha256": {**_DIGEST, "type": ["string", "null"]},
            "entry_sha256": _DIGEST,
            **fields,
        },
        optional=optional,
    )


# Optional fields were added after the first ledgers were written. A ledger is never
# rewritten, so older lines must stay valid.
_ENTRIES = [
    _entry(
        "experiment_started",
        {
            "experiment_id": _STRING,
            "data": _DATA,
            "target": _STRING,
            "time_column": _OPTIONAL_STRING,
            "id_columns": _STRINGS,
            "availability": _AVAILABILITY,
            "holdout": _HOLDOUT,
        },
        optional=("availability",),
    ),
    _entry(
        "leakage_check",
        {
            "context": {"enum": ["check", "fit"]},
            "data_sha256": _DIGEST,
            "drop_columns": _STRINGS,
            "ok": _BOOL,
            "n_errors": _COUNT,
            "n_warnings": _COUNT,
            "findings": {"type": "array", "items": _FINDING},
        },
    ),
    _entry(
        "fit_blocked",
        {
            "params": _PARAMS,
            "data": _DATA,
            "blocking": {
                "type": "array",
                "minItems": 1,
                "items": _object(
                    {
                        **_FINDING["properties"],
                        "message": _STRING,
                        "suggested_action": _STRING,
                        "evidence": {"type": "object"},
                    }
                ),
            },
        },
    ),
    _entry(
        "trial",
        {
            "job_id": _STRING,
            "fit": _POSITION,
            "trial": _POSITION,
            "n_trials": _POSITION,
            "metric": _STRING,
            "duration_seconds": _OPTIONAL_NUMBER,
            "best_value": _OPTIONAL_NUMBER,
            "value": _OPTIONAL_NUMBER,
            "state": {"enum": ["complete", "pruned", "fail"]},
            "params": {"type": "object"},
        },
        optional=("job_id", "value", "state", "params"),
    ),
    _entry(
        "fit_failed",
        {
            "job_id": _STRING,
            "fit": _POSITION,
            "params": _PARAMS,
            "data": _DATA,
            "error": _STRING,
        },
        optional=("job_id",),
    ),
    _entry(
        "fit",
        {
            "job_id": _STRING,
            "fit": _POSITION,
            "model_id": _STRING,
            "model_sha256": _DIGEST,
            "params": _PARAMS,
            "data": _DATA,
            "features": _STRINGS,
            "dropped_columns": _STRINGS,
            "acknowledged": _REASONS,
            "leakage_warnings": {
                "type": "array",
                "items": _object({"code": _STRING, "column": _STRING}),
            },
            "metrics": _object(
                {
                    "development_validation": _OPTIONAL_METRICS,
                    "development_validation_label": _OPTIONAL_STRING,
                    "walk_forward_mean": _OPTIONAL_METRICS,
                }
            ),
            "after_unseal": _BOOL,
        },
        optional=("job_id", "model_sha256"),
    ),
    _entry(
        "holdout_unsealed",
        {
            "model_id": _STRING,
            "reason": _STRING,
            "window": _WINDOW,
            "holdout": _DATA,
            "metrics": _HOLDOUT_METRICS,
        },
    ),
    # Written by GovernedExperiment.evaluate_holdout.
    _entry(
        "holdout_evaluated",
        {"model_id": _STRING, "holdout_sha256": _DIGEST, "metrics": _HOLDOUT_METRICS},
    ),
    # Written when a governed model is scored on labelled rows outside its experiment.
    _entry("holdout_evaluated", _SCORED),
    _entry(
        "holdout_scored",
        {**_SCORED, "sealed": _BOOL, "labels_present": _BOOL, "unparseable_time_rows": _COUNT},
    ),
    _entry("model_card", {"model_id": _STRING, "path": _STRING}),
]
LEDGER_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AutoXGBoost experiment ledger entry",
    "description": "One line of ledger.jsonl. The hash chain is checked by "
    "ExperimentLedger.verify, not by this schema.",
    "type": "object",
    "oneOf": _ENTRIES,
}
