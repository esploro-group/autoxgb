"""Model inventory from workspace metadata and aggregate evidence only."""

import math
import re
from datetime import datetime
from typing import Any

_INSTITUTION_FIELDS = [
    "intended_use",
    "accountable_owner",
    "approver",
    "risk_tier",
    "autonomy",
    "human_involvement",
]


_MAX_SCORE_PSI = 100
_CREDENTIAL = re.compile(
    r"secret|token|password|credential|(?:api|private|access)[ ._-]*key"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|[sp]k_(?:live|test)_[a-z0-9]{16,}"
    r"|passwd|sessionid|authkey"
    r"|(?<![a-z0-9])(?:pwd|auth|bearer|cookie|session(?!_count$))(?![a-z0-9])",
    re.I,
)
_PLAIN = r"^[A-Za-z_][A-Za-z0-9_]*$"
_VERSION = r"^v?[0-9]{1,6}(?:[.][0-9]{1,6}){1,3}(?:(?:a|b|rc|[.]post|[.]dev)[0-9]{1,6})?$"
_COMMIT = r"^(?:[a-fA-F0-9]{7,40}|[a-fA-F0-9]{64})$"
_SHA256 = r"^[a-f0-9]{64}$"
_DATE = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}"
    r"(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:[.][0-9]{1,9})?)?"
    r"(?:Z|[+-][0-9]{2}:?[0-5][0-9])?)?$"
)


def _identifier(value: object) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"[\w .%()_-]+", value):
        return False
    if _CREDENTIAL.search(value) or re.fullmatch(r"[a-fA-F0-9]{24,}", value):
        return False
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", value)
    if _CREDENTIAL.search(re.sub(r"[^a-zA-Z0-9]+", "_", words)):
        return False
    # Catch unpadded base64 and URL-safe variants while retaining long snake_case names.
    if re.fullmatch(r"(?=.*[a-z])(?=.*[A-Z])[a-zA-Z0-9_-]{24,}", value):
        return False
    return not re.fullmatch(r"(?=.*[0-9])[a-zA-Z0-9]{24,}", value)


def _number(value: Any) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, float) and math.isfinite(value)
    )


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _metrics(values: Any) -> dict[str, Any]:
    if not isinstance(values, dict):
        return {}
    return {
        key: value
        for key, value in values.items()
        if _identifier(key) and key.isidentifier() and (value is None or _number(value))
    }


def _estimates(values: Any) -> dict[str, Any]:
    metrics = _metrics(values)
    return {key: metrics.get(key) for key in ("auc", "brier")}


def _match(value: object, pattern: str) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(pattern, value) else None


def _plain(value: object) -> str | None:
    return _match(value, _PLAIN) if _identifier(value) else None


def _date_key(value: object) -> tuple[datetime, str] | None:
    date = _match(value, _DATE)
    if date is None:
        return None
    try:
        parsed = datetime.fromisoformat(date)
    except ValueError:
        return None
    # fromisoformat truncates fractional seconds after six digits.
    tail = re.search(r"[.][0-9]{6}([0-9]{1,3})", date)
    return parsed, tail[1].ljust(3, "0") if tail else "000"


def _date(value: object) -> str | None:
    return value if isinstance(value, str) and _date_key(value) is not None else None


def _period(bounds: object) -> list[Any] | None:
    if not isinstance(bounds, list) or len(bounds) != 2:
        return None
    start, end = bounds
    if _number(start) and _number(end):
        return bounds if start <= end else None
    first, last = _date_key(start), _date_key(end)
    if first is None or last is None:
        return None
    try:
        return bounds if first <= last else None
    except TypeError:  # One timestamp has a UTC offset and the other does not.
        return None


def _monitoring(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(report, dict):
        return None
    scores = report.get("scores")
    features = report.get("features")
    thresholds = report.get("thresholds")
    if not (
        _count(report.get("development_rows"))
        and _count(report.get("current_rows"))
        and isinstance(scores, list)
        and len(scores) <= _MAX_SCORE_PSI
        and isinstance(features, dict)
        and (scores or features)
        and all(map(_number, scores))
        and all(map(_number, features.values()))
        and isinstance(thresholds, list)
        and len(thresholds) == 2
        and all(map(_number, thresholds))
    ):
        return None
    low, high = thresholds
    peak = max([*scores, *features.values()])
    return {
        "development_rows": report["development_rows"],
        "current_rows": report["current_rows"],
        "score_psi": scores,
        "feature_psi": {k: v for k, v in features.items() if _identifier(k)},
        "thresholds": [low, high],
        "drift_status": "high" if peak >= high else "moderate" if peak >= low else "low",
    }


def _probability(value: Any) -> int | float | None:
    return value if _number(value) and 0 <= value <= 1 else None


def _reliability(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(report, dict) or not isinstance(report.get("bands"), list):
        return None
    if not all(isinstance(band, dict) for band in report["bands"]):
        return None
    return {
        "brier_score": _probability(report.get("brier_score")),
        "bands": [
            {
                "count": band["count"] if _count(band.get("count")) else None,
                "expected": _probability(band.get("expected")),
                "observed": _probability(band.get("observed")),
            }
            for band in report["bands"]
        ],
    }


def comparison_summary(challenger: str | None, report: dict[str, Any]) -> dict[str, Any]:
    """Keep paired estimates and counts, excluding labels, free text and Markdown."""
    difference = report.get("difference")
    if not isinstance(difference, dict):
        difference = {}
    summary = _estimates(difference)
    method = difference.get("method")
    methods = ("paired DeLong / paired mean", "paired circular block bootstrap")
    summary["method"] = method if method in methods else None
    for key in ("auc_ci95", "brier_ci95"):
        bounds = difference.get(key)
        valid = (
            isinstance(bounds, list)
            and len(bounds) == 2
            and all(map(_number, bounds))
            and bounds[0] <= bounds[1]
        )
        summary[key] = bounds if valid else None
    for key in ("block_periods", "draws", "valid_auc_draws"):
        if _count(difference.get(key)):
            summary[key] = difference[key]
    models = report.get("models")
    if not isinstance(models, dict):
        models = {}
    return {
        "challenger": challenger if _identifier(challenger) else None,
        "rows": report["rows"] if _count(report.get("rows")) else None,
        "models": {
            name: _estimates(models.get(name))
            for name in ("Champion", "Challenger", "Logistic")
            if name != "Logistic" or name in models
        },
        "difference": summary,
    }


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def build_inventory(
    meta: dict[str, Any],
    monitoring: dict[str, Any] | None,
    comparisons: list[dict[str, Any]],
) -> dict[str, Any]:
    """Project the stored fit and reports onto the public inventory fields."""
    manifest = _mapping(meta.get("manifest"))
    versions = _mapping(manifest.get("versions"))
    validation = _mapping(meta.get("validation"))
    folds = meta.get("walk_forward")
    calibration = _mapping(validation.get("calibration"))
    inputs = meta.get("input_columns")
    if not isinstance(inputs, list):
        inputs = []
    columns = [c for c in inputs if c != meta.get("time_column")]
    paired = [
        comparison_summary(c.get("challenger"), c) for c in comparisons if isinstance(c, dict)
    ]
    model_id = _match(meta.get("model_id"), r"[A-Za-z0-9_-]+")
    if not _identifier(model_id):
        model_id = None
    rows = manifest.get("n_rows")
    window = manifest.get("time_range")
    if window is None:
        window = validation.get("train_period")
    metrics = meta.get("metrics")
    tuning = None
    if isinstance(folds, dict) and _count(folds.get("n_splits")):
        tuning = {
            "n_splits": folds["n_splits"],
            "mean": _metrics(folds.get("mean")),
            "std": _metrics(folds.get("std")),
        }
    record: dict[str, Any] = {
        "model_id": model_id,
        "technology": "XGBoost",
        "task": _plain(meta.get("task")),
        "training_window": _period(window),
        "source_sha256": _match(manifest.get("data_sha256"), _SHA256),
        "training_rows": rows if _count(rows) else None,
        "features": [c if _identifier(c) else None for c in columns],
        "validation": {
            "strategy": _plain(validation.get("strategy")),
            "holdout_period": _period(validation.get("holdout_period")),
            "metrics": _metrics(metrics) if isinstance(metrics, dict) else None,
            "intervals": None,  # Only paired comparisons currently estimate uncertainty.
            "tuning": tuning,
        },
        "calibration": (
            {
                "method": _plain(calibration.get("method")),
                "rows": calibration["rows"] if _count(calibration.get("rows")) else None,
                "raw": _reliability(calibration.get("raw")),
                "calibrated": _reliability(calibration.get("calibrated")),
            }
            if calibration
            else None
        ),
        "monitoring": _monitoring(monitoring),
        "challenger_comparisons": paired or None,
        "version_history": [
            {
                "model_id": model_id,
                "created_at": _date(meta.get("created_at")),
                "autoxgb": _match(meta.get("autoxgb_version"), _VERSION),
                "xgboost": _match(versions.get("xgboost"), _VERSION),
                "git_commit": _match(manifest.get("git_commit"), _COMMIT),
            }
        ],
    }
    unavailable = [k for k, v in record.items() if v is None]
    unavailable.extend(f"validation.{k}" for k, v in record["validation"].items() if v is None)
    return {
        **record,
        "unavailable": unavailable,
        **dict.fromkeys(_INSTITUTION_FIELDS),
        "missing": _INSTITUTION_FIELDS.copy(),
        "requires_institution_input": _INSTITUTION_FIELDS.copy(),
    }


def _object(
    properties: dict[str, Any], *, nullable: bool = False, optional: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {
        "type": ["object", "null"] if nullable else "object",
        "properties": properties,
        "required": [key for key in properties if key not in optional],
        "additionalProperties": False,
    }


_STRING = {"type": "string"}
_OPTIONAL_STRING = {"type": ["string", "null"]}
_OPTIONAL_IDENTIFIER = {**_OPTIONAL_STRING, "pattern": _PLAIN}
_OPTIONAL_VERSION = {**_OPTIONAL_STRING, "pattern": _VERSION}
_COUNT = {"type": "integer", "minimum": 0}
_NUMBER = {"type": "number"}
_INTERVAL = {
    "type": ["array", "null"],
    "items": _NUMBER,
    "minItems": 2,
    "maxItems": 2,
}
_PERIOD = {
    "anyOf": [_INTERVAL, {**_INTERVAL, "items": {**_STRING, "pattern": _DATE}}],
}
_OPTIONAL_NUMBER = {"type": ["number", "null"]}
_OPTIONAL_COUNT = {**_COUNT, "type": ["integer", "null"]}
_PROBABILITY = {**_OPTIONAL_NUMBER, "minimum": 0, "maximum": 1}
_RELIABILITY = _object(
    {
        "brier_score": _PROBABILITY,
        "bands": {
            "type": "array",
            "items": _object(
                {"count": _OPTIONAL_COUNT, "expected": _PROBABILITY, "observed": _PROBABILITY}
            ),
        },
    },
    nullable=True,
)
_METRICS = {"type": "object", "additionalProperties": _OPTIONAL_NUMBER}
_COMPARISON = _object(
    {
        "challenger": _OPTIONAL_STRING,
        "rows": _OPTIONAL_COUNT,
        "models": {
            "type": "object",
            "required": ["Champion", "Challenger"],
            "additionalProperties": _object({"auc": _OPTIONAL_NUMBER, "brier": _OPTIONAL_NUMBER}),
        },
        "difference": {
            "type": "object",
            "required": ["method", "auc", "brier", "auc_ci95", "brier_ci95"],
            "properties": {
                "method": _OPTIONAL_STRING,
                "auc": _OPTIONAL_NUMBER,
                "brier": _OPTIONAL_NUMBER,
                "auc_ci95": _INTERVAL,
                "brier_ci95": _INTERVAL,
            },
            "additionalProperties": _COUNT,
        },
    }
)
_STRINGS = {"type": "array", "items": _STRING}
_DIGEST = {**_STRING, "pattern": _SHA256}
_REASONS = {"type": "object", "additionalProperties": _STRING}
_AVAILABILITY = {**_REASONS, "type": ["object", "null"]}
_WINDOW = _object({"time_column": _STRING, "start": _STRING, "end": _OPTIONAL_STRING})
_FINDING = _object({"code": _STRING, "severity": {"enum": ["error", "warning"]}, "column": _STRING})
_ENTITY_OVERLAP = _object(
    {
        "column": _STRING,
        "overlap_count": _COUNT,
        "holdout_entities": _COUNT,
        "share": _PROBABILITY,
        "disjoint_required": {"type": "boolean"},
    }
)
_HOLDOUT_METRICS = {
    "type": "object",
    "required": ["rows"],
    "properties": {"rows": _COUNT, "group_report": _STRING},
    "additionalProperties": _OPTIONAL_NUMBER,
}
# Added to the record by GovernedExperiment.model_card.
_GOVERNANCE = _object(
    {
        "experiment_id": _STRING,
        "ledger_path": _STRING,
        "ledger_intact": {"type": "boolean"},
        "fit": _COUNT,
        "fits_in_experiment": _COUNT,
        "fit_attempts_in_experiment": _COUNT,
        "trials_in_experiment": _COUNT,
        "training_data_sha256": _DIGEST,
        "dropped_columns": _STRINGS,
        "acknowledged_findings": _REASONS,
        "leakage_findings_at_fit": {"type": ["array", "null"], "items": _FINDING},
        "evaluation_only_columns": _STRINGS,
        "time_column": _OPTIONAL_STRING,
        "availability": _AVAILABILITY,
        "holdout": _object(
            {
                "window": _WINDOW,
                "rows": _COUNT,
                "state": {"enum": ["sealed", "unsealed"]},
                "unsealed_for": _OPTIONAL_STRING,
                "unseal_reason": _OPTIONAL_STRING,
                "metrics": {**_HOLDOUT_METRICS, "type": ["object", "null"]},
                "fits_after_unseal": _COUNT,
                "evaluations_after_unseal": _COUNT,
                "unlabelled_scorings": _COUNT,
                "entity_overlap": _ENTITY_OVERLAP,
            },
            nullable=True,
            optional=("entity_overlap",),
        ),
        "notes": _STRINGS,
    },
    nullable=True,
)
INVENTORY_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AutoXGBoost model inventory",
    "$defs": {"period": _PERIOD, "reliability": _RELIABILITY},
    **_object(
        {
            "model_id": _OPTIONAL_STRING,
            "technology": {"const": "XGBoost"},
            "task": _OPTIONAL_IDENTIFIER,
            "training_window": {"$ref": "#/$defs/period"},
            "source_sha256": {**_OPTIONAL_STRING, "pattern": _SHA256},
            "training_rows": _OPTIONAL_COUNT,
            "features": {"type": "array", "items": _OPTIONAL_STRING},
            "validation": _object(
                {
                    "strategy": _OPTIONAL_IDENTIFIER,
                    "holdout_period": {"$ref": "#/$defs/period"},
                    "metrics": {**_METRICS, "type": ["object", "null"]},
                    "intervals": {"type": "null"},
                    "tuning": _object(
                        {"n_splits": _COUNT, "mean": _METRICS, "std": _METRICS}, nullable=True
                    ),
                }
            ),
            "calibration": _object(
                {
                    "method": _OPTIONAL_IDENTIFIER,
                    "rows": _OPTIONAL_COUNT,
                    "raw": {"$ref": "#/$defs/reliability"},
                    "calibrated": {"$ref": "#/$defs/reliability"},
                },
                nullable=True,
            ),
            "monitoring": _object(
                {
                    "development_rows": _COUNT,
                    "current_rows": _COUNT,
                    "score_psi": {"type": "array", "items": _NUMBER, "maxItems": _MAX_SCORE_PSI},
                    "feature_psi": {"type": "object", "additionalProperties": _NUMBER},
                    "thresholds": {**_INTERVAL, "type": "array"},
                    "drift_status": {"enum": ["low", "moderate", "high"]},
                },
                nullable=True,
            ),
            "challenger_comparisons": {"type": ["array", "null"], "items": _COMPARISON},
            "version_history": {
                "type": "array",
                "minItems": 1,
                "items": _object(
                    {
                        "model_id": _OPTIONAL_STRING,
                        "created_at": {**_OPTIONAL_STRING, "pattern": _DATE},
                        "autoxgb": _OPTIONAL_VERSION,
                        "xgboost": _OPTIONAL_VERSION,
                        "git_commit": {**_OPTIONAL_STRING, "pattern": _COMMIT},
                    }
                ),
            },
            "unavailable": {"type": "array", "items": _STRING},
            **dict.fromkeys(_INSTITUTION_FIELDS, {"type": "null"}),
            "missing": {"const": _INSTITUTION_FIELDS},
            "requires_institution_input": {"const": _INSTITUTION_FIELDS},
            "governance": _GOVERNANCE,
        },
        optional=("governance",),
    ),
}
