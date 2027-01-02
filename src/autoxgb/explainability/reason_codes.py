"""Adverse-action principal reasons from SHAP attributions folded to input columns."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def _to_native(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_code_entry(feature: str, raw: Any) -> tuple[str, str]:
    if isinstance(raw, str):
        text = raw.strip()
        return feature, text or f"Adverse contribution from {feature}"
    if isinstance(raw, Mapping):
        code = str(raw.get("code") or raw.get("reason_code") or feature).strip()
        text = str(
            raw.get("text")
            or raw.get("reason")
            or raw.get("description")
            or f"Adverse contribution from {feature}"
        ).strip()
        return code, text
    raise ValueError(f"Invalid reason-code entry for feature {feature!r}")


def load_reason_code_table(
    codes: str | Path | Mapping[str, Any],
) -> tuple[dict[str, tuple[str, str]], str]:
    """Load a YAML, CSV, or inline mapping of input columns to ``(code, text)``.

    Returns ``(table, sha256)`` where ``sha256`` hashes the raw table file bytes
    (or canonical JSON for an inline mapping) so outputs can be traced to the
    exact mapping used.
    """
    if isinstance(codes, Mapping):
        normalized = {str(k): _normalize_code_entry(str(k), v) for k, v in codes.items()}
        canonical = json.dumps(
            {k: {"code": c, "text": t} for k, (c, t) in sorted(normalized.items())},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return normalized, hashlib.sha256(canonical).hexdigest()

    path = Path(codes)
    if not path.is_file():
        raise ValueError(f"Reason-code table not found: {path}")
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    suffix = path.suffix.lower()

    if suffix in (".yaml", ".yml"):
        parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
        if isinstance(parsed, Mapping):
            table = {str(k): _normalize_code_entry(str(k), v) for k, v in parsed.items()}
        elif isinstance(parsed, list):
            table = {}
            for item in parsed:
                if not isinstance(item, Mapping):
                    raise ValueError(f"Invalid YAML reason-code row in {path}: expected mapping")
                feature = str(item.get("feature") or item.get("column") or "").strip()
                if not feature:
                    raise ValueError(f"YAML reason-code row in {path} is missing 'feature'")
                if feature in table:
                    raise ValueError(f"Duplicate reason-code row for feature {feature!r} in {path}")
                table[feature] = _normalize_code_entry(feature, item)
        else:
            raise ValueError(f"Unsupported YAML reason-code structure in {path}")
        return table, digest

    if suffix == ".csv":
        text = raw_bytes.decode("utf-8-sig")
        reader = csv.DictReader(text.splitlines())
        if not reader.fieldnames:
            raise ValueError(f"CSV reason-code table {path} has no header")
        table = {}
        for row in reader:
            feature = str(row.get("feature") or row.get("column") or "").strip()
            if not feature:
                raise ValueError(f"CSV reason-code row in {path} is missing 'feature'")
            if feature in table:
                raise ValueError(f"Duplicate reason-code row for feature {feature!r} in {path}")
            table[feature] = _normalize_code_entry(feature, row)
        return table, digest

    raise ValueError(
        f"Unsupported reason-code file format {suffix!r} (expected .yaml, .yml, or .csv)"
    )


def fold_shap_values(
    shap_values: np.ndarray,
    encoded_columns: Sequence[str],
    feature_map: Mapping[str, str],
) -> tuple[list[str], np.ndarray]:
    """Sum encoded-column SHAP contributions back to their input columns.

    Preserves exact additivity: ``folded.sum(axis=1) == shap_values.sum(axis=1)``.
    """
    vals = np.asarray(shap_values, dtype=np.float64)
    if vals.ndim != 2:
        raise ValueError(f"Expected 2D SHAP array, got shape {vals.shape}")
    if vals.shape[1] != len(encoded_columns):
        raise ValueError(
            f"SHAP width ({vals.shape[1]}) does not match encoded columns ({len(encoded_columns)})"
        )
    input_cols: list[str] = []
    col_to_idx: dict[str, int] = {}
    proj = np.zeros((len(encoded_columns), len(encoded_columns)), dtype=np.float64)
    for enc_idx, enc_col in enumerate(encoded_columns):
        src = feature_map.get(enc_col, enc_col)
        dst_idx = col_to_idx.get(src)
        if dst_idx is None:
            dst_idx = len(input_cols)
            col_to_idx[src] = dst_idx
            input_cols.append(src)
        proj[enc_idx, dst_idx] = 1.0
    folded = vals @ proj[:, : len(input_cols)]
    return input_cols, folded


def _raw_model_output(model: Any, X_enc: pd.DataFrame, fallback: np.ndarray) -> np.ndarray:
    try:
        raw = model.predict(X_enc, output_margin=True)
    except TypeError:
        return fallback
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.ravel()


def compute_reason_codes(
    trainer: Any,
    X: pd.DataFrame,
    *,
    max_reasons: int = 4,
    codes: str | Path | Mapping[str, Any] | None = None,
    n_background: int = 500,
) -> dict[str, Any]:
    """Compute per-row adverse-action principal reasons for ``X``.

    Folds encoded-feature SHAP contributions back to input columns, retains only
    features with positive (adverse) contribution toward the positive/bad class,
    and ranks up to ``max_reasons`` per row.
    """
    if isinstance(max_reasons, bool) or not isinstance(max_reasons, int) or max_reasons < 1:
        raise ValueError(f"max_reasons must be an integer >= 1, got {max_reasons!r}")
    if trainer.preprocessor is None:
        raise ValueError("Model preprocessor is not fitted")

    code_table: dict[str, tuple[str, str]] = {}
    codes_sha256: str | None = None
    if codes is not None:
        code_table, codes_sha256 = load_reason_code_table(codes)

    X_enc = trainer.preprocessor.transform(X)
    feature_map = (
        trainer.preprocessor.encoded_feature_map()
        if hasattr(trainer.preprocessor, "encoded_feature_map")
        else {}
    )

    from autoxgb.explainability.shap_analyzer import SHAPAnalyzer
    from autoxgb.workspace import predict_with_probabilities

    bg = X_enc if len(X_enc) <= n_background else X_enc.sample(n=n_background, random_state=0)
    analyzer = SHAPAnalyzer(trainer.model).fit(bg, n_samples=len(bg))
    shap_values = analyzer.explain(X_enc)
    base_raw = np.ravel(np.asarray(analyzer.base_values, dtype=np.float64))
    if len(base_raw) == 1:
        base_values = np.full(len(X_enc), float(base_raw[0]), dtype=np.float64)
    else:
        base_values = base_raw[: len(X_enc)]

    input_cols, folded = fold_shap_values(shap_values, list(X_enc.columns), feature_map)
    model_outputs = _raw_model_output(trainer.model, X_enc, base_values + folded.sum(axis=1))
    preds, proba = predict_with_probabilities(trainer, X)
    has_binary_proba = proba is not None and proba.ndim == 2 and proba.shape[1] >= 2

    resolved_meta = [
        (col, *code_table.get(col, (col, f"Adverse contribution from {col}"))) for col in input_cols
    ]

    rows: list[dict[str, Any]] = []
    n_rows = len(X_enc)
    for i in range(n_rows):
        row_vals = folded[i]
        adverse_idx = [j for j in range(len(input_cols)) if row_vals[j] > 0.0]
        adverse_idx.sort(key=lambda j: (-float(row_vals[j]), input_cols[j]))
        top_idx = adverse_idx[:max_reasons]
        reasons = [
            {
                "rank": rank,
                "feature": resolved_meta[j][0],
                "code": resolved_meta[j][1],
                "text": resolved_meta[j][2],
                "contribution": float(row_vals[j]),
            }
            for rank, j in enumerate(top_idx, start=1)
        ]
        entry: dict[str, Any] = {
            "row_index": i,
            "prediction": _to_native(preds[i]),
            "base_value": float(base_values[i]),
            "model_output": float(model_outputs[i]),
            "folded_contributions": {
                input_cols[j]: float(row_vals[j]) for j in range(len(input_cols))
            },
            "reasons": reasons,
        }
        if has_binary_proba:
            assert proba is not None
            entry["probability"] = float(proba[i, 1])
        rows.append(entry)

    return {
        "n_rows": n_rows,
        "max_reasons": max_reasons,
        "input_features": input_cols,
        "codes_sha256": codes_sha256,
        "rows": rows,
    }
