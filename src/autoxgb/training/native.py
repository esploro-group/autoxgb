"""Opt-in tabular inference format. Only the trainer selects a deserialiser."""

import hashlib
import json
from pathlib import Path
from typing import Any

from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor
from xgboost.core import XGBoostError

from autoxgb._model_files import read_model, write_model
from autoxgb.preprocessing.spec import from_spec, to_spec
from autoxgb.workspace import _jsonable

_VERSION = 1


def save_native(path: Path, state: dict[str, Any]) -> None:
    """Bind the exact companion bytes to a copy of the booster, before signing."""
    state = state.copy()
    model = state.pop("model")
    preprocessor = state.pop("preprocessor")
    classes = state.pop("classes_")
    state.pop("label_encoder")
    if (
        state["is_temporal"]
        or state.pop("temporal_forecaster") is not None
        or state["calibration"] is not None
        or state.pop("calibrator") is not None
        or type(model) not in (XGBClassifier, XGBRegressor)
    ):
        raise ValueError("Native format supports uncalibrated tabular models only")
    booster = model.get_booster().copy()
    if booster.feature_names != state["feature_names"]:
        raise ValueError("Model feature names do not match the trainer")
    spec = {
        "version": _VERSION,
        "preprocessing": to_spec(preprocessor),
        "classes": classes.tolist() if classes is not None else None,
        # Undefined reporting metrics follow the workspace convention (JSON null).
        "state": _jsonable(state),
    }
    companion = json.dumps(spec, allow_nan=False, indent=2).encode()
    booster.set_attr(autoxgb_spec_sha256=hashlib.sha256(companion).hexdigest())
    data = bytes(booster.save_raw(raw_format="ubj"))
    write_model(path, data)
    Path(str(path) + ".json").write_bytes(companion)


def load_native(path: Path, *, verify: bool) -> dict[str, Any]:
    """Only return a fitted trainer state when the two files agree."""
    data = read_model(path, verify=verify)
    companion = Path(str(path) + ".json").read_bytes()
    spec = json.loads(companion)
    if not isinstance(spec, dict) or set(spec) != {"version", "preprocessing", "classes", "state"}:
        raise ValueError("Invalid native model specification")
    if type(spec["version"]) is not int or spec["version"] != _VERSION:
        raise ValueError("Unsupported native model specification version")
    state = spec["state"]
    if not isinstance(state, dict) or state.get("task") not in ("classification", "regression"):
        raise ValueError("Invalid native model task")
    if state.get("is_temporal") is not False or state.get("calibration") is not None:
        raise ValueError("Native format supports uncalibrated tabular models only")

    model = XGBClassifier() if state["task"] == "classification" else XGBRegressor()
    try:
        model.load_model(bytearray(data))
    except XGBoostError as exc:
        raise ValueError("Invalid native model") from exc
    booster = model.get_booster()
    if booster.attr("autoxgb_spec_sha256") != hashlib.sha256(companion).hexdigest():
        raise ValueError("Native model and JSON specification do not match")
    if state.get("n_jobs") is not None:
        model.set_params(n_jobs=state["n_jobs"])
    preprocessor = from_spec(spec["preprocessing"])
    if not booster.feature_names == preprocessor.feature_names_ == state.get("feature_names"):
        raise ValueError("Preprocessing feature names or order do not match the model")

    labels = spec["classes"]
    encoder = None
    if isinstance(model, XGBClassifier):
        if not isinstance(labels, list) or len(labels) != model.n_classes_:
            raise ValueError("Mismatched class labels")
        encoder = LabelEncoder().fit(labels)
        if encoder.classes_.tolist() != labels:
            raise ValueError("Invalid class order")
    elif labels is not None:
        raise ValueError("Unexpected regression class labels")

    return dict(
        state,
        model=model,
        preprocessor=preprocessor,
        classes_=encoder.classes_ if encoder is not None else None,
        label_encoder=encoder,
    )
